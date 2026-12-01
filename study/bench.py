"""Remote validation and benchmark. Each variant runs in a fresh process."""
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import threading
import time
import numpy as np
import psutil
import tiktoken
import torch
import torch.nn.functional as F
from engine import D,Engine,generate
from plan import LENGTHS,WINDOW,NEW,REPEATS,PASSAGE,VARIANTS

HERE = Path(__file__).resolve().parent
SEED = [464,3139,286,4881,318]
GOLD = [262,3139,286,262,4141,2066,11,290,262,3139,286,262,4141,2066,318,262,3139,286,262,4141]

def compile_sources(reference=False):
    subprocess.run(["g++","-O3","-march=native","-fopenmp","-fPIC","-shared",
                    str(HERE/"int8_cpu.cpp"),"-o","/tmp/gpt2study_int8.so"],check=True)
    if reference:
        subprocess.run(["g++","-std=c++17","-O3","-I/opt",str(HERE/"reference.cpp"),
                        "-o","/tmp/gpt2study_ref"],check=True)
        subprocess.run(["/tmp/gpt2study_ref"],check=True)

def run_job(job):
    backend,mode = job
    compile_sources(mode=="validate")
    variants = ["validate"] if mode=="validate" else (["combined"] if mode=="combined" else list(VARIANTS))
    random.Random(712).shuffle(variants)
    result = {"backend":backend,"rows":[]}
    for variant in variants:
        env = dict(os.environ,OMP_NUM_THREADS="4" if backend=="cpu4" else "1",
                   MKL_NUM_THREADS="4" if backend=="cpu4" else "1")
        proc = subprocess.run([sys.executable,str(HERE/"bench.py"),backend,variant],
                              env=env,check=True,stdout=subprocess.PIPE,text=True)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        if mode=="validate":
            return data
        result["rows"].extend(data["rows"])
        result["hardware"] = data["hardware"]
        print(backend,variant,"complete",flush=True)
    return result

def validate(backend,device):
    ref = torch.from_numpy(np.fromfile("/tmp/study_reference.bin",np.float32)).view(1,-1)
    m = Engine(device)
    ids = torch.tensor(SEED,device=device)
    logits = m.forward(ids)
    err = (logits.float().cpu()-ref).abs().max().item()
    assert err < (0.75 if device=="cuda" else 0.003), (backend,"original logits",err)
    trajectory = generate(m,ids,"baseline",len(GOLD),lambda:0)[0].tolist()
    # Margins near ties can change a greedy path in reduced precision. Validate
    # all 20 gold-prefix decisions independently and record actual trajectory.
    full = torch.tensor(SEED+GOLD[:-1],device=device)
    pred = m.forward(full,all_logits=True)[len(SEED)-1:].argmax(-1).tolist()
    assert (trajectory==GOLD if device=="cpu" else sum(a==b for a,b in zip(pred,GOLD))>=19)
    passage = tiktoken.get_encoding("gpt2").encode(PASSAGE)
    tol = 0.6 if device=="cuda" else 0.003
    worst = 0.
    for n in (1,WINDOW-1,WINDOW,WINDOW+3,2*WINDOW+7):
        test = torch.tensor(passage[:n+2],device=device)
        for local in (False,True):
            w = WINDOW if local else None
            cache = m.cache(min(w or n+2,n+2))
            batched = m.forward(test[:n],cache=cache,window=w)
            # Independent sequential cache traversal vs batched prefill.
            second = m.cache(cache.shape[-2])
            for i in range(n):
                streaming = m.forward(test[i:i+1],i,second,w,all_logits=False if i==n-1 else None)
            for i in range(n,n+2):
                e = (batched.float()-streaming.float()).abs().max().item()
                worst=max(worst,e)
                assert e < tol,(backend,n,local,e)
                batched=m.forward(test[i:i+1],i,cache,w)
                streaming=m.forward(test[:i+1],window=w)
    # Check both packed kernels against explicit dequantization with original activation dtype.
    q = Engine(device,True)
    kern_err = 0.
    for key in ("fc","mlp_out"):
        wi,bias,scale=q.blocks[0][key]
        for rows in (1,17):
            x=torch.randn(rows,wi.shape[1],device=device,dtype=q.dtype)*0.1
            actual=q.linear(x,(wi,bias,scale))
            expected=x.float()@(wi.float()*scale[:,None]).T+bias.float()
            e=(actual.float()-expected).abs().max().item()
            kern_err=max(kern_err,e)
            assert e < (0.01 if device=="cuda" else 0.001),(backend,key,rows,e)
    return dict(backend=backend,original_max_logit_error=err,gold_prefix_matches=sum(a==b for a,b in zip(pred,GOLD)),
                golden_greedy_ids=trajectory,cache_max_logit_error=worst,int8_kernel_max_error=kern_err)

def psi():
    for path in (Path("/sys/fs/cgroup/memory.pressure"),Path("/proc/pressure/memory")):
        try:
            row=path.read_text().splitlines()[0]
            return str(path),int(row.split("total=")[1])
        except (OSError,IndexError,ValueError):
            continue
    return None,None

def memory_pass(model,ids,variant,device,sync):
    gc.collect()
    if device=="cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    proc=psutil.Process()
    samples=[proc.memory_info().rss]
    done=threading.Event()
    def sample():
        while not done.wait(.002):
            samples.append(proc.memory_info().rss)
    thread=threading.Thread(target=sample,daemon=True)
    thread.start()
    try:
        generate(model,ids,variant,NEW,sync)
        sync()
    finally:
        done.set()
        thread.join()
    samples.append(proc.memory_info().rss)
    return dict(host_rss_peak_mib=max(samples)/2**20,host_rss_growth_mib=(max(samples)-samples[0])/2**20,
                gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device=="cuda" else None)

def main(backend,variant):
    torch.set_num_threads(4 if backend=="cpu4" else 1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1234)
    device="cuda" if backend=="cuda" else "cpu"
    if variant=="validate":
        return validate(backend,device)
    m=Engine(device,variant in ("int8_mlp","combined"))
    enc=tiktoken.get_encoding("gpt2")
    tokens=enc.encode(PASSAGE)
    assert len(tokens)>=max(LENGTHS)+NEW
    def clock():
        if device=="cuda":
            torch.cuda.synchronize()
        return time.perf_counter()
    rows=[]
    for n in LENGTHS:
        ids=torch.tensor(tokens[:n],device=device)
        reference=tokens[n:n+NEW]
        generate(m,ids,variant,NEW,clock)
        clock()
        trials=[]
        for rep in range(REPEATS):
            pressure_scope,pressure0=psi()
            r0=resource.getrusage(resource.RUSAGE_SELF)
            start=clock()
            generated,first,cache_bytes=generate(m,ids,variant,NEW,clock)
            end=clock()
            r1=resource.getrusage(resource.RUSAGE_SELF)
            _,pressure1=psi()
            ids_out=generated.tolist()
            if trials:
                assert ids_out==trials[0]["generated_ids"]
            trials.append(dict(n=n,rep=rep,variant=variant,backend=backend,generated_ids=ids_out,
                       total_ms=(end-start)*1000,ttft_ms=(first-start)*1000,
                       decode_ms=(end-first)*1000,decode_ms_per_token=(end-first)*1000/(NEW-1),
                       cache_mib=cache_bytes/2**20,weight_mib=m.weight_bytes/2**20,
                       cpu_seconds=r1.ru_utime+r1.ru_stime-r0.ru_utime-r0.ru_stime,
                       minor_faults=r1.ru_minflt-r0.ru_minflt,major_faults=r1.ru_majflt-r0.ru_majflt,
                       psi_scope=pressure_scope,pressure_stall_us=(pressure1-pressure0 if pressure0 is not None else None)))
        memory=memory_pass(m,ids,variant,device,clock)
        # Common gold continuation, teacher-forced through the actual cache path for this variant.
        gold=torch.tensor(reference,device=device)
        w=WINDOW if variant in ("rolling","combined") else None
        cache=None if variant=="uncached" else m.cache(min(w or n+NEW,n+NEW))
        joined=torch.cat((ids,gold))
        if variant=="sequential":
            for i in range(n):
                logits=m.forward(joined[i:i+1],i,cache,all_logits=False if i==n-1 else None)
        else:
            logits=m.forward(ids,cache=cache,window=w)
        losses=[]
        for i in range(NEW):
            losses.append(F.cross_entropy(logits.float(),gold[i:i+1]).item())
            if i+1<NEW:
                logits=(m.forward(joined[:n+i+1]) if cache is None else
                        m.forward(gold[i:i+1],n+i,cache,w))
        for trial in trials:
            trial.update(memory,nll=sum(losses)/NEW,perplexity=math.exp(sum(losses)/NEW),
                         prompt_ids=tokens[:n],reference_ids=reference,reference_text=enc.decode(reference),
                         response_text=enc.decode(trial["generated_ids"]))
        rows.extend(trials)
        del cache, logits
    cpu_name=next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                   if x.startswith("model name")),"unknown")
    return dict(rows=rows,hardware=dict(cpu=cpu_name,threads=torch.get_num_threads(),torch=torch.__version__,
                dtype=str(m.dtype),gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                gpu_bytes=torch.cuda.get_device_properties(0).total_memory if device=="cuda" else None))

if __name__=="__main__":
    with torch.inference_mode():
        print(json.dumps(main(*sys.argv[1:])))
