"""Small diagnostic runs outside the main benchmark timers."""
import json,os,platform,subprocess,sys,tempfile,time
from pathlib import Path
import torch,tiktoken
from model import Model,CASES
from plan import PASSAGE
from runner import request
from telemetry import Monitor
ROOT=Path(__file__).resolve().parent

def shell(cmd,timeout=180,env=None):
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout,env=env)
        return {"code":p.returncode,"stdout":p.stdout[-50000:],"stderr":p.stderr[-12000:]}
    except (OSError,subprocess.TimeoutExpired) as e:
        return {"error":str(e)}
def metadata():
    return dict(platform=platform.platform(),cpuinfo=Path("/proc/cpuinfo").read_text()[:1500],
                affinity=sorted(os.sched_getaffinity(0)),torch_build=torch.__config__.show(),
                cuda=torch.version.cuda,compiler=shell(["g++","--version"]),nvcc=shell(["nvcc","--version"]))
def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]: out[-1][1]=max(b,out[-1][1])
        else: out.append([a,b])
    return out
def width(spans):return sum(b-a for a,b in merge(spans))
def overlap(x,y):return width(x)+width(y)-width(x+y)
@torch.inference_mode()
def gpu_profile():
    import collections
    m=Model("cuda")
    ids=torch.tensor(tiktoken.get_encoding("gpt2").encode(PASSAGE)[:256],device="cuda")
    c=CASES["all"]
    request(m,ids,c)
    # Explicit input/output copies measured only in this extended boundary trace.
    host_ids=ids.cpu()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function("full_request_with_io"):
            inp=host_ids.to("cuda")
            _,generated,_=request(m,inp,c)
            generated.cpu()
    prof.export_chrome_trace("/tmp/large_trace.json")
    events=json.loads(Path("/tmp/large_trace.json").read_text())["traceEvents"]
    names=collections.Counter()
    spans={k:[] for k in ("kernels","h2d","d2h","sync","other_gpu")}
    record=next(e for e in events if e.get("name")=="full_request_with_io" and "dur" in e)
    start,end=record["ts"],record["ts"]+record["dur"]
    for e in events:
        if "dur" not in e:continue
        a=max(start,e["ts"]);b=min(end,e["ts"]+e["dur"])
        if a>=b:continue
        cat,name=e.get("cat",""),e.get("name","")
        if cat=="kernel":
            spans["kernels"].append((a,b));names[name]+=b-a
        elif "gpu_memcpy" in cat:
            kind="h2d" if "htod" in name.lower() else "d2h" if "dtoh" in name.lower() else "other_gpu"
            spans[kind].append((a,b))
        elif cat=="gpu_memset":spans["other_gpu"].append((a,b))
        elif "runtime" in cat and "Synchronize" in name:spans["sync"].append((a,b))
    device=sum([spans[k] for k in ("kernels","h2d","d2h","other_gpu")],[])
    trace=dict(wall_ms=(end-start)/1000,union_ms={k:width(s)/1000 for k,s in spans.items()},
        kernel_count=len(spans["kernels"]),device_union_ms=width(device)/1000,
        sync_device_overlap_ms=overlap(spans["sync"],device)/1000,
        top_kernels_ms=[(k,v/1000) for k,v in names.most_common(15)])
    phase={}
    for name in ("prefill","decode"):
        cache=m.allocate(32);m.hidden(ids,0,cache,c)
        def once():
            x=m.hidden(ids,0,cache,c) if name=="prefill" else m.hidden(ids[:1],256,cache,c)
            m.logits(x[-1:]).argmax(-1)
            torch.cuda.synchronize()
        once()
        with Monitor(True) as monitor:
            begin=time.perf_counter();count=0
            while time.perf_counter()-begin<3:
                once();count+=1
        phase[name]=dict(samples=monitor.samples,loops=count,seconds=time.perf_counter()-begin)
    tools={}
    # Probe the actual flash operator on one layer, using a representative prompt shape.
    for typ in ("memcheck","racecheck"):
        tools[typ]=shell(["compute-sanitizer","--tool",typ,"--error-exitcode","86",sys.executable,str(ROOT/"diagnostics.py"),"cuda"],180)
    tools["ncu"]=shell(["ncu","--target-processes","all","--kernel-name","regex:.*flash.*",
        "--launch-count","1","--metrics","dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active",
        "--csv",sys.executable,str(ROOT/"diagnostics.py"),"cuda"],180)
    return dict(metadata=metadata(),device=torch.cuda.get_device_name(),trace=trace,phases=phase,tools=tools)
@torch.inference_mode()
def cpu_profile(thread_counts=(1,2,4), run_tsan=True):
    import random
    m=Model("cpu")
    ids=torch.tensor(tiktoken.get_encoding("gpt2").encode(PASSAGE)[:256])
    rows=[]
    rng=random.Random(42)
    for rep in range(4):
        order=list(thread_counts);rng.shuffle(order)
        for t in order:
            torch.set_num_threads(t)
            times,_,_=request(m,ids,CASES["all"])
            if rep: rows.append(dict(threads=t,rep=rep,**times))
    if not run_tsan:
        return dict(metadata=metadata(),sweep=rows)
    lib=shell(["g++","-print-file-name=libtsan.so"])["stdout"].strip()
    env={**os.environ,"LD_PRELOAD":lib,"TSAN_OPTIONS":"halt_on_error=1","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}
    tsan=shell([sys.executable,str(ROOT/"diagnostics.py"),"cpu"],120,env)
    return dict(metadata=metadata(),sweep=rows,tsan=tsan)
if __name__=="__main__":
    # Reduced workload invokes the actual library attention path and global position ring update.
    dev=sys.argv[1]
    if dev=="cpu": torch.set_num_threads(4)
    with torch.inference_mode():
        if dev=="cuda":
            q=torch.ones((1,256,20,64),device=dev,dtype=torch.float16)
            y=torch.ops.aten._flash_attention_forward(q,q,q,None,None,256,256,0.,True,False,window_size_left=31,window_size_right=0)[0]
            assert (y-1).abs().max().item()<.01
        else:
            m=Model("cpu"); ids=torch.arange(40)
            request(m,ids,CASES["all"])
        print("completed",dev)
