import json,math,random,resource,statistics,time
from contextlib import contextmanager
from pathlib import Path
import torch
import tiktoken
from model import Model,CASES,Config,W,L,H,D
from plan import PASSAGE,NEW
from telemetry import Monitor,pressure

def synch(device):
    if device=="cuda": torch.cuda.synchronize()

def get_reference(ids):
    from transformers import GPT2Config,GPT2LMHeadModel
    from safetensors import safe_open
    cfg=GPT2Config(n_layer=L,n_head=H,n_embd=D)
    cfg._attn_implementation="eager"
    with torch.device("meta"): ref=GPT2LMHeadModel(cfg)
    with safe_open("/opt/gpt2-large.safetensors",framework="pt") as f:
        source=set(f.keys())
        state={}
        for key in ref.state_dict():
            raw=key.removeprefix("transformer.")
            if key=="lm_head.weight": raw="wte.weight"
            state[key]=f.get_tensor(raw if raw in source else "transformer."+raw)
        ref.load_state_dict(state,assign=True)
    mask=torch.ones(1024,1024,dtype=torch.bool).tril()[None,None]
    for b in ref.transformer.h:
        b.attn.bias=mask
        b.attn.masked_bias=torch.tensor(-1e4)
    ref.eval()
    return ref(ids.cpu()[None],use_cache=False).logits[0,-1].detach()

def request(model,ids,c,forced=None,measure=True):
    device=model.device
    def mark():
        if measure: synch(device)
        return time.perf_counter()
    n=len(ids)
    start=mark()
    buf=torch.empty(n+NEW,dtype=torch.long,device=device)
    buf[:n].copy_(ids)
    cap=min(W,n+NEW) if c.local else n+NEW
    cache=model.allocate(cap) if c.cache or not c.batch else None
    if c.batch:
        x=model.hidden(buf[:n],0,cache,c)
    else:
        for i in range(n): x=model.hidden(buf[i:i+1],i,cache,c)
    if not c.cache: cache=None
    pre=mark()
    scores=model.logits(x[-1:])
    buf[n:n+1].copy_(scores.argmax(-1) if forced is None else forced[:1])
    first=mark()
    all_scores=[scores] if forced is not None else None
    for i in range(1,NEW):
        p=n+i-1
        x=model.hidden(buf[p:p+1],p,cache,c) if cache is not None else model.hidden(buf[:p+1],0,None,c)
        scores=model.logits(x[-1:])
        buf[p+1:p+2].copy_(scores.argmax(-1) if forced is None else forced[i:i+1])
        if forced is not None: all_scores.append(scores)
    end=mark()
    times=dict(total_ms=1000*(end-start),prefill_ms=1000*(pre-start),first_head_ms=1000*(first-pre),
               ttft_ms=1000*(first-start),decode_ms=1000*(end-first),decode_ms_token=1000*(end-first)/(NEW-1))
    return times,buf[n:],all_scores

def validate(m,ids):
    ref=get_reference(ids[:9])
    dense=CASES["batch_cache"]
    z=m.logits(m.hidden(ids[:9],0,None,dense)[-1:]).cpu().float()[0]
    e=(z-ref).abs()
    assert e.max()< (1.5 if m.device=="cuda" else .02),e.max()
    assert ref.argmax()==z.argmax()
    test=ids.repeat(4)[:W+3]
    results={}
    for case in ("cache","flash","ring","all"):
        c=CASES[case]
        eager=Config(True,False,c.local,False)
        gold=m.logits(m.hidden(test,0,None,eager)[-1:]).float()
        cache=m.allocate(W if c.local else len(test))
        m.hidden(test[:-1],0,cache,c)
        actual=m.logits(m.hidden(test[-1:],len(test)-1,cache,c)).float()
        batch=m.logits(m.hidden(test,0,None,c)[-1:]).float()
        errors=[(x-gold).abs().max().item() for x in (actual,batch)]
        assert max(errors)<(1.5 if m.device=="cuda" else .02),(case,errors)
        results[case]=errors
    return dict(hf_max_abs=e.max().item(),hf_rms=e.square().mean().sqrt().item(),top_id=z.argmax().item(),cache_batch_errors=results)

class Profile:
 def __init__(self,device): self.device=device; self.pairs=[]
 @contextmanager
 def span(self,name):
    if self.device=="cuda":
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();yield;b.record()
    else:
        a=time.perf_counter();yield;b=time.perf_counter()
    self.pairs.append((name,a,b))
 def totals(self):
    synch(self.device)
    out={}
    for name,a,b in self.pairs:
        out[name]=out.get(name,0)+(a.elapsed_time(b) if self.device=="cuda" else 1000*(b-a))
    return out

def component_probe(m,ids,c):
    # One representative pass per phase, on the input shapes used by this configuration.
    n=len(ids)
    buf=m.allocate(min(W,n+1) if c.local else n+1)
    result={}
    for phase in ("prefill","decode"):
        if phase=="prefill":
            if c.batch: seq,start,kv=ids,0,buf if c.cache else None
            else:
                m.hidden(ids[:-1],0,buf,c)
                seq,start,kv=ids[-1:],n-1,buf
        else:
            m.hidden(ids,0,buf,c)
            seq,start,kv=(ids[:1],n,buf) if c.cache else (torch.cat([ids,ids[:1]]),0,None)
        synch(m.device)
        prof=Profile(m.device);m.prof=prof
        try:
            x=m.hidden(seq,start,kv,c)
            with prof.span("vocabulary"): m.logits(x[-1:])
        finally: m.prof=None
        result[phase]=prof.totals()
    return result

def logical(n,c):
    def triangle(m): return sum(min(i,W) if c.local else i for i in range(1,m+1))
    visits=n+NEW-1 if c.cache else n+sum(range(n+1,n+NEW))
    pairs=triangle(n)+sum((min(i,W) if c.local else i) if c.cache else triangle(i) for i in range(n+1,n+NEW))
    return dict(projected_positions_per_layer=visits,visible_qk_pairs=pairs*H*L,
        block_forward_calls=L*((1 if c.batch else n)+NEW-1),
        dense_projection_macs=visits*L*12*D*D+NEW*D*50257)

@torch.inference_mode()
def run(backend,n):
    gpu=backend=="gpu";device="cuda" if gpu else "cpu"
    torch.set_num_threads(1 if gpu else int(backend.removeprefix("cpu")))
    m=Model(device)
    enc=tiktoken.get_encoding("gpt2")
    text=enc.encode(PASSAGE)
    ids=torch.tensor(text[:n],device=device)
    gold=torch.tensor(text[n:n+NEW],device=device)
    validation=validate(m,ids)
    print("validated",backend,n,validation["hf_max_abs"],flush=True)
    evidence={}
    rows=[]
    for key,c in CASES.items():
        _,_,scores=request(m,ids,c,gold)
        loss=torch.nn.functional.cross_entropy(torch.cat(scores).float(),gold).item()
        evidence[key]=dict(heldout_nll=loss,perplexity=math.exp(loss),logical=logical(n,c))
    rng=random.Random(2026+n)
    for rep in range(3):
        order=list(CASES);rng.shuffle(order)
        for key in order:
            path,psi0=pressure();r0=resource.getrusage(resource.RUSAGE_SELF)
            times,generated,_=request(m,ids,CASES[key])
            r=resource.getrusage(resource.RUSAGE_SELF);_,psi1=pressure()
            output=generated.tolist()
            if "output" in evidence[key]: assert output==evidence[key]["output"]
            evidence[key].update(output=output,text=enc.decode(output))
            rows.append(dict(case=key,rep=rep,**times,minor_faults=r.ru_minflt-r0.ru_minflt,
                  major_faults=r.ru_majflt-r0.ru_majflt,cpu_s=r.ru_utime+r.ru_stime-r0.ru_utime-r0.ru_stime,
                  psi_path=path,stall_us=psi1-psi0 if psi0 is not None else None))
    for key,c in CASES.items():
        info=evidence[key]
        if gpu:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        synch(device)
        with Monitor(gpu) as mon:
            start=time.perf_counter();loops=0
            while True:
                request(m,ids,c)
                loops+=1
                if not gpu or time.perf_counter()-start>=2: break
        elapsed=time.perf_counter()-start
        info.update(samples=mon.samples,replays=loops,replay_s=elapsed,
             gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
             gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None,
             peak_rss_mib=max(s["rss_mib"] for s in mon.samples),
             retained_kv_mib=(min(W,n+NEW) if c.local else n+NEW)*2*L*D*m.token.element_size()/2**20 if c.cache else 0,
             component_ms=component_probe(m,ids,c))
        response=torch.tensor(info["output"],device=device)
        joined=torch.cat([ids,response])
        logits=m.logits(m.hidden(joined[:-1],0,None,CASES["batch_cache"])[n-1:])
        info["dense_response_nll"]=torch.nn.functional.cross_entropy(logits.float(),response).item()
    return dict(backend=backend,n=n,device_name=torch.cuda.get_device_name() if gpu else "Modal x86 CPU",
        threads=torch.get_num_threads(),precision=str(m.dtype),torch_version=str(torch.__version__),weights=m.weights,
        validation=validation,cases=evidence,trials=rows,prompt_ids=ids.tolist(),reference_ids=gold.tolist())
