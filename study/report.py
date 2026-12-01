"""Regenerate the benchmark figures, paired table, response examples and report."""
import csv
import html
import json
from pathlib import Path
from statistics import median
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plan import BACKENDS,LENGTHS,NEW,PAIRS,REPEATS,VARIANTS,WINDOW

OUT = Path("study_results")
PLOTS = OUT/"plots"
PLOTS.mkdir(exist_ok=True)
data=json.loads((OUT/"measurements.json").read_text())
data.extend(json.loads((OUT/"combined.json").read_text()))
checks=json.loads((OUT/"validation.json").read_text())
scores=json.loads((OUT/"response_scores.json").read_text())
assert {s["backend"] for s in checks}==set(BACKENDS)
judge={(tuple(s["prompt_ids"]),tuple(s["generated_ids"])):s["dense_response_nll"] for s in scores}
rows=[r for group in data for r in group["rows"]]
by={}
for r in rows:
    assert len(r["prompt_ids"])==r["n"] and len(r["generated_ids"])==NEW
    assert abs(r["ttft_ms"]+r["decode_ms"]-r["total_ms"])<0.0001
    r["dense_response_nll"]=judge[tuple(r["prompt_ids"]),tuple(r["generated_ids"])]
    n=r["n"]
    # Logical work inferred from the loops, independent of hardware counters.
    cached=r["variant"]!="uncached"
    positions=list(range(1,n+NEW))
    r["projected_positions"]=(n+NEW-1 if cached else sum(range(n,n+NEW)))
    if r["variant"] in ("rolling","combined"):
        pairs=sum(min(WINDOW,i) for i in positions)
    elif cached:
        pairs=sum(positions)
    else:
        pairs=sum(i*(i+1)//2 for i in range(n,n+NEW))
    r["visible_attention_pairs"]=pairs*12*12
    by.setdefault((r["backend"],r["variant"],r["n"]),[]).append(r)
for b in BACKENDS:
    for n in LENGTHS:
        base=by[b,"baseline",n][0]
        for v in (*VARIANTS,"combined"):
            trials=by[b,v,n]
            assert sorted(t["rep"] for t in trials)==list(range(REPEATS))
            assert all(t["prompt_ids"]==base["prompt_ids"] for t in trials)
            for t in trials:
                t["agreement"]=100*sum(x==y for x,y in zip(t["generated_ids"],base["generated_ids"]))/NEW
        if n+NEW<=WINDOW:
            assert by[b,"rolling",n][0]["generated_ids"]==base["generated_ids"]
assert len(rows)==len(BACKENDS)*len(LENGTHS)*(len(VARIANTS)+1)*REPEATS
with (OUT/"trials.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
names={"cpu1":"CPU / 1 thread","cpu4":"CPU / 4 threads","cuda":"GPU / A10G"}
colors={"cpu1":"#175F7A","cpu4":"#BF5A23","cuda":"#268160"}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":"#273844","text.color":"#192E3C","savefig.facecolor":"white"})
def med(b,v,n,k):
    return median(t[k] for t in by[b,v,n] if t[k] is not None)
def series(ax,opt,k):
    for b in BACKENDS:
        for enabled,v in enumerate(PAIRS[opt]):
            if by[b,v,LENGTHS[0]][0][k] is None: continue
            ys=[med(b,v,n,k) for n in LENGTHS]
            if k=="total_ms":
                limits=[[min(t[k] for t in by[b,v,n]),max(t[k] for t in by[b,v,n])] for n in LENGTHS]
                ax.vlines(LENGTHS,[a for a,_ in limits],[z for _,z in limits],color=colors[b],alpha=.45,lw=1)
            ax.plot(LENGTHS,ys,color=colors[b],ls="-" if enabled else "--",
                    marker="o" if enabled else "s",mfc=colors[b] if enabled else "white",ms=5,lw=1.8)
    ax.set_xscale("log",base=2)
    ax.set_xticks(LENGTHS,labels=LENGTHS)
    ax.set_xlabel("Prompt length N (tokens)")
    ax.grid(axis="y",alpha=.18)
handles=[Line2D([0],[0],color=c,lw=3,label=names[b]) for b,c in colors.items()]
handles.extend([Line2D([0],[0],color="#444",ls="--",marker="s",mfc="white",label="Off"),
                Line2D([0],[0],color="#444",marker="o",label="On")])
def finish(fig,title,file,detail):
    fig.suptitle(title,x=.07,ha="left",fontsize=16,fontweight="bold")
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.065,.925),ncol=5,frameon=False)
    fig.text(.07,.02,detail,fontsize=9,color="#4A5E67")
    fig.tight_layout(rect=(.025,.075,.99,.83))
    fig.savefig(PLOTS/file,dpi=145)
    plt.close(fig)
def slug(s):
    return s.lower().replace(" + ","-").replace(" ","-")
for opt in PAIRS:
    fig,ax=plt.subplots(figsize=(8.5,5))
    series(ax,opt,"total_ms")
    ax.set_yscale("log")
    ax.set_ylabel("Total inference time (ms, log scale)")
    finish(fig,opt,"time-"+slug(opt)+".png","Fixed 8-token generation. Median of three warmed trials. Whiskers span the observed range.")
metriclist=[
    ("ttft_ms","Time to first token","ms"),("decode_ms_per_token","Decode time per subsequent token","ms/token"),
    ("cache_mib","KV cache capacity","MiB"),("weight_mib","Resident model tensor bytes","MiB"),
    ("host_rss_peak_mib","Sampled peak host RSS","MiB"),("gpu_peak_allocated_mib","Peak allocated GPU tensor memory","MiB"),
    ("gpu_peak_reserved_mib","Peak reserved GPU allocator memory","MiB"),
    ("host_rss_growth_mib","Sampled host RSS growth during a warmed request","MiB"),
    ("minor_faults","Minor page faults","faults"),
    ("perplexity","Held-out continuation perplexity","perplexity"),
    ("dense_response_nll","Generated response score under dense GPT-2","mean NLL (nats/token)"),
    ("agreement","Generated token agreement with backend baseline","% of positions"),
    ("projected_positions","Token positions processed by the block projections","positions per layer"),
    ("visible_attention_pairs","Logical attention pairs across all heads and layers","query–key pairs"),
    ("cpu_seconds","Process CPU time","CPU seconds"),("major_faults","Major page faults","faults")]
if any(r["pressure_stall_us"] is not None for r in rows):
    metriclist.append(("pressure_stall_us","Observed memory pressure stalls","microseconds"))
for key,title,unit in metriclist:
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for opt,ax in zip(PAIRS,axes.flat):
        series(ax,opt,key);ax.set_title(opt,loc="left",fontsize=11)
        ax.set_ylabel(unit)
        if key in ("ttft_ms","decode_ms_per_token","cpu_seconds"): ax.set_yscale("log")
    finish(fig,title,key+".png","Same prompt prefixes and fixed output length. Overlapping lines indicate equal or similar values.")
def representative(b,v,n):
    return sorted(by[b,v,n],key=lambda r:r["total_ms"])[REPEATS//2]
paired=[]
for opt,(off,on) in PAIRS.items():
    for b in BACKENDS:
        for n in LENGTHS:
            x,y=[representative(b,v,n) for v in (off,on)]
            paired.append(dict(optimization=opt,backend=b,n=n,off_ms=x["total_ms"],on_ms=y["total_ms"],
                               speedup=x["total_ms"]/y["total_ms"],ttft_saved_ms=x["ttft_ms"]-y["ttft_ms"],
                               decode_saved_ms=x["decode_ms"]-y["decode_ms"]))
with (OUT/"paired.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=paired[0]);w.writeheader();w.writerows(paired)
def table(headers,body):
    return "<table><thead><tr>"+''.join("<th>"+html.escape(h)+"</th>" for h in headers)+"</tr></thead><tbody>"+''.join(
        "<tr>"+''.join("<td>"+html.escape(str(v))+"</td>" for v in row)+"</tr>" for row in body)+"</tbody></table>"
def pic(file,title):
    return f'<figure><img loading="lazy" alt="{html.escape(title)}" src="plots/{file}"></figure>'
parts=["""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>GPT-2 inference study</title>
<style>body{max-width:1050px;margin:auto;padding:35px 20px 80px;color:#17313e;font:17px/1.5 system-ui}h1{font-size:38px}h2{margin-top:48px}img{max-width:100%}figure{margin:8px 0}table{border-collapse:collapse;font-size:14px;margin:20px 0}td,th{padding:7px 10px;border-bottom:1px solid #d2dedf;text-align:left}th{background:#edf5f2}summary{cursor:pointer;font-weight:650}details{margin:18px 0}p{max-width:900px}</style>
<h1>GPT-2 Small inference on Modal</h1><p>Three prompt lengths, eight new tokens, three warmed trials per configuration. Start with total time, then inspect time to first token and decode latency to locate the difference.</p>"""]
for opt in PAIRS:
    parts.append(pic("time-"+slug(opt)+".png",opt))
parts.append("<h2>Where the time changed at N = 256</h2><p>Values come from the median-total trial on each side. Positive phase savings mean the enabled variant took less time. The two savings add up to the total difference.</p>")
parts.append(table(["Experiment","Backend","Off (ms)","On (ms)","Speedup","First-token savings (ms)","Decode savings (ms)"],
    [[r["optimization"],names[r["backend"]],*[f'{r[k]:.2f}' for k in ("off_ms","on_ms","speedup","ttft_saved_ms","decode_saved_ms")]] for r in paired if r["n"]==256]))
parts.append("<h2>All four optimizations enabled</h2><p>Matched comparisons above isolate each switch. These additional runs combine batched prefill, a 32-slot rolling cache and packed INT8 MLP weights.</p>")
parts.append(table(["Backend","Prompt tokens","Median time (ms)","KV capacity (MiB)","Reference perplexity"],
        [[names[b],n,f'{med(b,"combined",n,"total_ms"):.2f}',f'{med(b,"combined",n,"cache_mib"):.2f}',f'{med(b,"combined",n,"perplexity"):.2f}']
         for b in BACKENDS for n in LENGTHS]))
parts.append("<h2>Phase, memory and quality measurements</h2>")
for k,title,unit in metriclist:
    parts.append(f'<details><summary>{title}</summary>'+pic(k+".png",title)+"</details>")
parts.append("<h2>What the sparse response looked like</h2><p>Each pair uses the same prompt and backend. The dense FP32 model scores the generated continuation under the full prompt. Lower mean negative log-likelihood means it assigned the response higher probability. This measures model preference, not factual correctness. Held-out perplexity instead scores identical reference tokens under each variant.</p>")
for n in LENGTHS:
    parts.append(f"<h3>N = {n}</h3>")
    parts.append(table(["CPU single-thread variant","Generated response","Dense response NLL","Held-out perplexity"],[
        [v,by["cpu1",v,n][0]["response_text"],f'{med("cpu1",v,n,"dense_response_nll"):.3f}',f'{med("cpu1",v,n,"perplexity"):.2f}'] for v in ("baseline","rolling","int8_mlp")]))
parts.append('<p><a href="trials.csv">All timed trials and counters</a> · <a href="paired.csv">All matched timing contrasts</a> · <a href="validation.json">Validation results</a> · <a href="../study/README.md">Method and limitations</a></p>')
(OUT/"index.html").write_text("\n".join(parts))
print(f"Verified {len(rows)} timed trials and {len(paired)} paired comparisons")
