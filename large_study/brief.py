"""Generate the concise GPT-2 Large results report from collected measurements."""
from pathlib import Path
from statistics import median
import sys

import numpy as np
from figures import axis, colors, figures, plt, store
import report
from report import ACCENT, Report, parse_ncu, read
from results import CASES, FULL, LABEL, NAMES, NS, PAIRS, dataset

DEST = Path("output/pdf/GPT-2 Large results.pdf")
THREADS = (1,4,8,16,32,64,128,256)
CPU = tuple(f"cpu{t}" for t in THREADS)

def matrix(name, title, data, rows, cols, fmt=".2f", log=False):
    values = np.array(data, dtype=float)
    shade = np.log10(np.maximum(values, .001)) if log else values
    fig, ax = plt.subplots(figsize=(7.5,2.5),layout="constrained")
    cm = plt.get_cmap("GnBu").copy()
    cm.set_bad("#eeeef0")
    ax.imshow(shade,cmap=cm,aspect="auto",interpolation="none")
    span = float(np.nanmax(shade)-np.nanmin(shade)) if np.isfinite(shade).any() else 0
    for i,row in enumerate(values):
        for j,v in enumerate(row):
            strong = span > 0 and shade[i,j] > np.nanmin(shade)+span*.63 if np.isfinite(v) else False
            ax.text(j,i,format(v,fmt) if np.isfinite(v) else "pending",ha="center",va="center",
                    fontsize=8.5,color="white" if strong else "#153039")
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows,title=title)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    store(fig,name)

def build(provisional=False):
    s = dataset(allow_missing=provisional,backends=FULL)
    figures(s,FULL)
    scale = read("cpu-scaling-64core")
    by_thread = {t:median(x["total_ms"] for x in scale["sweep"] if x["threads"]==t)
                 for t in sorted({x["threads"] for x in scale["sweep"]})}
    def v(b,n,c,k):
        return s.get((b,n,c),{}).get(k,float("nan"))
    def fmt(value, spec):
        return format(value,spec) if np.isfinite(value) else "Pending"
    def speed(b,n):
        return v("cpu1",n,"all","total_ms") / v(b,n,"all","total_ms")
    summary = [v("gpu",256,c,"total_ms") for c in ("base","batch","batch_cache","batch_ring","all")]
    diag = read("gpu-diagnostic")
    ncu = parse_ncu()

    fig, ax = plt.subplots(figsize=(7.5,2.4),layout="constrained")
    xs=list(by_thread)
    ys=[by_thread[1]/by_thread[t] for t in xs]
    ax.axvspan(64,270,color="#E8E9ED",alpha=.9,label="Oversubscribed")
    ax.plot(xs,ys,"o-",color=ACCENT)
    for x,y in zip(xs,ys):
        ax.annotate(f"{y:.2f}×",(x,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=8)
    ax.set_xscale("log",base=2)
    ax.set_xticks(xs,labels=xs)
    ax.set(ylim=(.8,3.23),xlim=(.85,295),xlabel="PyTorch threads",ylabel="Speedup over 1 thread")
    ax.grid(axis="y",alpha=.22)
    ax.legend(frameon=False,loc="upper left")
    store(fig,"brief-same-worker")
    columns=[str(x) for x in THREADS]
    matrix("brief-speed-length","Full-stack speedup vs. 1 thread",[[speed(b,n) for b in CPU] for n in NS],
           [f"N = {n}" for n in NS],columns,".2f")
    for k,title,form in (("peak_rss_mib","Sampled CPU process RSS (GiB)",".2f"),
                         ("minor_faults","Median minor page faults (count)",",.0f")):
        vals=[[v(b,n,"all",k)/(1024 if k=="peak_rss_mib" else 1) for b in CPU] for n in NS]
        matrix(f"brief-{k}",title,vals,[f"N = {n}" for n in NS],columns,form,k=="minor_faults")

    fig,ax=plt.subplots(figsize=(7.0,1.9),layout="constrained")
    for c,color in (("batch_cache","#245970"),("all","#13765E")):
        ax.plot(NS,[v("cpu1",n,c,"retained_kv_mib") for n in NS],"o-",color=color,label=NAMES[c])
    axis(ax,"Retained CPU KV (MiB)")
    ax.legend(frameon=False)
    store(fig,"brief-kv")

    for key,label in (("prefill_ms","Prefill (ms)"),("ttft_ms","Time to first token (ms)"),
                      ("decode_ms_token","Decode (ms/token)")):
        matrix("brief-cpu-"+key,"Full-stack "+label,
               [[v(b,n,"all",key) for b in CPU] for n in NS],
               [f"N = {n}" for n in NS],columns,",.1f",True)
        fig,ax=plt.subplots(figsize=(7.0,2.2),layout="constrained")
        for b in ("cpu1","cpu16","gpu"):
            for c,style in (("base","--"),("all","-")):
                ax.plot(NS,[v(b,n,c,key) for n in NS],ls=style,marker="o",color=colors[b],
                        label=f"{LABEL[b]} {'baseline' if c=='base' else 'full'}")
        axis(ax,label,True)
        ax.legend(ncol=3,frameon=False,fontsize=7,loc="upper left")
        store(fig,"brief-"+key)
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.2),layout="constrained")
    cases=("base","batch","batch_cache","all")
    for ax,key,label in zip(axes,("gpu_util_pct","gpu_allocated_mib"),("GPU active (%)","Peak allocated VRAM (MiB)")):
        for c in cases:
            ax.plot(NS,[v("gpu",n,c,key) for n in NS],"-o",label=NAMES[c])
        axis(ax,label)
    axes[0].legend(frameon=False,fontsize=7)
    store(fig,"brief-gpu")

    report.PDF=DEST.with_name("GPT-2 Large results - interim.pdf") if provisional else DEST
    r=Report()
    r.begin("GPT-2 Large inference results")
    r.para("Four changes made the same 774-million-parameter model faster. Batching did most of the work on the GPU. Keeping a full K/V cache was the best measured way to keep dense context while speeding up decode.",14)
    if provisional:
        count = len(s) // len(CASES)
        r.para(f"Interim report. {count} of 27 backend and prompt-length jobs have returned. Tables and charts only use completed measurements.",10)
    r.sub("N = 256 • NVIDIA A10 • Eight generated tokens")
    r.table(["Step","Median total","What changed"],
            [[NAMES[c],f"{total:.1f} ms",description] for c,total,description in
             zip(("base","batch","batch_cache","batch_ring","all"),summary,
                 ("Process one prompt token at a time","Process the prompt together","Keep past keys and values for decode",
                  "Limit attention and the cache to 32 tokens","Fuse the attention operations"))],[118,100,300])
    r.para("The 32-token window reduced memory use but damaged output on the longer prompts. The dense batch + cache path is the practical comparison when output quality matters.")
    traversal_file = Path("large_results/linear-traversal.json")
    if traversal_file.exists():
        traversal = read("linear-traversal")
        strided = traversal["results"]["strided"]["median_total_s"]
        contiguous = traversal["results"]["contiguous"]["median_total_s"]
        r.sub("Original C++ traversal optimization")
        r.para(f"A separate GPT-2 Small rerun on Apple M6 reduced median generation time from {strided:.2f} to {contiguous:.2f} s ({traversal['total_speedup']:.2f}×). Each loop ran three trials and returned identical token IDs. See the raw bundle for the original C++ comparison.",10)
    r.sub("What each point measures")
    r.para("16, 64 and 256 prompt tokens from one passage. Three warm greedy runs per point. CPU uses FP32 and one request with an intra-op thread pool. A10 uses FP16. Total time includes prefill, the first predicted token, and seven further decode steps. The timer excludes tokenization, weight loading and host-device copies.")
    r.para("Solid lines in the toggle charts enable the optimization. Dashed lines are the matched control. The raw bundle includes every timing and counter.",10)

    r.begin("CPU speedup by thread count")
    r.sub("One 64-core worker • N = 256 • Full stack")
    r.image("brief-same-worker",188)
    point=min(by_thread,key=by_thread.get)
    r.para(f"The fastest measured point was {point} threads at {by_thread[point]/1000:.2f} s. The worker exposed {scale['affinity_count']} logical CPUs. 128 and 256 threads exceeded that count and slowed down.",10)
    r.sub("All prompt lengths • Full stack")
    r.image("brief-speed-length",155)
    r.para("Columns are CPU thread counts. Cells divide each length's one-thread median by the matching thread-pool median. These grid points come from separate workers. The same-worker chart above controls for machine variation.",10)
    r.para("Each point is a three-run median. The report uses Modal's 64-physical-core limit for the 64-, 128- and 256-thread requests.",10)

    r.begin("CPU memory and cache footprint")
    r.image("brief-peak_rss_mib",145)
    r.image("brief-minor_faults",145)
    r.image("brief-kv",149)
    r.para("Tables show the full stack at each prompt length and CPU thread count. Minor faults describe virtual memory activity. On the 64-core Modal worker, the hardware cache-reference and cache-miss probes returned ENODEV, and the kernel exposed no memory-stall counters. The charts show RAM use, page faults, and K/V storage rather than hardware cache pressure.",10)

    r.begin("Total time • Batching and KV")
    for i in (0,1):
        title=list(PAIRS)[i]
        off,on=PAIRS[title]
        r.sub(title)
        r.image(f"contrast-{i}",210)
        r.para(f"Dashed = {NAMES[off]}. Solid = {NAMES[on]}. Points are medians and bars show the observed min–max.",9)

    r.begin("Total time • Rolling, flash and stack")
    for i in (2,3,4):
        title=list(PAIRS)[i]
        off,on=PAIRS[title]
        r.sub(title)
        r.image(f"contrast-{i}",145)
        r.para(f"Dashed = {NAMES[off]}. Solid = {NAMES[on]}.",9)

    r.begin("Prefill vs. decode")
    for key in ("prefill_ms","ttft_ms","decode_ms_token"):
        r.image("brief-"+key,168)
    r.para("Prefill processes the prompt. TTFT adds the first vocabulary projection and token selection. Decode excludes the first token and divides the remaining time by seven. The plots show selected backends for readability. The raw bundle has every thread count.",10)

    r.begin("CPU prefill and decode by thread")
    for key in ("prefill_ms","ttft_ms","decode_ms_token"):
        r.image("brief-cpu-"+key,144)
    r.para("Full stack. Each column uses the stated PyTorch thread count. Color intensity follows a log scale.",10)
    d = {t:median(x["decode_ms_token"] for x in scale["sweep"] if x["threads"]==t) for t in (1,16,256)}
    r.para(f"On one worker at N = 256, decode increased from {d[1]:.0f} ms/token at 1T to {d[16]:.0f} at 16T and {d[256]:.0f} at 256T. It projects one new token row per step. Batched prefill reuses weights across rows. The 128T and 256T pools oversubscribed 64 logical CPUs. The CPU counters cannot attribute the slowdown to cache-line contention.",10)

    r.begin("What the GPU counters show")
    r.image("brief-gpu",185)
    tr=diag["trace"]
    r.para(f"At N = 256, the instrumented full-stack A10 trace had {tr['union_ms']['kernels']:.1f} ms of active kernels in {tr['wall_ms']:.1f} ms wall time. Host-to-device and device-to-host copies of IDs took {tr['union_ms']['h2d']*1000:.2f} and {tr['union_ms']['d2h']*1000:.2f} µs. The trace includes profiler and dispatch overhead. The plots show separate warm NVML replays.",10)
    keys=("sm__throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed",
          "sm__warps_active.avg.pct_of_peak_sustained_active")
    r.table(["A10 kernel probe","SM % of peak","DRAM % of peak","Occupancy %"],
            [[title,*[f"{ncu[k][metric]:.1f}" for metric in keys]] for k,title in
             (("flash","Local FlashAttention"),("gemm","256-row MLP up projection"),("gemv","1-row MLP up projection"))],
            [198,99,113,108])
    r.para("The one-row MLP projection puts more pressure on DRAM because a single token has less opportunity to reuse weights. In the FlashAttention probe, DRAM activity was much lower.",10)
    r.para("GPU utilization is sampled device activity. Occupancy counts active warps during the profiled kernel. Tensor allocator peaks and overall board memory are available in the raw data.",10)

    r.begin("Output quality and validation")
    r.sub("Local attention trades context for memory")
    r.table(["N","Dense perplexity","Full stack perplexity","Dense KV (MiB)","Rolling KV (MiB)"],
            [[n,*[fmt(v("gpu",n,c,k),spec) for k,spec in (("perplexity",",.2f"),("retained_kv_mib",".2f"))
                  for c in ("batch_cache","all")]] for n in NS],[39,106,134,116,123])
    d=read("gpu-256")
    r.para(f"A10 continuation at N = 256, full-context cache: {d['cases']['batch_cache']['text'].strip()!r}. Rolling plus flash: {d['cases']['all']['text'].strip()!r}. Perplexity uses the eight held-out source tokens. This is one passage and a short quality check.")
    r.sub("Checks completed")
    r.para("All returned jobs ran a Hugging Face dense logit comparison and matched the top token on the reference probe. They also compared streaming and batched cache variants with explicit attention. Timed greedy output was stable across repetitions within each case.")
    r.para("CUDA memcheck and racecheck reported zero errors on the representative fused sliding-window operator. ThreadSanitizer reported a possible race inside prebuilt PyTorch CPU FlashAttention. The report remains unresolved. See the diagnostic logs.",10)

    r.begin("Project and reproduction")
    r.sub("Execution path")
    r.para("Token IDs → token and position embeddings → 36 transformer blocks → final LayerNorm → vocabulary scores → greedy next token. The request owns its cache. CPU runs intra-op operators in a thread pool. The GPU host launches work into one CUDA stream while device tensors stay resident.")
    r.sub("Proposal and team record")
    r.para("The measured scope is GPT-2 Large with batch prefill, persistent KV, 32-token rolling KV, and FlashAttention. The original proposal, quoted success criterion, team roster, EIDs and contribution records are needed to finish the course submission. The benchmark source snapshot records its starting revision and the measured configuration.")
    r.sub("Rebuild and inspect")
    r.para("The raw ZIP includes the pinned checkpoint fetch, Modal launch code, prompt and validation inputs, all per-trial measurements and hardware counters, PNG charts, and REPRODUCE.md. Rebuild the PDF locally from the included data with the command below.")
    r.line("python large_study/brief.py",r.y,10,"Courier")
    r.y-=27
    r.para("References. OpenAI GPT-2 Large checkpoint and GPT-2 paper, Dao et al. (2022) FlashAttention, PyTorch 2.6.0, NVIDIA Nsight Compute and A10 documentation. The supplied ECE 379K reporting sheets informed the validation and reproduction checks.",10)
    r.close()
    return report.PDF

if __name__=="__main__":
    print(build(provisional="--interim" in sys.argv))
