import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from results import *
FIG=OUT/"figures"
FIG.mkdir(exist_ok=True)
colors={"cpu1":"#245970","cpu4":"#B0561E","cpu8":"#6953A2","cpu16":"#A7406B","cpu32":"#488296","cpu64":"#9A731A",
        "cpu128":"#A1492D","cpu256":"#46525C","gpu":"#13765E"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
def axis(ax,label,log=False):
    ax.set_xscale("log",base=2);ax.set_xticks(NS,labels=NS);ax.set_xlabel("Prompt length N (tokens)")
    ax.set_ylabel(label);ax.grid(axis="y",alpha=.22)
    if log:ax.set_yscale("log")
def store(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=155,bbox_inches="tight",pad_inches=.09);plt.close(fig)
def figures(S, backends=BS):
    def point(b,n,c,key):
        return S.get((b,n,c),{}).get(key,float("nan"))
    handles=[Line2D([],[],color=colors[b],lw=2,label=LABEL[b]) for b in backends]+[
        Line2D([],[],color="#333",ls="--",marker="s",mfc="white",label="Off"),
        Line2D([],[],color="#333",marker="o",label="On")]
    for ix,(title,(off,on)) in enumerate(PAIRS.items()):
        fig,ax=plt.subplots(figsize=(7.2,2.9))
        for b in backends:
            for flag,case in enumerate((off,on)):
                ys=[point(b,n,case,"total_ms") for n in NS]
                ax.plot(NS,ys,color=colors[b],ls="-" if flag else "--",marker="o" if flag else "s",mfc=colors[b] if flag else "white")
                ax.vlines(NS,[point(b,n,case,"total_min_ms") for n in NS],[point(b,n,case,"total_max_ms") for n in NS],color=colors[b],alpha=.4)
        axis(ax,"Total time (ms, log scale)",True)
        ax.legend(handles=handles,ncol=6 if len(backends)>5 else (4 if len(backends)>3 else 5),loc="upper left",bbox_to_anchor=(0,1.32 if len(backends)>3 else 1.21),frameon=False,fontsize=8)
        store(fig,f"contrast-{ix}")
    palette=plt.get_cmap("tab10").colors
    styles=["-","--","-.",":","--","-.",":","-"]
    marks=["o","s","D","v","^","x","+","*"]
    metrics=[("total_ms","Request time (ms)",True),("prefill_ms","Prefill (ms)",True),
        ("ttft_ms","TTFT (ms)",True),("decode_ms_token","Decode (ms/token)",True),
        ("retained_kv_mib","Retained KV (MiB)",False),("peak_rss_mib","Peak host RSS (MiB)",False),
        ("perplexity","Held-out perplexity",True),("dense_response_nll","Response NLL (nats/token)",False),
        ("projected_positions_per_layer","Positions per layer",True),("visible_qk_pairs","Visible attention pairs",True),
        ("block_forward_calls","Block calls",True),("tok_s","Generated tokens/s",True),
        ("decode_ms","Seven decode steps (ms)",True),("first_head_ms","First selection (ms)",True),
        ("cpu_s","Process CPU time (s)",True),("major_faults","Major page faults",False),
        ("minor_faults","Minor page faults",False)]
    gpu_metrics=[("gpu_util_pct","GPU active (%)"),("memory_busy_pct","Memory busy (%)"),("gpu_allocated_mib","GPU allocated (MiB)"),
                 ("gpu_reserved_mib","GPU reserved (MiB)"),("vram_used_mib","Device VRAM (MiB)"),("power_w","Board power (W)"),
                 ("sm_clock_mhz","SM clock (MHz)"),("mem_clock_mhz","Memory clock (MHz)"),("temp_c","Temperature (°C)")]
    for key,label,log in metrics+[(k,l,False) for k,l in gpu_metrics]:
        panels=("gpu",) if key in dict(gpu_metrics) else backends
        columns=min(len(panels),3)
        rows=(len(panels)+columns-1)//columns
        fig,axes=plt.subplots(rows,columns,figsize=(8,2.75*rows),squeeze=False,layout="constrained")
        for b,ax in zip(panels,axes.flat):
            for i,c in enumerate(CASES):
                ax.plot(NS,[point(b,n,c,key) for n in NS],label=NAMES[c],color=palette[i],ls=styles[i],marker=marks[i],ms=4)
            has_positive = any((point(b,n,c,key) or 0) > 0 for n in NS for c in CASES)
            axis(ax,label,log and has_positive)
            ax.set_title(LABEL[b])
        for ax in list(axes.flat)[len(panels):]:
            ax.set_axis_off()
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside upper center",ncol=4,frameon=False,fontsize=8)
        store(fig,key)
