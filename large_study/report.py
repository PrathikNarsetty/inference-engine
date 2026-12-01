"""Build the course report and figures from the completed Modal measurements."""
from pathlib import Path
import csv
import sys
import json
from statistics import median, mean

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.lib.colors import HexColor, black, white

from figures import FIG, figures, plt, store
from results import OUT, BS, EXTENDED, FULL, WIDE, NS, CASES, NAMES, LABEL, PAIRS, dataset, savecsv

PDF = Path("output/pdf/GPT-2 Large performance report.pdf")
INK = "#172E38"
ACCENT = "#126C64"
LEFT = 47
WIDTH = 518

def read(name):
    return json.loads((OUT / (name + ".json")).read_text())

class Report:
    def __init__(self):
        PDF.parent.mkdir(parents=True, exist_ok=True)
        self.pdf = Canvas(str(PDF), pagesize=(612, 792))
        self.pdf.setTitle("GPT-2 Large inference on CPU and GPU")
        self.page = 0

    def begin(self, title, strap="ECE 379K / INFERENCE ENGINE"):
        if self.page:
            self.pdf.showPage()
        self.page += 1
        self.pdf.setFillColor(HexColor(ACCENT))
        self.pdf.rect(LEFT, 754, WIDTH, 2, fill=1, stroke=0)
        self.line(strap, 734, 9, "Helvetica-Bold", ACCENT)
        self.line(title, 697, 23, "Helvetica-Bold")
        self.line("GPT-2 Large  /  Modal CPU and NVIDIA A10", 32, 8)
        self.pdf.drawRightString(565, 32, str(self.page))
        self.y = 672

    def line(self, s, y, size=11, font="Helvetica", color=INK, x=LEFT):
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawString(x, y, s)

    def para(self, text, size=11):
        for ln in simpleSplit(text, "Helvetica", size, WIDTH):
            self.line(ln, self.y, size)
            self.y -= size + 4
        self.y -= 8

    def sub(self, text):
        self.y -= 7
        self.line(text, self.y, 13, "Helvetica-Bold", ACCENT)
        self.y -= 22

    def table(self, headers, rows, widths, size=9):
        row_height = size + 10
        for i, row in enumerate([headers, *rows]):
            self.pdf.setFillColor(HexColor("#DDEBE8" if i == 0 else ("#F0F4F5" if i % 2 else "#FFFFFF")))
            self.pdf.rect(LEFT, self.y - 5, sum(widths), row_height, fill=1, stroke=0)
            x = LEFT + 6
            for val, width in zip(row, widths):
                self.line("–" if str(val).startswith("nan") else str(val), self.y, size, "Helvetica-Bold" if i == 0 else "Helvetica", x=x)
                x += width
            self.y -= row_height
        self.y -= 8

    def image(self, name, height):
        im = ImageReader(str(FIG / (name + ".png")))
        w, h = im.getSize()
        scale = min(WIDTH / w, height / h)
        self.pdf.drawImage(im, LEFT + (WIDTH-w*scale)/2, self.y-height+(height-h*scale)/2, w*scale, h*scale)
        self.y -= height + 9

    def close(self):
        self.pdf.save()

def parse_ncu():
    result = {}
    for name, run in read("ncu").items():
        table = [ln for ln in run["stdout"].splitlines() if ln.startswith('"')]
        assert run["code"] == 0 and len(table) == 8
        result[name] = {row["Metric Name"]: float(row["Metric Value"].replace(",", "")) for row in csv.DictReader(table)}
    savecsv("ncu-metrics.csv", [dict(kernel=k, metric=m, value=v) for k, metrics in result.items() for m,v in metrics.items()])
    return result

def diagram(r):
    rows = [
        ("CPU path", "Request thread", "PyTorch intra-op pool", "Host weights + KV"),
        ("GPU path", "CPU launch thread", "CUDA stream", "Device weights + KV"),
        ("Telemetry", "Sampling thread", "NVML / process RSS", "Samples in worker JSON"),
    ]
    c = r.pdf
    for label, *parts in rows:
        r.line(label, r.y, 10, "Helvetica-Bold")
        y = r.y - 40
        for i, part in enumerate(parts):
            x = LEFT + i * 178
            c.setStrokeColor(black)
            c.roundRect(x, y, 160, 28, 4, fill=0)
            r.line(part, y + 10, 9, color="#111111", x=x+7)
            if i < 2:
                c.line(x+160,y+14,x+177,y+14)
                c.line(x+173,y+17,x+177,y+14)
                c.line(x+173,y+11,x+177,y+14)
        r.y -= 62

def build(interim=False):
    global PDF
    if interim:
        PDF = PDF.with_name("GPT-2 Large interim report.pdf")
    backends = BS if interim else FULL
    s = dataset(allow_missing=interim, backends=backends)
    pending = [(b,n) for b in backends for n in NS if (b,n,"all") not in s]
    figures(s, backends)
    scale_file = "cpu-diagnostic" if interim else "cpu-scaling-64core"
    cpu, gpu, ncu = read(scale_file), read("gpu-diagnostic"), parse_ncu()
    def m(b,c,k="total_ms",n=256):
        return s.get((b,n,c),{}).get(k,float("nan"))
    times = {t: median(x["total_ms"] for x in cpu["sweep"] if x["threads"] == t) for t in sorted({x["threads"] for x in cpu["sweep"]})}
    speed = {t: times[1]/v for t,v in times.items()}
    serial = (1/speed[4]-.25)/.75
    fig, ax = plt.subplots(figsize=(6.6,2.65))
    ax.plot(list(speed), list(speed), "--", color="#555555", label="Ideal")
    ax.plot(list(speed), list(speed.values()), "-o", color=ACCENT, label="Measured")
    if len(speed)>5:
        ax.set_xscale("log",base=2)
        ax.set_yscale("log",base=2)
        ax.set_yticks([1,2,4,8,16,32,64,128,256],labels=[1,2,4,8,16,32,64,128,256])
    ax.set(xticks=list(speed), xlabel="CPU intra-op threads", ylabel="Speedup over 1 thread")
    ax.set_xticklabels(list(speed))
    ax.grid(alpha=.23); ax.legend(frameon=False)
    store(fig, "cpu-scaling")
    tr = gpu["trace"]
    u = tr["union_ms"]
    wait = u["sync"] - tr["sync_device_overlap_ms"]
    host_gap = tr["wall_ms"] - tr["device_union_ms"] - wait
    fig, ax = plt.subplots(figsize=(7,1.35))
    left = 0
    for label, val, col in (("Kernel active",u["kernels"],"#126C64"),("Other device",tr["device_union_ms"]-u["kernels"],"#789C9A"),
                            ("Sync-only",wait,"#000000"),("Host / gaps",host_gap,"#B8C7CC")):
        ax.barh(0,val,left=left,color=col,label=label); left += val
    ax.set(yticks=[],xlabel="Instrumented wall time (ms)")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=4,frameon=False,fontsize=8)
    store(fig,"gpu-phase-trace")
    r = Report()
    r.begin("1. Summary", "ECE 379K / INTERIM MEASUREMENTS" if interim else "ECE 379K / INFERENCE ENGINE")
    if interim:
        missing = ", ".join(f"{LABEL[b]} at N={n}" for b,n in pending)
        r.para("Interim report on the original experiment grid. Extended CPU measurements are in progress." +
               (f" Dashes mark pending measurements for {missing}." if pending else ""))
    r.para("We measured how four inference optimizations change the time, memory use, and output of GPT-2 Large on single-threaded CPU, multithreaded CPU, and an NVIDIA A10 GPU.", 14)
    r.para("The same 774-million-parameter checkpoint ran on all three backends. At each prompt length, one request generated eight tokens by greedy selection. We compared batched prompt processing, a persistent key/value cache, a 32-token rolling cache with local attention, and FlashAttention.")
    r.sub("Request latency at 256 prompt tokens")
    r.table(["Modal backend","Sequential reference","Full stack","Speedup"],
            [[LABEL[b],f"{m(b,'base')/1000:.3f} s",f"{m(b,'all')/1000:.3f} s",f"{m(b,'base')/m(b,'all'):.2f}×"] for b in backends],[116,143,136,123])
    r.para("Values are medians of three warm requests. CPU uses FP32 and GPU uses FP16. Within each backend the precision stays fixed across variants.")
    r.sub("What changed")
    r.para(f"On the A10, batching alone reduced first-token latency at N=256 from {m('gpu','base','ttft_ms'):.1f} ms to {m('gpu','batch','ttft_ms'):.1f} ms. With batching already enabled, retaining K/V reduced the seven follow-on decode steps from {m('gpu','batch','decode_ms'):.1f} ms to {m('gpu','batch_cache','decode_ms'):.1f} ms.")
    r.para(f"The full stack retained {m('gpu','all','retained_kv_mib'):.2f} MiB of GPU K/V storage at N=256, versus {m('gpu','batch_cache','retained_kv_mib'):.2f} MiB with a full cache. The window can change generated tokens. Appendix C includes scores and the exact outputs.")
    r.para("The original proposal and roster were unavailable. Section 5 records the observed scope and Section 6 lists the ownership evidence available from the repository.")

    r.begin("2. What we built")
    diagram(r)
    r.para("Figure A. One worker handles a request. The launch thread drives one CUDA stream on GPU. On CPU, PyTorch distributes eligible operators over the intra-op pool. The monitor reads counters during a separate replay.")
    r.sub("Inference and ownership")
    r.para("Token and position embeddings feed 36 transformer blocks with 20 attention heads and a hidden size of 1,280. Each block applies LayerNorm, a combined Q/K/V projection, causal attention and its output projection, then a LayerNorm and 1,280 → 5,120 → 1,280 MLP with GELU. Both sublayers use residual connections. The last position passes through final LayerNorm and the tied vocabulary projection.")
    r.para("Weights are immutable after loading. The request owns its token buffer and its per-layer cache. CPU operators complete at call boundaries and CUDA kernels execute in stream order. The monitor reads process and device counters. It does not access model tensors.")
    r.sub("Data movement and design decisions")
    r.para("The benchmark places input IDs on the target device before timing. The profiled I/O variant copies IDs to GPU and generated IDs back with explicit tensor copies. Phase timestamps synchronize the GPU, and the request does not pipeline separate transfers with computation.")
    r.para("The study moved to GPT-2 Large and replaced the earlier INT8 experiment with fused attention. Batched prefill processes all tokens of one prompt together. Persistent KV makes decode operate on a single new position. The local version writes the latest 32 entries into fixed-size slots while preserving absolute token positions.")

    r.begin("3. Correctness")
    hf = {b:max(read(f"{b}-{n}")["validation"]["hf_max_abs"] for n in NS if (b,n,"all") in s) for b in backends}
    errs = {b:max(x for n in NS if (b,n,"all") in s for a in read(f"{b}-{n}")["validation"]["cache_batch_errors"].values() for x in a) for b in backends}
    r.para("Each Modal job checked dense logits against Hugging Face GPT2LMHeadModel, using the last position of the first nine prompt tokens and matching the top token. A separate 35-token test checked batched and streamed logits against the explicit attention path at the same window setting. FP16 rounding and reduction order allow small differences.")
    r.table(["Backend","HF max |Δ logit|","Cache / batch max |Δ|","Abs. tolerance"],
            [[LABEL[b],f"{hf[b]:.6f}",f"{errs[b]:.6f}",".020 CPU" if b!="gpu" else "1.50 GPU"] for b in backends],[103,136,160,119])
    r.para("The benchmark asserts repeatable generated IDs for all three timed repetitions within every backend, variant and length. A local score checks the expected computation with a reduced window. Held-out perplexity measures the impact of reducing access to prior tokens.")
    r.sub("Concurrency checks")
    r.table(["Check","Workload on Modal","Outcome"],[
        ["GCC ThreadSanitizer","CPU 4T, full stack, N=40","Race report in PyTorch worker"],
        ["CUDA memcheck","A10, fused local operator, N=256","0 errors"],
        ["CUDA racecheck","A10, fused local operator, N=256","0 hazards reported"]],[140,192,186])
    r.para("The CPU run stopped at a ThreadSanitizer report between allocation and a worker write in libtorch_cpu's fused attention. The installed PyTorch and OpenMP libraries are prebuilt. The run leaves that report unresolved and cannot establish race freedom. The CUDA sanitizer checks cover the fused operator on a single layer using a known all-ones input.")
    r.sub("Coverage")
    r.para("Validation runs automatically before timing. The upstream repository had no observed GitHub Actions workflows. Quality measurement uses eight held-out tokens per length from one fixed passage. Cross-backend output may differ with numeric precision. We did not test long-context quality or concurrent serving.")

    r.begin("4. Performance")
    r.sub("4.1 Method")
    r.para(f"Modal x86 CPU workers ran PyTorch 2.6.0 with FP32 and intra-op pools of {', '.join(str(x)[3:] for x in backends if x.startswith('cpu'))} threads. The CPU diagnostics worker reported AMD family 25 / model 1, with the SKU masked. The GPU worker reported NVIDIA A10 and used FP16 on the CUDA 12.4 build. The study uses prebuilt kernels and makes no custom compiler flag changes. The grid uses separate workers. Runtime placement and worker variation affect cross-worker CPU comparisons. Figure 1 provides the same-worker scaling result.")
    r.para("One original passage supplies 16-, 64-, and 256-token prefixes. Each case gets an untimed warmup with teacher forcing, then three interleaved greedy requests. Plots use medians and show min–max on the matched latency charts. Times include request buffer setup, prefill, first-token selection and seven further decode steps. Tokenization, checkpoint loading, H2D and final D2H are outside those timers.")
    r.sub("4.2 Baselines")
    r.para("On each backend, the reference prefills token by token with temporary KV, discards that KV at the end of prefill, and recomputes the growing prefix during decode. It uses explicit attention. Rolling uses the cache-only case as its control because it needs retained K/V. Sections 4.3 and Appendix A show the combined stack and matched contrasts.")
    r.sub("4.3 Same-worker CPU scaling")
    r.image("cpu-scaling",205)
    points = ", ".join(f"{t}T {times[t]:.0f} ms" for t in times)
    r.para(f"Figure 1. Full stack, N=256, eight generated tokens, three warm runs per point on one Modal CPU worker. Medians were {points}. Four threads gave {speed[4]:.2f}×, with an effective Amdahl serial fraction of {serial:.0%} from the 1T and 4T points.",10)

    r.begin("4.3 Runtime vs. prompt length")
    r.image("total_ms",230)
    r.para("Figure 2. Warm request latency for all eight variants on each Modal backend. N is the prompt length and the vertical axes are logarithmic. Each point is the median of three requests.",10)
    r.sub("Request medians at N=256")
    table_backends = BS if interim else EXTENDED
    r.table(["Configuration", *[LABEL[b] + " (ms)" for b in table_backends]],
        [[NAMES[c],*[f"{m(b,c):,.1f}" for b in table_backends]] for c in CASES],
        [143] + [375 / len(table_backends)] * len(table_backends))
    r.para("The stack adds batching, then KV retention, then the rolling window, then fused attention. Appendix A isolates each switch. Appendix B includes phase times and telemetry. The final report includes 32–256-thread medians in Appendix D.")

    r.begin("4.4 Where the time goes")
    r.image("gpu-phase-trace",112)
    r.para(f"Figure 3. One instrumented A10 full-stack request at N=256, with input and output copies included. Kernels were active for {u['kernels']:.2f} of {tr['wall_ms']:.2f} ms across {tr['kernel_count']:,} launches. H2D and D2H took {u['h2d']*1000:.2f} and {u['d2h']*1000:.2f} µs. Synchronization overlapped device activity by {tr['sync_device_overlap_ms']:.3f} ms. Host work and gaps include dispatch and profiler overhead.",10)
    r.sub("A10 kernel counters")
    def counter(k,key):
        return ncu[k][key]
    cols = ("sm__throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__warps_active.avg.pct_of_peak_sustained_active","l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio",
            "smsp__sass_average_branch_targets_threads_uniform.pct")
    r.table(["Kernel","SM %","DRAM %","Occup. %","Sect./req.","Uniform %"],
        [[title,*[f"{counter(k,col):.1f}" for col in cols]] for k,title in (("flash","Local flash (256)"),("gemm","MLP up (256)"),("gemv","MLP up (1)"))],[131,72,73,80,81,81])
    r.para("Nsight Compute profiled one warm launch per operator shape. Clocks and caches were left uncontrolled. SM and DRAM figures are percentages of sustained peak. Occupancy is achieved active warps. Sectors per request depend on lane activity and access width. Branch uniformity describes sampled branch targets. The raw counters preserve the units.",10)
    bw = counter("gemv","dram__bytes.sum") / counter("gemv","gpu__time_duration.sum")
    flop = 2*256*1280*5120/counter("gemm","gpu__time_duration.sum")/1000
    r.para(f"The single-row up projection moved about {bw:.0f} GB/s, against the vendor peak of 600 GB/s. The 256-row up projection delivered about {flop:.1f} TFLOP/s, against an A10 dense FP16 tensor peak of 125 TFLOP/s. The single-row projection shows stronger DRAM pressure, consistent with less reuse of the weights.",10)
    r.sub("CPU scaling and end-to-end headroom")
    end_scaling = (f" The 64-core worker exposed {cpu['affinity_count']} logical CPUs. The minimum median was "
                   f"{min(times.values()):.0f} ms at {min(times,key=times.get)} threads. The 128- and 256-thread "
                   "pools oversubscribed the worker." if 256 in times else "")
    r.para(f"The full CPU stack reached {speed[4]:.2f}× with four threads.{end_scaling} The effective serial fraction includes dispatch, limited parallelism and shared resources. The same-worker sweep does not identify whether CPU bandwidth, scheduling or another shared resource limits scaling. Kernel time accounted for {u['kernels']/tr['wall_ms']:.0%} of the instrumented GPU wall time. Halving kernel time alone could only reduce that trace by about {u['kernels']/2/tr['wall_ms']:.0%}.",10)

    r.begin("4.5 From bottleneck to change")
    r.sub("Persistent KV removed repeated projections")
    r.para("The batched-only variant had already shortened prefill, but each subsequent token still reprocessed the growing prefix. Keeping per-layer K/V allowed the next step to project only the new token and read earlier keys and values.")
    r.table(["A10 at N=256","TTFT (ms)","Decode (ms)","Total (ms)","Projected rows/layer"],
        [[NAMES[c],*[f"{m('gpu',c,k):,.1f}" for k in ("ttft_ms","decode_ms","total_ms")],f"{m('gpu',c,'projected_positions_per_layer'):,}"] for c in ("batch","batch_cache","batch_ring","all")],
        [136,80,88,87,127])
    r.para("Each row represents three timed requests. Decode covers the seven tokens after the first. Projected rows are derived from the inference loop. These counts explain why retaining KV cuts work in the MLP and QKV projections as well as attention.")
    r.sub("Ring cache and FlashAttention")
    r.para(f"At N=256, the ring reduced retained GPU cache capacity from {m('gpu','batch_cache','retained_kv_mib'):.2f} to {m('gpu','batch_ring','retained_kv_mib'):.2f} MiB. Held-out perplexity changed from {m('gpu','batch_cache','perplexity'):.2f} to {m('gpu','batch_ring','perplexity'):.2f}. At N=64 GPU perplexity also rose from 20.70 to over 78,000. The narrow window is unsuitable for preserving quality on this passage.")
    r.para(f"Fusing attention after batching and rolling changed the A10 median from {m('gpu','batch_ring'):.1f} to {m('gpu','all'):.1f} ms. Stand-alone FlashAttention changed the sequential reference from {m('gpu','base'):.1f} to {m('gpu','flash'):.1f} ms. For this passage, batch plus full KV is the measured option that retains dense-context quality while cutting GPU latency.")
    g256 = read("gpu-256")["cases"]
    local_attention = [g256[c]["component_ms"]["prefill"]["attention"] for c in ("batch_ring","all")]
    r.para(f"A separate event-timed prefill probe across all 36 A10 blocks put the eager local attention span at {local_attention[0]:.1f} ms and the fused span at {local_attention[1]:.1f} ms. The eager implementation launches separate score, mask, softmax and value operations per tile. The fused kernel avoids materializing a full score matrix and reduces those dispatches.", 10)
    r.sub("Sustained replay telemetry")
    phase = {k:mean(v["gpu_util_pct"] for v in p["samples"] if v["t"]-p["samples"][0]["t"]>=.5) for k,p in gpu["phases"].items()}
    r.para(f"Separate A10 full-stack phase replays at N=256 sampled approximately {phase['prefill']:.0f}% GPU activity during prefill and {phase['decode']:.0f}% during one-token decode. These NVML averages describe utilization during warm replay. They use a different sampling boundary from the profiler trace and the per-kernel occupancy counter.")
    r.para("Appendices B and C include memory, power, fault counts, measured timing and generated text. Host RSS is sampled, and GPU allocated/reserved values come from allocator peaks. Retained KV is the allocated tensor capacity. Modal did not expose memory pressure stall counters, so page faults and sampled memory are the available host signals.")

    r.begin("5. Against the proposal")
    r.para("The signed proposal and design document were unavailable. The quoted criterion, its met/partly met/not met rating and the risk-by-risk comparison require the original text.")
    r.para("The implemented scope covers single-request inference on CPU and GPU, including batched prefill, persistent KV, rolling KV with 32-token attention, and FlashAttention. The benchmark adds a combined stack and moves to GPT-2 Large. The earlier quantization experiment is outside this study.")
    r.sub("Observed risks")
    r.para("Local attention can alter the response. The benchmark tracks held-out perplexity and preserves generated IDs and text. The CPU FlashAttention sanitizer result remains open. The GPU counter capture required leaving clock and cache controls at their defaults.")
    r.sub("6. Team and process")
    r.para("The source history at the start of this study showed six commits attributed to Adiv Padgilwar. The GitHub repository showed no pull requests, Actions workflows, or milestones in the inspected metadata. Commit history alone cannot establish ownership or individual contributions.")
    r.para("Team name, member names and EIDs, ownership, and each member's four role contributions require team records. The rubric asks for evidence for the Technical Lead / Architect, Project Manager, Concurrency Specialist / Performance Engineer, and Software Engineer / QA Lead roles.")
    r.sub("Retrospective")
    r.para("A reference logit check before timing made it possible to catch model-path errors before collecting a full benchmark. Separate timing and profiling runs kept the primary latency estimates independent of profiler and telemetry overhead. A sanitizer-compatible build of the CPU backend and multi-passage quality checks would make the next evaluation more conclusive.")

    r.begin("7. Reproducing our results")
    r.para("The raw bundle contains the exact benchmark source snapshot, measurements, plots and reproduction commands. The starting Git revision was 1e81c0b2301a0a11aa66c91a80f78b8afbeaf958. The large-model benchmark lives in the snapshot. A submitted Git tag and teammate fresh-clone sign-off are pending.")
    for command in ("modal run large_modal.py", "modal run large_modal.py::extended_cpu",
                    "modal run large_modal.py::wide_scaling",
                    "modal run large_modal.py::wide_grid --min-threads 32 --max-threads 256",
                    "modal run large_modal.py::diagnostic", "modal run large_modal.py::counters",
                    "python large_study/report.py"):
        r.line(command,r.y,10,"Courier");r.y-=20
    r.para("The Modal entry points request A10G for GPU, 4 to 64 physical cores for timing workers and 24 GiB per timing container. Setting the PyTorch intra-op thread count selects each CPU variant. Prompts are in study/plan.py and worker code in large_study/runner.py. The model fetch pins the checkpoint revision and verifies SHA-256. See REPRODUCE.md in the bundle for local dependencies and file roles.")
    r.sub("References")
    for ref in ("Radford et al. (2019). Language Models are Unsupervised Multitask Learners. OpenAI.",
                "OpenAI. GPT-2 Large checkpoint. Hugging Face model openai-community/gpt2-large.",
                "Dao et al. (2022). FlashAttention. arXiv 2205.14135.",
                "PyTorch 2.6.0 and Hugging Face Transformers 4.48.3.",
                "NVIDIA. A10 Tensor Core GPU Datasheet and Nsight Compute Profiling Guide.",
                "ECE 379K. ProjectReport-379K.pdf and report-skeleton.md."):
        r.para(ref,10)

    pairs=list(PAIRS)
    for i in range(0,len(pairs),2):
        r.begin("Appendix A. Optimization contrasts")
        for j in range(i,min(i+2,len(pairs))):
            r.sub(pairs[j]);r.image(f"contrast-{j}",210)
            off,on=PAIRS[pairs[j]]
            r.para(f"Off = {NAMES[off]}. On = {NAMES[on]}. Bars show min–max across three warm runs.",9)
    plots=sorted(p.stem for p in FIG.glob("*.png") if p.stem not in {"cpu-scaling","gpu-phase-trace"} and not p.stem.startswith("contrast-"))
    for i in range(0,len(plots),2):
        r.begin("Appendix B. Timing and telemetry")
        for key in plots[i:i+2]:
            r.sub(key.replace("_"," ").capitalize());r.image(key,240)
        r.para("One eight-token completion per request. Timing points use three-run medians. GPU telemetry uses separate warm replay samples. See the raw bundle for values, measurement windows and units.",9)
    for b in backends:
        r.begin("Appendix C. Response quality")
        for n in NS:
            r.sub(f"{LABEL[b]} · {n} prompt tokens")
            if (b,n,"all") not in s:
                r.para("Measurements pending.")
                continue
            d=read(f"{b}-{n}")
            for c in ("batch_cache","all"):
                item=d["cases"][c]
                value=item["text"].replace("\n"," ").strip()
                r.para(f"{NAMES[c]}  |  PPL {item['perplexity']:.2f}  |  response NLL {item['dense_response_nll']:.2f}  |  {value!r}",10)
        r.para("PPL uses the next eight tokens from the source passage. Response NLL scores the generated eight tokens with dense attention under the same backend precision. Appendix C excerpts the dense and full-stack results. responses.csv includes each configuration and all token IDs.",9)
    if not interim:
        r.begin("Appendix D. Wide CPU thread pools")
        r.para("Modal accepted up to 64 physical cores per worker in this workspace. The 32-thread grid requested 32 cores. The 64-, 128-, and 256-thread grid requested and capped usage at 64 cores. The dedicated scaling worker exposed 64 logical CPUs. Treat 128 and 256 as oversubscription measurements.")
        r.image("cpu-scaling",222)
        r.sub("Warm request medians at N=256")
        r.table(["Configuration", *[LABEL[b]+" (ms)" for b in WIDE]],
                [[NAMES[c], *[f"{m(b,c):,.1f}" for b in WIDE]] for c in CASES],
                [158]+[90]*4)
    r.close()
    return s

if __name__ == "__main__":
    build(interim="--interim" in sys.argv)
