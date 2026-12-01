"""GPT-2 Large isolated and combined optimization measurements."""
from pathlib import Path
import json
import modal
from modal_gpu import weights_image
root=Path(__file__).parent
app=modal.App("gpt2-large-attention-study")
image=(weights_image.pip_install("torch==2.6.0",index_url="https://download.pytorch.org/whl/cu124")
       .pip_install("tiktoken==0.9.0","psutil==6.1.1")
       .run_commands("python -c \"import tiktoken; tiktoken.get_encoding('gpt2')\"")
       .add_local_file(root/"large_study/fetch.py","/opt/large_fetch.py",copy=True)
       .run_commands("python /opt/large_fetch.py")
       .pip_install("transformers==4.48.3")
       .add_local_python_source("modal_gpu")
       .add_local_file(root/"study/plan.py","/opt/large/plan.py")
       .add_local_dir(root/"large_study","/opt/large",ignore=["__pycache__/**"]))

@app.function(image=image,gpu="A10G",cpu=4,memory=24576,timeout=3600)
def measure(backend,n):
    import sys
    sys.path.insert(0,"/opt/large")
    from runner import run
    return run(backend,n)

@app.function(image=image,cpu=4,memory=24576,timeout=5400)
def host(backend,n):
    import sys
    sys.path.insert(0,"/opt/large")
    from runner import run
    return run(backend,n)

@app.local_entrypoint()
def main(prepare:bool=False):
    if prepare: return
    out=Path("large_results")
    out.mkdir(exist_ok=True)
    jobs=[(b,n) for n in (16,64,256) for b in ("gpu","cpu4","cpu1")]
    calls=[(measure if b=="gpu" else host).spawn(b,n) for b,n in jobs]
    for call in calls:
        result=call.get()
        b,n=result["backend"],result["n"]
        (out/f"{b}-{n}.json").write_text(json.dumps(result,indent=2))
        print(b,n,"completed",flush=True)

@app.function(image=image,gpu="A10G",cpu=4,memory=24576,timeout=1000)
def gpu_diag():
    import sys
    sys.path.insert(0,"/opt/large")
    from diagnostics import gpu_profile
    return gpu_profile()
@app.function(image=image,cpu=4,memory=24576,timeout=900)
def cpu_diag():
    import sys
    sys.path.insert(0,"/opt/large")
    from diagnostics import cpu_profile
    return cpu_profile()
@app.local_entrypoint()
def diagnostic():
    jobs=[("gpu",gpu_diag.spawn()),("cpu",cpu_diag.spawn())]
    for name,call in jobs:
        Path(f"large_results/{name}-diagnostic.json").write_text(json.dumps(call.get(),indent=2))

@app.function(image=image,gpu="A10G",cpu=2,memory=8192,timeout=700)
def hardware():
    import sys
    sys.path.insert(0,"/opt/large")
    from diagnostics import shell
    counters="gpu__time_duration.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,smsp__sass_average_branch_targets_threads_uniform.pct"
    return {k:shell(["ncu","--clock-control","none","--cache-control","none","--profile-from-start","off","--metrics",counters,"--csv",sys.executable,"/opt/large/ncu_probe.py",k],180) for k in ("flash","gemm","gemv")}
@app.local_entrypoint()
def counters():
    Path("large_results/ncu.json").write_text(json.dumps(hardware.remote(),indent=2))

@app.function(image=image, cpu=8, memory=24576, timeout=5400)
def host8(n):
    return host.local("cpu8", n)

@app.function(image=image, cpu=16, memory=24576, timeout=5400)
def host16(n):
    return host.local("cpu16", n)

@app.function(image=image, cpu=16, memory=24576, timeout=1800)
def cpu_scaling():
    import sys
    sys.path.insert(0, "/opt/large")
    from diagnostics import cpu_profile
    return cpu_profile((1, 2, 4, 8, 16), run_tsan=False)

@app.local_entrypoint()
def extended_cpu():
    """Add 8T/16T timing and a same-worker thread sweep."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(f"cpu{threads}-{n}", function.spawn(n))
            for n in (16, 64, 256)
            for threads, function in ((8, host8), (16, host16))]
    jobs.append(("cpu-scaling", cpu_scaling.spawn()))
    out = Path("large_results")
    out.mkdir(exist_ok=True)

    def save(job):
        name, call = job
        result = call.get()
        temp = out / (name + ".tmp")
        temp.write_text(json.dumps(result, indent=2))
        temp.replace(out / (name + ".json"))
        print(name, "completed", flush=True)

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(save, jobs))

@app.function(image=image, cpu=(64,64), memory=24576, timeout=3600)
def wide_cpu_scaling():
    import os
    import sys
    sys.path.insert(0, "/opt/large")
    from diagnostics import cpu_profile
    result = cpu_profile((1, 2, 4, 8, 16, 32, 64, 128, 256), run_tsan=False)
    result.update(physical_cores_requested=64, physical_core_limit=64,
                  logical_cpu_count=os.cpu_count(), affinity_count=len(os.sched_getaffinity(0)))
    return result

@app.local_entrypoint()
def wide_scaling():
    out = Path("large_results")
    out.mkdir(exist_ok=True)
    result = wide_cpu_scaling.remote()
    temp = out / "cpu-scaling-64core.tmp"
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(out / "cpu-scaling-64core.json")

@app.function(image=image, cpu=(32,32), memory=24576, timeout=5400, max_containers=2)
def host32(n):
    return host.local("cpu32", n)

@app.function(image=image, cpu=(64,64), memory=24576, timeout=5400, max_containers=3)
def host_wide(threads, n):
    return host.local(f"cpu{threads}", n)

@app.local_entrypoint()
def wide_grid(min_threads: int = 32, max_threads: int = 64):
    """Run the matched grid on wide CPUs. Modal caps physical cores at 64."""
    from concurrent.futures import ThreadPoolExecutor
    job_args = [(t, n) for n in (16,64,256) for t in (32,64,128,256)
                if min_threads <= t <= max_threads]
    out = Path("large_results")
    out.mkdir(exist_ok=True)

    def run_job(args):
        threads, n = args
        name = f"cpu{threads}-{n}"
        path = out / (name + ".json")
        if path.exists():
            return
        result = host32.remote(n) if threads == 32 else host_wide.remote(threads,n)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2))
        temp.replace(path)
        print(name, "completed", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_job, job_args))
