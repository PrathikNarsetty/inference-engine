"""Run the project on an ephemeral Modal A10G from the repository root."""
from pathlib import Path
import subprocess

import modal

root = Path(__file__).resolve().parent
work = Path("/work")
app = modal.App("llm-inferencer")
base = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11"
).entrypoint([])

smoke_image = base.add_local_file(root / "cuda/smoke.cu", "/work/smoke.cu")
weights_image = (
    base.pip_install("numpy==1.26.4", "safetensors==0.5.3")
    .add_local_file(root / "modal_tools/export_gpt2.py", "/opt/export_gpt2.py", copy=True)
    .run_commands("python /opt/export_gpt2.py")
)

infer_image = weights_image

# Mount the current working sources after the cached model layer.
if modal.is_local():
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix in {".cpp", ".h", ".hpp", ".cu", ".cuh"}:
            infer_image = infer_image.add_local_file(path, str(work / path.name))
    for path in sorted((root / "cuda").rglob("*")):
        if path.suffix in {".cu", ".cuh", ".h", ".hpp"} and path.name != "smoke.cu":
            infer_image = infer_image.add_local_file(path, str(work / path.relative_to(root)))


def compile_and_run(sources):
    subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], check=True)
    subprocess.run(["nvcc", "-O3", "-std=c++17", "-arch=sm_86", "-I.", *sources,
                    "-o", "/tmp/inferencer"], cwd=work, check=True)
    subprocess.run(["/tmp/inferencer"], cwd=work, check=True)


@app.function(image=smoke_image, gpu="A10G", timeout=300)
def smoke():
    compile_and_run(["smoke.cu"])


@app.function(image=infer_image, gpu="A10G", memory=4096, timeout=900)
def infer():
    sources = sorted(work.glob("*.cpp")) + sorted(work.glob("*.cu"))
    sources += sorted(p for p in (work / "cuda").rglob("*.cu") if p.name != "smoke.cu")
    compile_and_run([str(p) for p in sources])
