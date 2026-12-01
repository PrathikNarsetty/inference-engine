# GPT-2 inference engine

## GPT-2 Large benchmark results

The study covers 16, 64, and 256 prompt tokens, eight configurations, and
three warm timing runs per configuration. It includes CPU thread pools of
1, 4, 8, 16, 32, 64, 128, and 256, plus the NVIDIA A10. The 128- and
256-thread tests ran under a 64-core allocation.

- [10-page results report](output/pdf/GPT-2%20Large%20results.pdf)
- [Results presentation](output/pptx/GPT-2%20Large%20speedup.pptx)
- [Raw results bundle](large_results/GPT-2%20Large%20raw%20results.zip)
- [All 648 timing trials](large_results/trials.csv) and [summary medians](large_results/summary.csv)
- [Plots](large_results/figures), [GPU counters](large_results/ncu-metrics.csv), and [response scores](large_results/responses.csv)
- [Modal reproduction commands](large_study/REPRODUCE.md)

The earlier GPT-2 Small CPU traversal optimization has a separate
[matched timing dataset](large_results/linear-traversal.csv),
[summary](large_results/linear-traversal.json), and
[reproduction instructions](study/linear_traversal/README.md).

The GPT-2 Large runner is in `large_modal.py` and `large_study/`.
The `study_results/` directory contains the earlier GPT-2 study.

## Run GPT-2 on a Modal A10G

From the repository root, Codex or a developer can launch either job:

```sh
.venv/bin/modal run modal_gpu.py::infer
.venv/bin/modal run modal_gpu.py::smoke
```

The first command uploads the working C++ and CUDA sources, builds the executable with NVCC for compute capability 8.6, and runs the five-pass benchmark on the same remote machine. Output streams to the terminal. Modal stops the ephemeral app when the command finishes.

The existing inference operations run on the remote CPU. To use the attached GPU for an operation, define a host-callable function in a `.cu` file under `cuda/`, declare it in a header, and call it from the inference code. The launcher compiles and links those CUDA files into the benchmark. The separate smoke command compiles a small kernel, launches it, and checks the value copied back from device memory.

The inference image builds the notebook's little-endian float32 exports from the public GPT-2 checkpoint, verifies its SHA-256, and caches the weights on Modal. Editing project sources reuses the weight layer.

On a new machine, run the one-time setup first:

```sh
python3 -m venv .venv
.venv/bin/pip install 'modal>=1,<2'
.venv/bin/modal token new
```
