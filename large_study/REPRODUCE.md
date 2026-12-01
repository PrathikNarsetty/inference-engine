# Reproducing the GPT-2 Large study

The source snapshot in this archive accompanies 648 timing trials and the diagnostic runs. The study started from Git revision `1e81c0b2301a0a11aa66c91a80f78b8afbeaf958` of `https://github.com/adiv06/inference-engine`. The accompanying files capture the working implementation and the report generator.

## Rebuild on Modal

Extract the archive and run from its root. Use a Modal workspace with CPU and A10G access and a local Python 3.11+ environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r large_study/report-requirements.txt
modal run large_modal.py
modal run large_modal.py::extended_cpu
modal run large_modal.py::wide_scaling
modal run large_modal.py::wide_grid --min-threads 32 --max-threads 256
modal run large_modal.py::diagnostic
modal run large_modal.py::counters
python large_study/brief.py
```

The Modal commands allocate fresh workers and can use billed compute. To reproduce figures and the PDF from the supplied raw results, use only the install and final Python commands. For a rerun that preserves the original measurements, extract the ZIP into a separate directory.

The Modal image uses CUDA 12.4 on Ubuntu 22.04 and prebuilt PyTorch 2.6.0. Its checkpoint fetch in `large_study/fetch.py` verifies the pinned GPT-2 Large weights with SHA-256. It also prepares the legacy checkpoint export through the shared image definition. Timed inference loads GPT-2 Large only. The three prompt prefixes and next-eight-token targets use the original passage in `study/plan.py`.

## Original C++ traversal experiment

The GPT-2 Small traversal comparison uses a separate six-trial dataset:
`linear-traversal.csv` and `linear-traversal.json`. It is not part of the
648 GPT-2 Large timing trials. Reproduce it from a Git clone with the
historical commits and the Small checkpoint exports. See
`study/linear_traversal/README.md`.

## Files

- Backend and length JSON files contain prompt IDs, output IDs, numerical checks, section timings, work counts, response scores, and samples.
- `summary.csv` has one row per backend, prompt length and configuration. Times are warm medians. Per-backend memory figures include sampled host RSS and estimated allocated KV. Throughput uses eight generated tokens divided by total milliseconds.
- `trials.csv` retains individual trials, host process CPU time, page faults, and memory stall microseconds where the kernel exposes pressure stall information.
- `components.csv` measures projection, attention, cache update, output projection, MLP, and vocabulary times separately. The sequential prefill probe covers the last prompt token. The batched probe covers the entire prompt. Decode probes cover its first follow-on step.
- `telemetry.csv` contains sampled RSS and NVML activity, memory-busy time, VRAM, power, clocks, and temperature. GPU replay gauges are averaged after the first half second. Allocator statistics are peaks.
- `responses.csv` contains outputs and scores. Held-out perplexity covers the next eight real tokens. Dense response NLL scores each generated continuation under dense attention on its originating backend.
- Diagnostic JSON contains the same-worker CPU thread sweep, sanitizer logs, phase-isolated GPU telemetry, the GPU trace summary, and the original Nsight Compute CSV capture. `ncu-metrics.csv` gives the extracted kernel counters.

## Modal runs

- [Benchmark grid](https://modal.com/apps/akhil-krish-work/main/ap-z0qa6M5Gt8KTZjy8ags7Gl)
- [CPU and GPU diagnostics](https://modal.com/apps/akhil-krish-work/main/ap-PTNCeZxU3fYsl3M7Nhdh5H)
- [Nsight Compute counters](https://modal.com/apps/akhil-krish-work/main/ap-bQqFLPZELciPgeQv5hPdeg)

- [8T and 16T CPU grid and scaling sweep](https://modal.com/apps/akhil-krish-work/main/ap-mooX0AlUz7kZl834PBBVnJ)

- [Same-worker scaling through 256 threads](https://modal.com/apps/akhil-krish-work/main/ap-bOz0YG0NxEBIUc1slnu4bD)
- [32T and 64T matched grid](https://modal.com/apps/akhil-krish-work/main/ap-gZ5fScgVwsq7jk7wy6nK9V)
- [128T and 256T matched grid under the 64-core cap](https://modal.com/apps/akhil-krish-work/main/ap-DQLtZIRHRzx1GKHhMqqoVB)
