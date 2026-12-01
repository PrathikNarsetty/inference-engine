# GPT-2 Small optimization study

Open [the measured results](../study_results/index.html). The four primary plots show total warmed inference time against the number of prompt tokens, with optimization on/off for each backend. Select a metric below them for a comparison across the four experiments.

## Reproduce on Modal

Run from the repository root with the configured Modal profile. The remote image reuses the project's checksum-verified float32 exports. The local plotting script requires Matplotlib.

```sh
.venv/bin/modal run study_modal.py::main
.venv/bin/modal run study_modal.py::combined
.venv/bin/modal run study_modal.py::score
.venv/bin/pip install 'matplotlib>=3.7,<3.10'
.venv/bin/python study/report.py
```

## Workload and controls

GPT-2 Small generates eight greedy tokens, batch size one. Three nested prompt prefixes of the passage in plan.py contain 16, 64 and 256 GPT-2 tokens. Using one passage keeps the suite small. Its three continuation scores are case studies and are too few to estimate general language quality. No EOS early exit during fixed-work timing. Sampling, tokenization, weight loading, device transfer of the prompt, compilation, warmup, output text decoding and offline scoring are outside the timer. Output token selection, input buffer setup and request KV allocation are inside it. Model weights are already resident.

Each measured length has one full warmup and three timed trials. GPU timing synchronizes at start, after selecting the first token, and after the eighth token. Total time includes the prefill/first-token and remaining seven decode steps. Decode milliseconds per token divides only the latter interval by seven. For each condition the plotted point is the median. Whiskers on total-time figures show the minimum and maximum. The phase attribution table uses the same median-total trial for both phases, ensuring that the phase differences sum to the total difference.

The study uses a separate GPT-2 forward pass over the same exports. Dense operators run in PyTorch's native CPU or CUDA libraries, with scaled dot-product attention. The engine uses FP32 activations on CPU and FP16 on A10G. CPU configurations set native intra-op parallelism to one or four and inter-op parallelism to one. GPU host orchestration uses one thread. Comparing CPU to GPU therefore includes precision and backend differences. GPU timings include dispatch. These are end-to-end implementation measurements, not hardware peak throughput. Original C++ floating-point logits and notebook reference IDs independently check the implementation.

| Contrast | Off | On |
|---|---|---|
| Batched prefill | Sequential cached prompt traversal | All prompt positions together with causal attention |
| KV caching | Batched prefill, recompute whole prefix per decode step | Batched prefill, retain each layer’s K and V |
| Rolling KV with sliding-window attention | Full-context dense attention, full cache | All layers use a 32-token causal window and ring storage |
| Weight quantization | Floating-point MLP matrices | Symmetric per-output-channel INT8 MLP weights; activations retain backend precision |

The enabled batched/full-cache/floating-point path is shared between comparisons. Both prefill paths project only the last position to vocabulary scores. Rolling prefill processes bounded query tiles and a local key span, with a mask inside each tile. Decode consumes only the retained keys and values. Absolute position embeddings continue advancing as ring slots wrap. This experiment measures both the changed attention pattern and reduced storage. An additional combined run enables batched prefill, rolling KV and INT8 together.

Quantization covers the two MLP matrices per block. It is weight-only with FP32 scales. CPU uses an OpenMP/SIMD packed-weight kernel; CUDA uses a fused Triton matrix-vector kernel at decode and tiled tensor-core matrix multiplication for multiple rows. Packed weights are consumed directly. Quantization setup is offline relative to timed generation. The native float and custom INT8 kernels have different optimization levels. A timing difference is specific to these implementations.

## Counters and quality

- KV capacity and resident model bytes are exact tensor payload sizes. Count both K and V across all layers. Uncached inference still needs temporary attention tensors, but retains zero KV cache.
- Host RSS is sampled every 2 ms in a separate warmed replay; narrow peaks can be missed. It includes the interpreter, native libraries and CPU allocator. A fresh process is started per variant; prompt lengths run in ascending order within that process.
- CUDA peak allocated and reserved memory use device allocator high-water marks from a separate replay. Driver context and memory outside the PyTorch allocator are excluded. Host RSS and device memory have different scopes.
- Process CPU seconds, major faults and minor faults bracket timed generation. When exposed, PSI is the change in Linux memory-pressure stall microseconds, preferring the cgroup interface. The raw trial records its scope. Host-wide PSI can include other jobs. Unsupported counters are missing. RSS alone does not diagnose memory pressure.
- Projected positions and visible attention pairs are calculated from the execution schedule. Tile padding, masked elements inside GPU tiles and hardware transactions are outside these logical counts.
- Held-out reference perplexity equals the exponential of mean next-token negative log-likelihood over the same eight reference tokens for each length, with the model conditioned on the true preceding tokens.
- Generated response NLL uses the same dense FP32 GPT-2 scorer for every actual generated response. Lower values mean the scorer assigns the wording higher probability. Repetition can score well. This score cannot establish correctness or usefulness.
- Token agreement compares generated IDs with the backend's own dense greedy run. Trial JSON and CSV include prompt IDs, reference IDs and generated IDs/text.

The Modal worker requests four CPUs and an A10G for matched trials; CPU configurations execute their tensors on CPU. Each backend can be scheduled on a different host. The combined runs used separate worker allocations. See hardware metadata in the JSON files. Three repetitions show basic run-to-run variation; these measurements do not establish statistical significance.
