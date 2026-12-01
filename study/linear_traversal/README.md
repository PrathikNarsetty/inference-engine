# GPT-2 Small matrix traversal benchmark

This reproduces the first C++ CPU optimization as a separate historical
experiment. Both paths use the inference code from `be379e2`. The harness
switches only the linear function between that commit's original loop and the
loop from `3da2cc7`. This predates the GPT-2 Large PyTorch/Modal experiments.

The original inner loop fixes an output column and reads weight elements
`W[in, out]` across rows. The new loop fixes one input, walks the weight row
contiguously, and updates double-precision partial sums. It writes the float
output after finishing the row. The 768 × 3,072 MLP up projection changes
the inner weight stride from 12,288 bytes to 4 bytes. This is a calculated
access pattern, independent of cache-counter availability.

The historical weights use the GPT-2 Small FP32 export layout and checkpoint
verified by `modal_tools/export_gpt2.py`. Run from the repository root with
that `exports/` directory and a clone that includes the cited commits.

```sh
python3 study/linear_traversal/run.py --weights /path/to/exports \
  > large_results/linear-traversal.csv 2> /tmp/gpt2-linear-validation.log
python3 study/linear_traversal/summarize.py large_results/linear-traversal.csv \
  --validation-log /tmp/gpt2-linear-validation.log \
  --cpu "$(sysctl -n machdep.cpu.brand_string)" \
  --compiler "$(clang++ --version | head -1)" > large_results/linear-traversal.json
```

Each configuration gets one untimed prompt forward, followed by three
interleaved timed 20-token generations with identical inputs. The harness
checks first-step logits and the generated IDs and reports total time and
time inside the linear functions. It excludes loading and does not use a
KV cache. No hardware cache events were collected.
