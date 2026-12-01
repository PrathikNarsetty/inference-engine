"""Modal runner for the matched GPT-2 inference experiments."""
import json
from pathlib import Path
import modal
from modal_gpu import weights_image

app = modal.App("gpt2-optimization-study")
image = (weights_image
         .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
         .pip_install("tiktoken==0.9.0", "psutil==6.1.1")
         .run_commands("python -c \"import tiktoken; tiktoken.get_encoding('gpt2')\"")
         .add_local_python_source("modal_gpu")
         .add_local_file(Path(__file__).parent / "helpers.h", "/opt/helpers.h")
         .add_local_dir(Path(__file__).parent / "study", "/opt/study",
                        ignore=["__pycache__/**", "*.pyc"]))

@app.function(image=image, gpu="A10G", cpu=4, memory=12288, timeout=3600)
def worker(job):
    import sys
    sys.path.insert(0, "/opt/study")
    from bench import run_job
    return run_job(job)

@app.local_entrypoint()
def main(prepare: bool = False):
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "study"))
    if prepare:
        return
    from plan import BACKENDS
    out = Path("study_results")
    out.mkdir(exist_ok=True)
    # Run validation to completion before any timed trials.
    checks = list(worker.map([(b, "validate") for b in BACKENDS]))
    (out / "validation.json").write_text(json.dumps(checks, indent=2))
    jobs = [(b, "benchmark") for b in BACKENDS]
    results = []
    for result in worker.map(jobs):
        results.append(result)
        print(result["backend"], "completed", len(result["rows"]), "trials", flush=True)
    (out / "measurements.json").write_text(json.dumps(results, indent=2))

@app.function(image=image, cpu=2, memory=4096, timeout=600)
def score_responses(examples):
    """Score each unique generated continuation with the same dense FP32 judge."""
    import sys
    sys.path.insert(0, "/opt/study")
    import torch
    import torch.nn.functional as F
    from engine import Engine
    torch.set_num_threads(2)
    with torch.inference_mode():
        model = Engine("cpu")
        scores = []
        for prompt, response in examples:
            sequence = torch.tensor(prompt + response)
            logits = model.forward(sequence[:-1], all_logits=True)[len(prompt)-1:]
            scores.append(F.cross_entropy(logits, sequence[len(prompt):]).item())
    return scores

@app.local_entrypoint()
def score():
    out = Path("study_results")
    data = json.loads((out / "measurements.json").read_text())
    data.extend(json.loads((out / "combined.json").read_text()))
    unique = {(tuple(r["prompt_ids"]),tuple(r["generated_ids"])) for group in data for r in group["rows"]}
    examples = [(list(p),list(a)) for p,a in sorted(unique)]
    results = score_responses.remote(examples)
    (out / "response_scores.json").write_text(json.dumps([
        dict(prompt_ids=p,generated_ids=a,dense_response_nll=v)
        for (p,a),v in zip(examples,results)],indent=2))

@app.local_entrypoint()
def combined():
    """Optional all-on check kept separate from the matched contrasts."""
    out = Path("study_results")
    validation = json.loads((out / "validation.json").read_text())
    backends = [v["backend"] for v in validation]
    results = list(worker.map([(b,"combined") for b in backends]))
    (out / "combined.json").write_text(json.dumps(results,indent=2))

@app.function(image=image, cpu=4, memory=8192, timeout=600)
def compare_int8_prefill():
    """Paired four-thread CPU test on one worker, using identical packed weights."""
    import random
    import sys
    import time
    import torch
    import tiktoken
    sys.path.insert(0, "/opt/study")
    from bench import compile_sources
    from engine import Engine, generate
    from plan import NEW, PASSAGE
    compile_sources()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        ids = torch.tensor(tiktoken.get_encoding("gpt2").encode(PASSAGE)[:256])
        dense = Engine("cpu")
        packed = Engine("cpu", quantized=True)
        packed.tiled_int8_prefill = False
        expected = packed.forward(ids)
        packed.tiled_int8_prefill = True
        actual = packed.forward(ids)
        err = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=.001)
        cases = ["fp32", "int8_original", "int8_tiled"]
        outputs = {}
        rows = []
        rng = random.Random(101)
        for rep in range(6):
            rng.shuffle(cases)
            for case in cases:
                model = dense if case == "fp32" else packed
                model.tiled_int8_prefill = case == "int8_tiled"
                start = time.perf_counter()
                tokens, first, _ = generate(model, ids, "baseline", NEW, time.perf_counter)
                end = time.perf_counter()
                outputs[case] = tokens.tolist()
                if rep:
                    rows.append(dict(case=case, rep=rep, total_ms=(end-start)*1000,
                                     ttft_ms=(first-start)*1000))
            assert outputs["int8_original"] == outputs["int8_tiled"]
    return dict(max_int8_logit_difference=err, generated_ids=outputs, trials=rows)

@app.local_entrypoint()
def int8_prefill():
    result = compare_int8_prefill.remote()
    Path("study_results/int8_prefill.json").write_text(json.dumps(result, indent=2))
