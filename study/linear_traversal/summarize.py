"""Validate the traversal timing file and record medians and run metadata."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--validation-log", type=Path, required=True)
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--compiler", required=True)
    args = parser.parse_args()
    with args.trials.open() as csv_file:
        trials = list(csv.DictReader(csv_file))
    groups = {}
    for case in ("strided", "contiguous"):
        rows = [row for row in trials if row["configuration"] == case]
        assert sorted(int(row["repeat"]) for row in rows) == [1, 2, 3]
        assert all(int(row["linear_calls"]) == 960 and int(row["generated_tokens"]) == 20 for row in rows)
        groups[case] = {f"median_{metric}": median(float(row[metric]) for row in rows)
                        for metric in ("total_s", "linear_s", "other_s")}
    log = args.validation_log.read_text()
    error = float(re.search(r"First-step maximum absolute logit error: (\S+)", log)[1])
    ids = [int(i) for i in re.search(r"Identical output IDs across all runs: (.*)", log)[1].split()]
    assert len(trials) == 6 and error <= .001 and len(ids) == 25
    report = {
        "model": "GPT-2 Small",
        "parameters": 124439808,
        "checkpoint_sha256": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
        "cpu": args.cpu,
        "threads": 1,
        "compiler": args.compiler,
        "flags": ["-std=c++17", "-O2"],
        "source_commits": {"strided": "be379e2", "contiguous": "3da2cc7"},
        "prompt_tokens": 5,
        "generated_tokens": 20,
        "kv_cache": False,
        "repeats": 3,
        "first_step_max_abs_logit_error": error,
        "matching_sequence_ids": ids,
        "linear_calls_per_request": 960,
        "example_weight_stride_bytes": {"strided": 12288, "contiguous": 4},
        "example_weight_stride_shape": [768, 3072],
        "results": groups,
        "total_speedup": groups["strided"]["median_total_s"] / groups["contiguous"]["median_total_s"],
        "linear_speedup": groups["strided"]["median_linear_s"] / groups["contiguous"]["median_linear_s"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
