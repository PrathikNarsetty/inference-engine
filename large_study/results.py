"""Verify the experiment grid and export easy-to-analyze tables."""
import csv,json,statistics,math
from pathlib import Path
OUT=Path("large_results")
NS=(16,64,256)
BS=("cpu1","cpu4","gpu")
EXTENDED=("cpu1","cpu4","cpu8","cpu16","gpu")
WIDE=("cpu32","cpu64","cpu128","cpu256")
FULL=EXTENDED[:-1]+WIDE+EXTENDED[-1:]
LABEL={b: f"CPU {b[3:]}T" for b in FULL if b.startswith("cpu")}
LABEL["gpu"]="A10 GPU"
CASES=("base","batch","cache","flash","ring","batch_cache","batch_ring","all")
NAMES=dict(base="Sequential reference",batch="Batch only",cache="Cache only",flash="Flash only",ring="Cache + ring",
           batch_cache="Batch + cache",batch_ring="Batch + ring",all="Full stack")
PAIRS={"Batched prefill":("base","batch"),"KV cache":("base","cache"),
       "Rolling KV + local attention":("cache","ring"),"FlashAttention":("base","flash"),
       "All optimizations":("base","all")}
def savecsv(file,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/file).open("w") as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def dataset(allow_missing=False, backends=BS):
    summary={};allrows=[];samples=[];components=[];responses=[]
    for b in backends:
        for n in NS:
            path=OUT/f"{b}-{n}.json"
            if allow_missing and not path.exists():
                continue
            d=json.loads(path.read_text())
            assert (d["backend"],d["n"],d["weights"])==(b,n,774030080)
            assert set(d["cases"])==set(CASES)
            expected_threads = 1 if b == "gpu" else int(b[3:])
            assert d["threads"] == expected_threads
            assert len(d["prompt_ids"]) == n and len(d["reference_ids"]) == 8
            tolerance = 1.5 if b == "gpu" else .02
            validation = d["validation"]
            assert validation["hf_max_abs"] < tolerance
            assert all(err < tolerance for errors in validation["cache_batch_errors"].values() for err in errors)
            for name,info in d["cases"].items():
                assert len(info["output"]) == 8
                assert math.isfinite(info["perplexity"]) and info["perplexity"] >= 1
                trial=[t for t in d["trials"] if t["case"]==name]
                assert sorted(t["rep"] for t in trial)==[0,1,2]
                for t in trial:
                    assert abs(t["ttft_ms"]+t["decode_ms"]-t["total_ms"])<.001
                    assert abs(t["prefill_ms"]+t["first_head_ms"]-t["ttft_ms"])<.001
                    allrows.append(dict(backend=b,n=n,**t))
                record=dict(backend=b,n=n,case=name)
                for k in ("total_ms","prefill_ms","ttft_ms","decode_ms","decode_ms_token","first_head_ms",
                          "cpu_s","major_faults","minor_faults"):
                    record[k]=statistics.median(t[k] for t in trial)
                for k in ("peak_rss_mib","gpu_allocated_mib","gpu_reserved_mib","retained_kv_mib","perplexity","dense_response_nll"):
                    record[k]=info[k]
                record["tok_s"]=8e3/record["total_ms"]
                record.update(info["logical"])
                record["total_min_ms"]=min(t["total_ms"] for t in trial)
                record["total_max_ms"]=max(t["total_ms"] for t in trial)
                ss=info["samples"]
                for t in ss:samples.append(dict(backend=b,n=n,case=name,**t))
                # Exclude startup window from steady-state GPU samples; retain all raw.
                steady=[t for t in ss if t["t"]-ss[0]["t"]>=.5] or ss
                for k in ("gpu_util_pct","memory_busy_pct","vram_used_mib","power_w","sm_clock_mhz","mem_clock_mhz","temp_c"):
                    record[k]=statistics.mean(t[k] for t in steady if k in t) if any(k in t for t in steady) else None
                for phase,comp in info["component_ms"].items():
                    components.append(dict(backend=b,n=n,case=name,phase=phase,**comp))
                responses.append(dict(backend=b,n=n,case=name,text=info["text"],ids=str(info["output"]),reference_ids=str(d["reference_ids"]),
                                      heldout_nll=info["heldout_nll"],dense_response_nll=info["dense_response_nll"]))
                summary[b,n,name]=record
    savecsv("summary.csv",list(summary.values()));savecsv("trials.csv",allrows)
    savecsv("telemetry.csv",samples);savecsv("components.csv",components);savecsv("responses.csv",responses)
    return summary
