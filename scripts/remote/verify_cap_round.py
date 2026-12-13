# Integrity check over the pulled cap_round results (run locally).
import glob
import json
import os

for f in sorted(glob.glob("eval_results/cap_round/*/preds_summary.json")):
    d = json.loads(open(f, encoding="utf-8").read())
    run = os.path.basename(os.path.dirname(f))
    key = ("final_score_of_1000" if "final_score_of_1000" in d else
           "relaxed_overall_pct" if "relaxed_overall_pct" in d else "mme_total")
    rows = sum(1 for _ in open(os.path.join(os.path.dirname(f), "preds.jsonl"), encoding="utf-8"))
    lat = d["latency_s"]["mean"]
    assert rows == d["n"], (run, rows, d["n"])
    print(f"{run:26s} n={d['n']:4d} {key}={d[key]:>8}  lat={lat:.3f}s  peak={d['peak_gib']:.2f}GiB  "
          f"attn={d.get('attn')}  cap={d.get('max_pixels')}")
print("--- profiles ---")
for f in sorted(glob.glob("eval_results/cap_round/prof_*_summary.json")):
    d = json.loads(open(f, encoding="utf-8").read())
    name = os.path.basename(f).replace("_summary.json", "")
    print(f"{name:28s} n={d['n_items']}  mean_n_vis={d['mean_n_vis']}  "
          f"median_dec/tok={d['median']['t_decode_per_token']:.4f}")
print("--- 4M OOM logs ---")
for f in sorted(glob.glob("eval_results/cap_round/_logs/*4m*.log")):
    tail = open(f, encoding="utf-8", errors="replace").read().strip().splitlines()
    oom = [l for l in tail if "OutOfMemoryError" in l]
    print(os.path.basename(f), "->", (oom[-1][:90] if oom else tail[-1][:90] if tail else "empty"))
