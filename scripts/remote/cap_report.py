#!/usr/bin/env python
# Compact report of cap_round summaries (profile configs + finished runs).
import glob
import json

paths = sorted(glob.glob("/root/cv/eval_results/cap_round/*_summary.json")
               + glob.glob("/root/cv/eval_results/cap_round/*/preds_summary.json"))
for path in paths:
    d = json.load(open(path))
    name = path.split("/")[-1].replace("_summary.json", "")
    if name == "preds":  # run summaries live in <run_name>/preds_summary.json
        name = path.split("/")[-2]
    if "median" in d:  # profile summary
        m = d["median"]
        print(f"{name:26s} attn={d['attn']:<18} t_vis={m['t_vis']:.3f}  t_prefill1={m['t_prefill1']:.3f}  "
              f"t_full64={m['t_full']:.3f}  dec/tok={m['t_decode_per_token']:.4f}  "
              f"peak={max(d['peak_gib_max'].values()):.2f}GiB  n_vis={d['mean_n_vis']:.0f}")
    elif d.get("task") == "ocrbench" or "final_score_of_1000" in d:
        lat = d.get("latency_s", {})
        print(f"{name:26s} score={d['final_score_of_1000']}  cap={d['max_pixels']}  "
              f"lat_mean={lat.get('mean', -1):.3f}s  lat_med={lat.get('median', -1):.3f}s  "
              f"peak={d.get('peak_gib', -1):.2f}GiB")
    else:
        lat = d.get("latency_s", {})
        key = ("relaxed_overall_pct" if "relaxed_overall_pct" in d
               else "mme_total" if "mme_total" in d else "?")
        print(f"{name:26s} {key}={d.get(key)}  cap={d['max_pixels']}  "
              f"lat_mean={lat.get('mean', -1):.3f}s  peak={d.get('peak_gib', -1):.2f}GiB")
