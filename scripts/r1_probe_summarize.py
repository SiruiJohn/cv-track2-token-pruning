# R1 Stage-0 probe summarizer: paired deltas + bootstrap CIs (gate S0 decision).
# Usage: python r1_probe_summarize.py <probe.jsonl>
import json
import sys

import numpy as np

BUDGETS = ("50", "70")
PAIRS = (("A1", "A0"),   # merge value (main control)
         ("A2", "A1"),   # random-content control
         ("AOR", "A1"),  # oracle weighting over uniform
         ("AORR", "A1"))  # oracle content replacement


def main():
    path = sys.argv[1]
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    print(f"n={len(rows)}  (gold-logprob currency; positive delta = better)\n")
    rng = np.random.default_rng(0)
    for b in BUDGETS:
        print(f"== budget {b}% ==")
        for hi, lo in PAIRS:
            d = np.array([r["budgets"][b]["lp"][hi] - r["budgets"][b]["lp"][lo]
                          for r in rows if b in r["budgets"]])
            if len(d) == 0:
                continue
            boots = [float(np.mean(rng.choice(d, len(d)))) for _ in range(10000)]
            lo95, hi95 = np.percentile(boots, [2.5, 97.5])
            sig = "*" if lo95 > 0 or hi95 < 0 else " "
            print(f"  Δ({hi}−{lo}): mean={d.mean():+.4f}  CI95=[{lo95:+.4f},{hi95:+.4f}]{sig}"
                  f"  win={np.mean(d > 0):.0%}  median={np.median(d):+.4f}")
        d_full = np.array([r["budgets"][b]["lp"]["A1"] - r["lp_full"] for r in rows
                           if b in r["budgets"]])
        print(f"  gap(A1 vs full): mean={d_full.mean():+.4f}  (recovery headroom reference)")
        print()


if __name__ == "__main__":
    main()
