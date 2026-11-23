"""Replay OCRBench routes at the exact estimated token cost of fixed VZ70."""
import argparse
import itertools
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import torch

# Allow project imports when running with Python -I.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import A800, ROOT, atomic_write, boot_binary, comparison_seed, file_sha256, json_text, load_jsonl
from compose_eval import HEAD, head_scores
from eval_fixed_threshold import TIERS, retained_per_tier
from eval_gain_indomain import delta_values, predict_delta
from eval_gain_indomain_ocr import DEV, EVAL, OUT as PRIOR, QUOTA, RUNS, SEEDS, SPLITS, load_corpus, stratified_split
from train_gain_head import assign_by_probability

OUT = ROOT / "eval_results" / "token_cap_ocr"
RANDOM_DRAWS = 200


def solve_exact(costs, values, budget):
    """Multiple-choice knapsack with integer costs and an equality constraint."""
    costs, values = np.asarray(costs), np.asarray(values, dtype=np.float64)
    if (costs.shape != values.shape or costs.ndim != 2 or costs.shape[1] != 3
            or len(costs) == 0 or costs.dtype.kind not in "iu"
            or np.any(costs < 0) or not np.isfinite(values).all()):
        raise ValueError("expected finite values and nonnegative integer costs, both [n, 3]")
    minima = costs.min(axis=1)
    cap = int(budget - minima.sum())
    weights = costs - minima[:, None]
    if cap < 0 or cap > weights.max(axis=1).sum():
        raise ValueError("budget outside feasible cost range")
    prev = np.full(cap + 1, -np.inf)
    prev[0] = 0.0
    picks = np.zeros((len(costs), cap + 1), dtype=np.uint8)
    for i, (row, utility) in enumerate(zip(weights, values)):
        curr = np.full_like(prev, -np.inf)
        for tier, weight in enumerate(row):
            w = int(weight)
            if w > cap:
                continue
            candidate = prev[:cap + 1 - w] + utility[tier]
            better = candidate > curr[w:]
            curr[w:][better] = candidate[better]
            picks[i, w:][better] = tier
        prev = curr
    if not np.isfinite(prev[cap]):
        raise ValueError("no route at the requested exact cost")
    route = np.empty(len(costs), dtype=np.uint8)
    remainder = cap
    for i in range(len(costs) - 1, -1, -1):
        route[i] = picks[i, remainder]
        remainder -= int(weights[i, route[i]])
    if remainder or costs[np.arange(len(costs)), route].sum() != budget:
        raise RuntimeError("knapsack backtracking did not reproduce the target cost")
    return route


def check_solver():
    rng = np.random.default_rng(20)
    for n in range(1, 6):
        for _ in range(8):
            costs = rng.integers(1, 10, size=(n, 3))
            values = rng.integers(-8, 9, size=(n, 3))
            rows = np.arange(n)
            by_cost = {}
            for route in itertools.product(range(3), repeat=n):
                cost = int(costs[rows, route].sum())
                value = int(values[rows, route].sum())
                by_cost[cost] = max(by_cost.get(cost, -np.inf), value)
            for budget, optimum in by_cost.items():
                chosen = solve_exact(costs, values, budget)
                assert costs[rows, chosen].sum() == budget
                assert values[rows, chosen].sum() == optimum
    try:
        solve_exact(np.array([[1, 3, 5]]), np.zeros((1, 3)), 2)
    except ValueError:
        pass
    else:
        raise AssertionError("solver accepted unreachable budget")


def dev_percentile(dev, eval_):
    ordered = np.sort(dev)
    lo = np.searchsorted(ordered, eval_, side="left")
    hi = np.searchsorted(ordered, eval_, side="right")
    return (lo + hi) / (2 * len(ordered))


def rule_values(percentiles, costs):
    increments = (percentiles[:, None] - [0.42, 0.70]) * np.diff(costs, axis=1)
    return np.column_stack((np.zeros(len(percentiles)), np.cumsum(increments, axis=1)))


def comparison(a, b, name, divisor=1):
    seed = comparison_seed(name)
    diff, ci = boot_binary(a, b, seed, scale=1 / divisor)
    return {"diff": round(diff, 3), "ci95": [round(float(v), 3) for v in ci], "seed": str(seed)}


def run_split(split, corpus, head, prompts):
    dev, ev = stratified_split(corpus["cats"], split)
    X, Y = corpus["X"], corpus["Y"][ev]
    nvis = corpus["nvis"]
    n = nvis[ev]
    ids = np.arange(len(ev))
    prior_path = PRIOR / f"routes_split{split}.jsonl"
    with prior_path.open(encoding="utf-8") as f:
        prior = [json.loads(line) for line in f]
    if len(prior) != EVAL:
        raise ValueError(f"{prior_path}: unexpected row count")
    for j, (i, row) in enumerate(zip(ev, prior)):
        expected = (j, i, corpus["cats"][i], int(n[j]), *Y[j])
        observed = (row["eval_pos"], row["orig_idx"], row["question_type"], row["n_vis"],
                    row["y50"], row["y70"], row["y100"])
        if observed != expected or abs(row["head_score"] - head[i]) > 2e-6:
            raise ValueError(f"{prior_path}: row {j} does not match features/outcomes")
    by_tier = retained_per_tier(n)
    costs = np.column_stack([by_tier[t] for t in TIERS])
    budget, vanilla = int(costs[:, 1].sum()), int(n.sum())
    trn = np.random.default_rng(1000 + split).permutation(DEV)[70:]
    XT = X[np.asarray(dev)[trn]]
    Xn = (X[ev] - XT.mean(0, keepdims=True)) / (XT.std(0, keepdims=True) + 1e-6)
    inputs = [prior_path]
    routes = {"fixed_vz70": np.full(len(ev), 1, dtype=np.uint8)}
    for name, scores in (("p1_cap", head), ("nvis_cap", nvis)):
        routes[name] = solve_exact(costs, rule_values(dev_percentile(scores[dev], scores[ev]), costs), budget)
    for seed in SEEDS:
        path = PRIOR / f"ckpt_split{split}_delta_seed{seed}.pt"
        inputs.append(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        values, _, _ = delta_values(predict_delta(state, X.shape[1], Xn))
        prior_route = assign_by_probability(values, QUOTA).tolist()
        if prior_route != [r[f"tier_indomain_delta_seed{seed}"] for r in prior]:
            raise ValueError(f"split {split}, seed {seed}: checkpoint did not reproduce quota route")
        routes[f"delta_seed{seed}"] = solve_exact(costs, values, budget)

    # The original rules and quota routes are context, not exact-cost controls.
    original = {label: np.asarray([TIERS.index(r[f"tier_{label}"]) for r in prior]) for label in (
        "p1_fixed", "p1_transductive_dev", "xbench_v3_seed0", "nvis_fixed",
        *(f"indomain_{family}_seed{s}" for family in ("delta", "v3") for s in SEEDS))}
    key = f"token_cap_ocr:split{split}"
    seed = comparison_seed(f"{key}:random")
    rng = np.random.default_rng(seed)
    # Freeze routes before composing any outcomes. Draws use the same solver and budget.
    random_routes = np.stack([solve_exact(costs, rule_values(rng.random(len(ev)), costs), budget)
                              for _ in range(RANDOM_DRAWS)])
    if not np.all(costs[ids, random_routes].sum(axis=1) == budget):
        raise ValueError("random route violated the exact cost")
    random_items = Y[ids, random_routes]
    random_totals = random_items.sum(axis=1)

    def describe(route):
        used = int(costs[ids, route].sum())
        return {"score_correct_out_of_300": int(Y[ids, route].sum()), "estimated_kept_total": used,
                "estimated_aggregate_retention": used / vanilla,
                "tier_counts": dict(zip(TIERS, np.bincount(route, minlength=3).tolist()))}

    methods = {k: describe(route) for k, route in routes.items()}
    for entry in methods.values():
        if entry["estimated_kept_total"] != budget:
            raise ValueError("route violated the exact cost")
    base = {a: Y[ids, route] for a, route in routes.items()}
    pairs = {}
    for a, scores in base.items():
        if a == "fixed_vz70":
            continue
        refs = ("fixed_vz70", "p1_cap", "nvis_cap") if a.startswith("delta") else ("fixed_vz70",)
        for b in refs:
            pairs[f"{a}_vs_{b}"] = comparison(scores, base[b], f"{key}:{a}:{b}")
    pairs["delta_seed_mean_vs_fixed_vz70"] = comparison(
        sum(base[f"delta_seed{s}"] for s in SEEDS), len(SEEDS) * base["fixed_vz70"],
        f"{key}:delta_mean:fixed_vz70", len(SEEDS))
    for b in ("p1_cap", "nvis_cap"):
        pairs[f"delta_seed_mean_vs_{b}"] = comparison(sum(base[f"delta_seed{s}"] for s in SEEDS),
            len(SEEDS) * base[b], f"{key}:delta_mean:{b}", len(SEEDS))
    pairs["delta_seed0_vs_random_mean"] = comparison(RANDOM_DRAWS * base["delta_seed0"],
        random_items.sum(axis=0), f"{key}:delta0:random_mean", RANDOM_DRAWS)
    counts = np.stack([(random_routes == t).sum(axis=1) for t in range(3)], axis=1)
    summary = {"split_seed": split, "n_eval": len(ev), "original_token_sum_from_features": vanilla,
               "estimated_target_kept_total": budget, "target_retention": budget / vanilla,
               "methods": methods, "original_routes_different_protocol": {k: describe(v) for k, v in original.items()},
               "random": {"draws": RANDOM_DRAWS, "seed": str(seed), "mean": float(random_totals.mean()),
                          "sd": float(random_totals.std()), "estimated_kept_total_each": budget,
                          "mean_tier_counts": dict(zip(TIERS, counts.mean(axis=0).tolist()))},
               "paired_exploratory": pairs}
    records = []
    for j, i in enumerate(ev):
        records.append({"eval_pos": j, "orig_idx": i, "question_type": corpus["cats"][i],
                        "n_vis": int(n[j]), "prompt_tokens_unpruned": int(prompts[i]),
                        "estimated_cost_by_tier": dict(zip(TIERS, costs[j].tolist())),
                        "correct_by_tier": dict(zip(TIERS, Y[j].tolist())),
                        "tier_by_method": {k: TIERS[v[j]] for k, v in routes.items()},
                        "random_tier_indices": random_routes[:, j].tolist()})
    return summary, records, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    check_solver()
    if args.self_test:
        print("knapsack brute-force checks passed")
        return
    torch.set_num_threads(1)
    corpus = load_corpus()
    feature_prefix = ROOT / "features" / "ocrbench"
    head = head_scores(feature_prefix, torch.load(HEAD, map_location="cpu", weights_only=False))
    pred_paths = [A800 / r / "preds.jsonl" for r in RUNS.values()]
    prompts_by_tier = [np.array([r["prompt_tokens"] for r in sorted(load_jsonl(p).values(),
                                                                   key=lambda row: row["idx"])]) for p in pred_paths]
    if any(not np.array_equal(prompts_by_tier[-1], p) for p in prompts_by_tier[:-1]):
        raise ValueError("pre-pruning prompt lengths differ across tiers")
    if np.any(prompts_by_tier[-1] <= corpus["nvis"]):
        raise ValueError("feature visual count is incompatible with total prompt length")
    inputs = [*pred_paths, *(p.with_name("preds_summary.json") for p in pred_paths),
              feature_prefix.with_suffix(".pt"), feature_prefix.with_suffix(".jsonl"), HEAD,
              *(ROOT / "scripts" / name for name in ("eval_ocrbench.py", "extract_features.py",
                 "eval_gain_indomain_ocr.py", "eval_gain_indomain.py", "eval_fixed_threshold.py",
                 "compose_eval.py", "train_gain_head.py", "bootstrap_ci.py", "eval_token_cap_ocr.py")),
              ROOT / "scripts" / "remote" / "a800_chain.sh",
              ROOT / "VisionZip" / "code" / "Qwen2_5_VL" / "qwen2_5vl_visionzip.py"]
    results, records = [], []
    for split in SPLITS:
        result, items, used = run_split(split, corpus, head, prompts_by_tier[-1])
        results.append(result)
        records.append(items)
        inputs.extend(used)
        print(f"split {split}: {result['estimated_target_kept_total']} estimated tokens | "
              + ", ".join(f"{k} {v['score_correct_out_of_300']}" for k, v in result["methods"].items())
              + f" | random {result['random']['mean']:.2f}", flush=True)
    repeats = Counter(r["orig_idx"] for items in records for r in items)
    summary = {"schema_version": 1, "protocol": {
        "budget": "exact estimated retained token sum of assigning every item in split to VZ70",
        "measurement": "n_vis from frozen feature pass, with matching OCR preprocessing (262144/1048576 pixel limits and small-crop handling); logs only verify total pre-pruning prompt lengths, not independent visual counts",
        "cost": "int(dominant_ratio * n_vis) + max(int(.05*n_vis),1); vanilla keeps n_vis",
        "solver": "multiple-choice knapsack DP on incremental integer costs; first tier wins exact DP ties",
        "rule": "dev midrank empirical percentile of P1 logit or n_vis, with marginal utilities (percentile - [.42,.70]) times cost increment",
        "random": "iid U(0,1) percentiles instead of feature scores, same solver and exact estimated cost; not uniform over feasible routes or tier-count matched",
        "delta": "checkpoint reconstruction from split dev-train features only; seed 0 first, seeds 1/2 sensitivity; no new training",
        "inference": "exploratory, unadjusted 95% paired item bootstrap (10000 draws) conditional on saved allocations; random SD is across routes, not an item confidence interval",
        "overlap": "no pooled inference; holdouts overlap and training sets overlap",
        "label_use": "held-out correctness only used after routing for scoring and alignment checks",
    }, "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                   "torch": str(torch.__version__), "scipy": scipy.__version__, "device": "cpu"},
        "eval_unique_items": len(repeats), "eval_slots": sum(repeats.values()),
        "eval_item_multiplicity": dict(sorted(Counter(repeats.values()).items())),
        "inputs": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(set(inputs))},
        "splits": results}
    args.out.mkdir(parents=True, exist_ok=True)
    for split, items in zip(SPLITS, records):
        text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in items)
        atomic_write(args.out / f"routes_split{split}.jsonl", text)
    atomic_write(args.out / "summary.json", json_text(summary))


if __name__ == "__main__":
    main()
