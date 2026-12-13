"""CPU replays that do not need another GPU pass.

Two measurements, both from logs already used for the report:

1. Composed generation latency. For a saved route, each item contributes the
   latency_s recorded in the tier run that supplied its answer. This is the
   batch-1 sum of those separate runs. It does not include a routing forward,
   feature extraction, or peak memory, and it is not the later cap_round clock.

2. OCRBench exact-cost routing on three category-stratified folds whose eval
   sets are disjoint. Direct-delta heads are retrained on each fold's dev
   items only. ChartQA logs have one identity hash per question, so they do
   not identify a shared chart. MME question_id is an image id; a second
   route forces the two questions of an image onto one tier.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_ci import (  # noqa: E402
    A800, ROOT, atomic_write, boot_binary, comparison_seed, file_sha256, json_text, load_jsonl,
)
from compose_eval import HEAD, head_scores  # noqa: E402
from eval_fixed_threshold import BENCHES, TIERS, assign_tiers  # noqa: E402
from eval_gain_indomain import delta_values, predict_delta, train_delta  # noqa: E402
from eval_gain_indomain_ocr import load_corpus  # noqa: E402
from eval_token_cap_ocr import dev_percentile, rule_values, solve_exact  # noqa: E402
from eval_fixed_threshold import retained_per_tier  # noqa: E402

OUT = ROOT / "eval_results" / "local_replay"
N_BOOT = 10000
FOLD_SEED = 0
DELTA_SEEDS = (0, 1, 2)


def boot_mean_diff(a, b, seed, n_boot=N_BOOT):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    totals = np.empty(n_boot)
    for start in range(0, n_boot, 256):
        stop = min(start + 256, n_boot)
        pick = rng.integers(0, n, size=(stop - start, n))
        totals[start:stop] = d[pick].mean(axis=1)
    return float(d.mean()), [float(x) for x in np.percentile(totals, [2.5, 97.5])]


def read_routes(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            rows.append(json.loads(line))
    return rows


def load_clock(run, n):
    path = A800 / run / "preds.jsonl"
    rows = load_jsonl(path)
    if sorted(rows) != list(range(n)):
        raise ValueError(f"{path}: idx is not 0..{n - 1}")
    latency = np.array([float(rows[i]["latency_s"]) for i in range(n)], dtype=np.float64)
    new_tokens = None
    if all("new_tokens" in rows[i] for i in range(n)):
        new_tokens = np.array([int(rows[i]["new_tokens"]) for i in range(n)], dtype=np.int64)
    summary_path = path.with_name("preds_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "latency": latency,
        "new_tokens": new_tokens,
        "summary_mean_unrounded": float(summary["latency_s"]["mean"]),
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": file_sha256(path),
    }


def take(series, indices, tiers):
    idx = np.asarray(indices, dtype=np.int64)
    picked = np.empty(len(idx), dtype=np.float64)
    for t in TIERS:
        mask = np.asarray(tiers) == t
        picked[mask] = series[t][idx[mask]]
    return picked


def latency_block(name, indices, tier_map, clocks, score_map):
    """tier_map: method -> sequence of tier names aligned with indices."""
    reference = np.array(["70"] * len(indices))
    base = take(clocks, indices, reference)
    out = {}
    for method, tiers in tier_map.items():
        tiers = np.asarray(tiers)
        if len(tiers) != len(indices):
            raise ValueError(f"{name}:{method}: route length {len(tiers)} != {len(indices)}")
        picked = take(clocks, indices, tiers)
        diff, ci = boot_mean_diff(
            picked, base, comparison_seed(f"local_replay:{name}:{method}:latency_vs_fixed70"))
        counts = {t: int((tiers == t).sum()) for t in TIERS}
        entry = {
            "n": int(len(indices)),
            "tier_counts": counts,
            "mean_latency_s": round(float(picked.mean()), 4),
            "total_latency_s": round(float(picked.sum()), 2),
            "mean_minus_fixed70_s": round(diff, 4),
            "ci95_mean_diff_s": [round(float(x), 4) for x in ci],
        }
        if score_map is not None and method in score_map:
            entry["composed_score"] = score_map[method]
        tokens = clocks.get("new_tokens")
        if tokens is not None:
            picked_tokens = take(tokens, indices, tiers)
            entry["mean_new_tokens"] = round(float(picked_tokens.mean()), 2)
        out[method] = entry
    return out


def compose_saved_routes():
    fixed = json.loads((ROOT / "eval_results" / "fixed_threshold" / "summary.json")
                       .read_text(encoding="utf-8"))
    blocks = {}
    for name, cfg in BENCHES.items():
        n = cfg["n"]
        clocks = {tier: load_clock(run, n) for tier, run in cfg["runs"].items()}
        routes = read_routes(ROOT / "eval_results" / "fixed_threshold" / f"routes_{name}.jsonl")
        if [row["idx"] for row in routes] != list(range(n)):
            raise ValueError(f"{name}: saved route idx is not contiguous")
        methods = ["p1", "p1_transductive", "s_mean", "n_vis"]
        summary_key = {"p1_transductive": "transductive_p1"}
        tier_map = {f"fixed_{t}": np.full(n, t) for t in TIERS}
        score_map = {}
        for t in TIERS:
            stored = fixed["benchmarks"][name]["fixed_totals"][t]
            score_map[f"fixed_{t}"] = stored["correct_items"] if isinstance(stored, dict) else stored
        for method in methods:
            tiers = [row[f"tier_{method}"] for row in routes]
            tier_map[method] = tiers
            composed = np.array([row[f"composed_{method}"] for row in routes])
            if name == "chartqa":
                got = round(float(composed.sum()) * cfg["scale"], 2)
            elif name == "mme":
                got = int(composed.sum())
            else:
                got = int(composed.sum())
            stored = fixed["benchmarks"][name]["rules"][summary_key.get(method, method)]["composed_score"]
            if name == "mme":
                stored = int(stored)
            if got != stored:
                raise ValueError(f"{name}:{method}: recomposed {got} != stored {stored}")
            score_map[method] = got
        lat = {t: clocks[t]["latency"] for t in TIERS}
        if all(clocks[t]["new_tokens"] is not None for t in TIERS):
            lat["new_tokens"] = {t: clocks[t]["new_tokens"] for t in TIERS}
        blocks[name] = {
            "clock": {t: {"path": clocks[t]["path"], "sha256": clocks[t]["sha256"],
                          "jsonl_mean_s": round(float(clocks[t]["latency"].mean()), 4),
                          "summary_mean_unrounded_s": round(clocks[t]["summary_mean_unrounded"], 4)}
                      for t in TIERS},
            "methods": latency_block(f"fixed_threshold:{name}", np.arange(n), tier_map, lat, score_map),
        }
        print(f"latency {name}: fixed70 {blocks[name]['methods']['fixed_70']['mean_latency_s']:.3f}s "
              f"p1 {blocks[name]['methods']['p1']['mean_latency_s']:.3f}s "
              f"diff {blocks[name]['methods']['p1']['mean_minus_fixed70_s']:+.4f}", flush=True)
    return blocks


def compose_token_cap_latency(clocks):
    """Attach a800 OCRBench clocks to the published overlapping exact-cost routes."""
    summary = json.loads((ROOT / "eval_results" / "token_cap_ocr" / "summary.json")
                         .read_text(encoding="utf-8"))
    lat = {t: clocks[t]["latency"] for t in TIERS}
    if all(clocks[t]["new_tokens"] is not None for t in TIERS):
        lat["new_tokens"] = {t: clocks[t]["new_tokens"] for t in TIERS}
    folds = []
    for split in summary["splits"]:
        rows = read_routes(ROOT / "eval_results" / "token_cap_ocr" / f"routes_split{split['split_seed']}.jsonl")
        indices = [row["orig_idx"] for row in rows]
        tier_map = {}
        score_map = {}
        for method, stored in split["methods"].items():
            tiers = [row["tier_by_method"][method] for row in rows]
            tier_map[method] = tiers
            got = int(sum(row["correct_by_tier"][tier] for row, tier in zip(rows, tiers)))
            if got != stored["score_correct_out_of_300"]:
                raise ValueError(f"token_cap split {split['split_seed']} {method}: {got} != {stored}")
            score_map[method] = got
        folds.append({
            "split_seed": split["split_seed"],
            "methods": latency_block(
                f"token_cap:split{split['split_seed']}", indices, tier_map, lat, score_map),
        })
        p1 = folds[-1]["methods"]["p1_cap"]
        delta = folds[-1]["methods"]["delta_seed0"]
        print(f"token-cap latency split {split['split_seed']}: "
              f"vz70 {folds[-1]['methods']['fixed_vz70']['mean_latency_s']:.3f}s "
              f"p1 {p1['mean_latency_s']:.3f}s delta0 {delta['mean_latency_s']:.3f}s", flush=True)
    return folds


def mme_image_locked(clocks_mme):
    routes = read_routes(ROOT / "eval_results" / "fixed_threshold" / "routes_mme.jsonl")
    groups = defaultdict(list)
    for row in routes:
        groups[row["question_id"]].append(row)
    if any(len(pairs) != 2 for pairs in groups.values()):
        raise ValueError("MME question_id groups are not all pairs")
    thresholds = json.loads((ROOT / "eval_results" / "fixed_threshold" / "summary.json")
                            .read_text(encoding="utf-8"))["calibration"]["thresholds"]["p1"]
    low, high = thresholds
    indices, per_q, image_tiers = [], [], []
    changed_pairs = 0
    for qid in sorted(groups):
        pair = sorted(groups[qid], key=lambda row: row["idx"])
        score = float(np.mean([row["head_score"] for row in pair]))
        tier = str(assign_tiers([score], low, high)[0])
        own = [row["tier_p1"] for row in pair]
        if len(set(own)) > 1 or own[0] != tier:
            changed_pairs += 1
        for row in pair:
            indices.append(row["idx"])
            per_q.append(row["tier_p1"])
            image_tiers.append(tier)
    n = len(routes)
    lat = {t: clocks_mme[t]["latency"] for t in TIERS}
    order = np.argsort(indices)
    indices = np.asarray(indices)[order]
    per_q = np.asarray(per_q)[order]
    image_tiers = np.asarray(image_tiers)[order]
    if indices.tolist() != list(range(n)):
        raise ValueError("MME image lock did not cover every item once")
    per_score = int(sum(routes[i]["composed_p1"] for i in range(n)))
    image_score = 0
    by_idx = {row["idx"]: row for row in routes}
    for i, tier in enumerate(image_tiers):
        image_score += int(by_idx[i][f"score_{tier}"])
    block = latency_block(
        "mme_image_locked", indices,
        {"p1_per_question": per_q, "p1_image_mean": image_tiers, "fixed_70": np.full(n, "70")},
        lat,
        {"p1_per_question": per_score, "p1_image_mean": image_score,
         "fixed_70": int(sum(by_idx[i]["score_70"] for i in range(n)))},
    )
    # latency_block compares every method with fixed_70. Also compare image lock with per-question.
    a = take(lat, indices, image_tiers)
    b = take(lat, indices, per_q)
    diff, ci = boot_mean_diff(a, b, comparison_seed("local_replay:mme_image_vs_per_question"))
    print(f"MME image lock: per-question {per_score} -> image-mean {image_score} "
          f"over {len(groups)} images, pairs whose assignment changes {changed_pairs}", flush=True)
    return {
        "rule": "one tier per question_id, from the mean of the two P1 logits, "
                "using the published Smart-Val thresholds",
        "thresholds": [low, high],
        "n_images": len(groups),
        "pairs_whose_assignment_changes": changed_pairs,
        "correct_items_per_question": per_score,
        "correct_items_image_mean": image_score,
        "mean_latency_image_minus_per_question_s": round(diff, 4),
        "ci95_mean_diff_s": [round(float(x), 4) for x in ci],
        "methods": block,
    }


def disjoint_folds(cats, n_folds=3, seed=FOLD_SEED):
    groups = defaultdict(list)
    for i, cat in enumerate(cats):
        groups[cat].append(i)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    for cat in sorted(groups):
        perm = rng.permutation(groups[cat])
        for j, idx in enumerate(perm):
            folds[j % n_folds].append(int(idx))
    folds = [sorted(fold) for fold in folds]
    covered = [i for fold in folds for i in fold]
    if sorted(covered) != list(range(len(cats))) or len(covered) != len(cats):
        raise RuntimeError("disjoint folds do not partition the benchmark")
    return folds


def train_fold_delta(X, Y, dev, seed, fold):
    dev = np.asarray(dev)
    rng = np.random.default_rng(1000 + fold)
    perm = rng.permutation(len(dev))
    n_va = max(1, int(round(0.10 * len(dev))))
    va, trn = perm[:n_va], perm[n_va:]
    mu = X[dev[trn]].mean(0, keepdims=True)
    sd = X[dev[trn]].std(0, keepdims=True) + 1e-6
    Yd = Y[dev]
    labels = np.stack([Yd[:, 1] - Yd[:, 0], Yd[:, 2] - Yd[:, 1]], axis=1) + 1
    state, val_loss, epochs = train_delta(
        (X[dev[trn]] - mu) / sd, labels[trn],
        (X[dev[va]] - mu) / sd, labels[va], seed=seed)
    return state, mu, sd, {"val_loss": val_loss, "epochs": epochs, "n_train": int(len(trn)),
                           "n_val": int(n_va)}


def disjoint_exact_cost(corpus, head, clocks):
    cats = corpus["cats"]
    folds = disjoint_folds(cats)
    X, Y, nvis = corpus["X"], corpus["Y"], corpus["nvis"]
    lat = {t: clocks[t]["latency"] for t in TIERS}
    if all(clocks[t]["new_tokens"] is not None for t in TIERS):
        lat["new_tokens"] = {t: clocks[t]["new_tokens"] for t in TIERS}
    results, records = [], []
    for fold, ev in enumerate(folds):
        ev = np.asarray(ev, dtype=np.int64)
        dev = np.asarray([i for i in range(len(cats)) if i not in set(ev.tolist())], dtype=np.int64)
        costs = np.column_stack([retained_per_tier(nvis[ev])[t] for t in TIERS])
        budget = int(costs[:, 1].sum())
        vanilla = int(nvis[ev].sum())
        routes = {"fixed_vz70": np.full(len(ev), 1, dtype=np.uint8)}
        routes["p1_cap"] = solve_exact(
            costs, rule_values(dev_percentile(head[dev], head[ev]), costs), budget)
        routes["nvis_cap"] = solve_exact(
            costs, rule_values(dev_percentile(nvis[dev], nvis[ev]), costs), budget)
        trained = {}
        for seed in DELTA_SEEDS:
            state, mu, sd, info = train_fold_delta(X, Y, dev, seed, fold)
            Xn = (X[ev] - mu) / sd
            values, _, _ = delta_values(predict_delta(state, X.shape[1], Xn))
            routes[f"delta_seed{seed}"] = solve_exact(costs, values, budget)
            trained[str(seed)] = info
            print(f"fold {fold} delta seed {seed}: epochs {info['epochs']} val {info['val_loss']}",
                  flush=True)
        methods = {}
        tier_map = {}
        for name, route in routes.items():
            used = int(costs[np.arange(len(ev)), route].sum())
            if used != budget:
                raise RuntimeError(f"fold {fold} {name} left the exact budget")
            correct = Y[ev, route]
            methods[name] = {
                "score_correct": int(correct.sum()),
                "n_eval": int(len(ev)),
                "accuracy": round(float(correct.mean()), 4),
                "estimated_kept_total": used,
                "estimated_aggregate_retention": round(used / vanilla, 4),
                "tier_counts": {t: int((route == k).sum()) for k, t in enumerate(TIERS)},
            }
            tier_map[name] = [TIERS[int(v)] for v in route]
        ref = Y[ev, routes["fixed_vz70"]]
        for name, route in routes.items():
            if name == "fixed_vz70":
                continue
            diff, ci = boot_binary(
                Y[ev, route].astype(np.int64), ref.astype(np.int64),
                comparison_seed(f"local_replay:disjoint:fold{fold}:{name}:vs_vz70"))
            methods[name]["vs_fixed_vz70"] = {
                "diff": round(float(diff), 3), "ci95": [round(float(v), 3) for v in ci]}
        p1_scores = Y[ev, routes["p1_cap"]]
        for seed in DELTA_SEEDS:
            name = f"delta_seed{seed}"
            diff, ci = boot_binary(
                Y[ev, routes[name]].astype(np.int64), p1_scores.astype(np.int64),
                comparison_seed(f"local_replay:disjoint:fold{fold}:{name}:vs_p1"))
            methods[name]["vs_p1_cap"] = {
                "diff": round(float(diff), 3), "ci95": [round(float(v), 3) for v in ci]}
        latency = latency_block(f"disjoint:fold{fold}", ev, tier_map, lat, None)
        cat_counts = defaultdict(int)
        for i in ev.tolist():
            cat_counts[cats[i]] += 1
        results.append({
            "fold": fold, "n_eval": int(len(ev)), "n_dev": int(len(dev)),
            "category_counts": dict(sorted(cat_counts.items())),
            "estimated_target_kept_total": budget,
            "original_token_sum": vanilla,
            "delta_training": trained,
            "methods": methods,
            "latency": latency,
        })
        line = ", ".join(f"{k} {v['score_correct']}" for k, v in methods.items())
        print(f"disjoint fold {fold} n={len(ev)} budget {budget}: {line}", flush=True)
        for j, i in enumerate(ev.tolist()):
            records.append({
                "fold": fold, "orig_idx": i, "question_type": cats[i],
                "tier_by_method": {k: TIERS[int(v[j])] for k, v in routes.items()},
                "correct_by_tier": {t: int(Y[i, k]) for k, t in enumerate(TIERS)},
            })
    return results, records


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading clocks and saved routes", flush=True)
    saved = compose_saved_routes()
    ocr_clocks = {t: load_clock(BENCHES["ocrbench"]["runs"][t], 1000) for t in TIERS}
    token_cap = compose_token_cap_latency(ocr_clocks)
    mme_clocks = {t: load_clock(BENCHES["mme"]["runs"][t], BENCHES["mme"]["n"]) for t in TIERS}
    image_locked = mme_image_locked(mme_clocks)
    print("loading OCRBench corpus for disjoint folds", flush=True)
    corpus = load_corpus()
    head = head_scores(ROOT / "features" / "ocrbench",
                       torch.load(HEAD, map_location="cpu", weights_only=False))
    if len(head) != 1000:
        raise ValueError("P1 scores are not aligned to 1,000 OCRBench items")
    folds, records = disjoint_exact_cost(corpus, head, ocr_clocks)
    text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
    atomic_write(OUT / "disjoint_routes.jsonl", text)
    summary = {
        "schema_version": 1,
        "protocol": {
            "latency": "per-item latency_s from the a800 tier run selected by the route; "
                       "jsonl values are rounded to 0.01s. Sum is a batch-1 accounting identity, "
                       "not a single process that switched tiers. No router forward, no feature "
                       "extraction, no peak memory. Not the cap_round timing protocol.",
            "latency_interval": "10,000 paired item resamples of the mean per-item difference; "
                                "exploratory and unadjusted",
            "token_cap_latency": "published overlapping OCRBench routes, clocks from a800_vz50/vz70/vanilla",
            "mme_image_lock": "question_id is the image. Both questions receive the tier of the "
                              "mean P1 logit under the published thresholds. Per-question routing "
                              "can assign the two questions different tiers, which one image "
                              "forward cannot implement.",
            "chartqa_image": "chartqa_dev manifest identity_sha is unique per question, and the "
                             "benchmark logs have no image id, so a chart-level split is not identifiable",
            "disjoint": "OCRBench categories are permuted with numpy Generator seed 0 and dealt "
                        "round-robin into 3 folds. Each item is eval in exactly one fold. "
                        "Budget is the estimated retained-token sum of VisionZip-70 on that fold. "
                        "P1 and n_vis use dev midrank percentiles. Delta heads are trained from "
                        "scratch on that fold's dev items, with 10% of dev held for early stopping "
                        "(Generator seed 1000+fold) and model seeds 0, 1, 2. Held-out correctness "
                        "is not an input to routing.",
            "not_done": "no new GPU generation; peak memory of a mixed-tier run is not defined by these logs",
        },
        "fixed_threshold_latency": saved,
        "token_cap_overlapping_latency": token_cap,
        "mme_image_locked": image_locked,
        "ocrbench_disjoint_exact_cost": folds,
    }
    atomic_write(OUT / "summary.json", json_text(summary))
    print(f"wrote {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
