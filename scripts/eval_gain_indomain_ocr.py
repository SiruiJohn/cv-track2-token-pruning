# In-domain OCRBench gain-head replication (CPU only).
# OCRBench v1 is exactly 1,000 items and the benchmark runs already hold
# three-tier outcomes + frozen features for every item, so this round needs
# no new GPU data: it reuses the saved logs with stratified dev/eval splits.
# Per split seed: 700 dev items supervise 3-probability and direct-delta
# heads (3 model seeds each); the 300 held-out items are routed at fixed
# quotas 126/84/90 and compared against the fixed-threshold P1 baseline,
# the cross-benchmark v3 head, threshold rules, exact-count random routing,
# and the same-count oracle. Items may serve as dev in one split and eval in
# another -- each split's evaluation only involves models that never saw its
# eval items.
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_ci import (
    A800, ROOT, atomic_write, binary_scores, boot_binary, check_identity,
    comparison_seed, file_sha256, json_text, load_jsonl, require_coverage,
    verify_total,
)
from compose_eval import HEAD, head_scores
from eval_fixed_threshold import TIERS, compose, exact_count_control, retained_per_tier
from eval_gain_indomain import (
    delta_values, fixed_thresholds, load_feature_matrix, predict_delta,
    train_delta,
)
from train_gain_head import (
    assign_by_probability, margin_diagnostic, predict, train_one,
)

OUT = ROOT / "eval_results" / "gain_indomain_ocr"
N, DEV, EVAL = 1000, 700, 300
QUOTA = {"50": 126, "70": 84, "100": 90}
SPLITS = (0, 1, 2)
SEEDS = (0, 1, 2)
RUNS = {"50": "a800_vz50_ocrbench", "70": "a800_vz70_ocrbench",
        "100": "a800_vanilla_ocrbench"}
FROZEN_XBENCH = {"composed_score": 751.0, "tier_counts": {"50": 420, "70": 280, "100": 300}}
# dev/eval allocation per category (full benchmark category sizes in parens)
ALLOCATION = {
    "Regular Text Recognition": (35, 15), "Irregular Text Recognition": (35, 15),
    "Artistic Text Recognition": (35, 15), "Handwriting Recognition": (35, 15),
    "Digit String Recognition": (35, 15), "Non-Semantic Text Recognition": (35, 15),
    "Scene Text-centric VQA": (140, 60), "Doc-oriented VQA": (140, 60),
    "Key Information Extraction": (140, 60),
    "Handwritten Mathematical Expression Recognition": (70, 30),
}
TRANSITIONS = ((0, 1, "50->70"), (1, 2, "70->100"), (0, 2, "50->100"))


def load_corpus():
    Y, inputs = [], []
    for tier, run in RUNS.items():
        path = A800 / run / "preds.jsonl"
        rows = load_jsonl(path)
        require_coverage(rows, N, path)
        check_identity(load_jsonl(A800 / RUNS["100"] / "preds.jsonl"), rows,
                       [(i, i) for i in range(N)], ("question_type", "dataset", "ground_truth"),
                       run, required=("question_type", "dataset", "ground_truth"))
        scores = binary_scores(rows, "score")
        verify_total(path, "final_score_of_1000", sum(scores.values()), N)
        Y.append([scores[i] for i in range(N)])
        inputs.append({"path": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path)})
    Y = np.stack(Y, axis=1).astype(np.int64)
    X, feat_rows = load_feature_matrix("ocrbench", N)
    meta = load_jsonl(A800 / RUNS["100"] / "preds.jsonl")
    return {"X": X, "Y": Y,
            "nvis": np.array([r["n_vis"] for r in feat_rows], dtype=np.int64),
            "cats": [meta[i]["question_type"] for i in range(N)],
            "inputs": inputs}


def stratified_split(cats, seed):
    groups = defaultdict(list)
    for i, cat in enumerate(cats):
        groups[cat].append(i)
    rng = np.random.default_rng(seed)
    dev, ev = [], []
    for cat, idxs in sorted(groups.items()):
        d_alloc, e_alloc = ALLOCATION[cat]
        assert len(idxs) == d_alloc + e_alloc, (cat, len(idxs))
        perm = rng.permutation(len(idxs))
        dev += [idxs[p] for p in perm[:d_alloc]]
        ev += [idxs[p] for p in perm[d_alloc:]]
    assert len(dev) == DEV and len(ev) == EVAL
    return sorted(dev), sorted(ev)


def cross_benchmark_norm():
    """gain_head OCRBench model pool = ChartQA(2500) + MME(2374), rng 0."""
    X_pool = np.concatenate([load_feature_matrix("chartqa", 2500)[0],
                             load_feature_matrix("mme", 2374)[0]])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X_pool))
    trn = perm[int(0.10 * len(X_pool)):]
    return X_pool[trn].mean(0, keepdims=True), X_pool[trn].std(0, keepdims=True) + 1e-6


def verify_xbench_reuse(mu, sd, Y):
    X_bench, _ = load_feature_matrix("ocrbench", N)
    state = torch.load(OUT.parent / "gain_head" / "ckpt_ocrbench_seed0.pt",
                       map_location="cpu", weights_only=False)
    p = predict(state, X_bench.shape[1], (X_bench - mu) / sd)
    tiers = assign_by_probability(p, FROZEN_XBENCH["tier_counts"])
    composed = compose(tiers, {t: Y[:, k] for k, t in enumerate(TIERS)})
    got = float(composed.sum())
    if got != FROZEN_XBENCH["composed_score"]:
        raise ValueError(f"cross-benchmark reconstruction gave {got}, frozen "
                         f"{FROZEN_XBENCH['composed_score']}")


def run_split(split_seed, corpus, head, thr, xbench_state, mu_xb, sd_xb):
    X, Y, nvis, cats = corpus["X"], corpus["Y"], corpus["nvis"], corpus["cats"]
    dev, ev = stratified_split(cats, split_seed)
    X_dev, Y_dev = X[dev], Y[dev]
    X_ev, Y_ev = X[ev], Y[ev]
    head_ev, nvis_ev = head[ev], nvis[ev]
    rng = np.random.default_rng(1000 + split_seed)
    vperm = rng.permutation(DEV)
    va, trn = vperm[:70], vperm[70:]
    mu = X_dev[trn].mean(0, keepdims=True)
    sd = X_dev[trn].std(0, keepdims=True) + 1e-6

    tier_scores = {t: Y_ev[:, k] for k, t in enumerate(TIERS)}
    retained = retained_per_tier(nvis_ev)
    routes, methods = {}, {}

    def add(name, tiers, meta=None):
        composed = compose(tiers, tier_scores)
        routes[name] = tiers
        entry = {"composed_score": float(composed.sum()),
                 "tier_counts": {t: int((tiers == t).sum()) for t in TIERS},
                 "realized_mean_retained_fraction": round(float(
                     (np.array([retained[str(t)][i] for i, t in enumerate(tiers)]) / nvis_ev).mean()), 4)}
        if meta:
            entry.update(meta)
        methods[name] = (composed, entry)
        return composed

    low_t, high_t = np.quantile(head[dev], [0.42, 0.70], method="linear")
    add("p1_transductive_dev", np.where(head_ev <= low_t, "50", np.where(head_ev >= high_t, "100", "70")),
        {"thresholds_on_dev": [round(float(low_t), 6), round(float(high_t), 6)],
         "note": "quantiles on dev features only; realized counts on eval drift"})
    add("p1_fixed", np.where(head_ev <= thr["p1"][0], "50",
                             np.where(head_ev >= thr["p1"][1], "100", "70")),
        {"thresholds_applied": thr["p1"]})
    add("nvis_fixed", np.where(nvis_ev <= thr["n_vis"][0], "50",
                               np.where(nvis_ev >= thr["n_vis"][1], "100", "70")),
        {"thresholds_applied": thr["n_vis"]})
    xb = predict(xbench_state, X.shape[1], (X_ev - mu_xb) / sd_xb)
    add("xbench_v3_seed0", assign_by_probability(xb, QUOTA),
        {"note": "gain_head ckpt_ocrbench_seed0 (ChartQA+MME supervision)"})
    v3_models, delta_models = {}, {}
    for seed in SEEDS:
        state, val_loss, epochs = train_one((X_dev[trn] - mu) / sd, Y_dev[trn].astype(np.float32),
                                            (X_dev[va] - mu) / sd, Y_dev[va].astype(np.float32),
                                            seed=seed)
        torch.save(state, OUT / f"ckpt_split{split_seed}_v3_seed{seed}.pt")
        p = predict(state, X.shape[1], (X_ev - mu) / sd)
        add(f"indomain_v3_seed{seed}", assign_by_probability(p, QUOTA),
            {"val_loss": val_loss, "epochs": epochs})
        v3_models[seed] = p
        D = np.stack([Y_dev[:, 1] - Y_dev[:, 0], Y_dev[:, 2] - Y_dev[:, 1]], axis=1) + 1
        state, val_loss, epochs = train_delta((X_dev[trn] - mu) / sd, D[trn],
                                              (X_dev[va] - mu) / sd, D[va], seed=seed)
        torch.save(state, OUT / f"ckpt_split{split_seed}_delta_seed{seed}.pt")
        probs = predict_delta(state, X.shape[1], (X_ev - mu) / sd)
        values, _, _ = delta_values(probs)
        add(f"indomain_delta_seed{seed}", assign_by_probability(values, QUOTA),
            {"val_loss": val_loss, "epochs": epochs})
        if seed == 0:
            delta_m1, delta_m2 = delta_values(probs)[1], delta_values(probs)[2]
    add("oracle", assign_by_probability(Y_ev.astype(np.float64), QUOTA),
        {"note": "Hungarian on true outcomes; upper bound"})

    fixed_p1 = methods["p1_fixed"][0]
    control = exact_count_control(routes["p1_fixed"], tier_scores,
                                  comparison_seed(f"gain_indomain_ocr:split{split_seed}"), scale=1.0)
    control_quota = exact_count_control(routes["indomain_v3_seed0"], tier_scores,
                                        comparison_seed(f"gain_indomain_ocr:split{split_seed}:quota"),
                                        scale=1.0)
    p1_td = methods["p1_transductive_dev"][0]
    for name, (composed, entry) in methods.items():
        if name == "p1_fixed":
            continue
        seed = comparison_seed(f"gain_indomain_ocr:split{split_seed}:{name}:vs_p1_fixed")
        diff, ci = boot_binary([float(x) for x in composed], [float(x) for x in fixed_p1],
                               seed, scale=1.0)
        entry["ci_vs_p1_fixed"] = {"diff": round(diff, 2),
                                   "ci95": [round(float(x), 2) for x in ci], "seed": str(seed)}
        seed = comparison_seed(f"gain_indomain_ocr:split{split_seed}:{name}:vs_p1_td_dev")
        diff, ci = boot_binary([float(x) for x in composed], [float(x) for x in p1_td],
                               seed, scale=1.0)
        entry["ci_vs_p1_transductive_dev"] = {"diff": round(diff, 2),
                                              "ci95": [round(float(x), 2) for x in ci],
                                              "seed": str(seed)}

    margin_aucs = {"p1_fixed": margin_diagnostic(lambda label: head_ev, Y_ev)}
    margin_aucs["xbench_v3_seed0"] = margin_diagnostic(
        lambda label: {"50->70": xb[:, 1] - xb[:, 0], "70->100": xb[:, 2] - xb[:, 1],
                       "50->100": xb[:, 2] - xb[:, 0]}[label], Y_ev)
    margin_aucs["indomain_v3_seed0"] = margin_diagnostic(
        lambda label: {"50->70": v3_models[0][:, 1] - v3_models[0][:, 0],
                       "70->100": v3_models[0][:, 2] - v3_models[0][:, 1],
                       "50->100": v3_models[0][:, 2] - v3_models[0][:, 0]}[label], Y_ev)
    margin_aucs["indomain_delta_seed0"] = margin_diagnostic(
        lambda label: {"50->70": delta_m1, "70->100": delta_m2,
                       "50->100": delta_m1 + delta_m2}[label], Y_ev)

    records = []
    for k, i in enumerate(ev):
        record = {"eval_pos": k, "orig_idx": i, "question_type": cats[i],
                  "head_score": round(float(head_ev[k]), 6), "n_vis": int(nvis_ev[k]),
                  "y50": int(Y_ev[k, 0]), "y70": int(Y_ev[k, 1]), "y100": int(Y_ev[k, 2])}
        for name, tiers in routes.items():
            record[f"tier_{name}"] = str(tiers[k])
            record[f"composed_{name}"] = int(methods[name][0][k])
        records.append(record)
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records)
    atomic_write(OUT / f"routes_split{split_seed}.jsonl", text)

    cat_delta = defaultdict(lambda: [0, 0])
    s0 = methods["indomain_v3_seed0"][0]
    for k, i in enumerate(ev):
        cat_delta[cats[i]][0] += int(s0[k])
        cat_delta[cats[i]][1] += int(fixed_p1[k])
    return {
        "split_seed": split_seed, "dev_n": DEV, "eval_n": EVAL,
        "dev_indices_sha": hashlib.sha256(json.dumps(dev).encode()).hexdigest()[:16],
        "eval_indices_sha": hashlib.sha256(json.dumps(ev).encode()).hexdigest()[:16],
        "routes": {"path": f"routes_split{split_seed}.jsonl",
                   "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
        "methods": {name: entry for name, (_, entry) in methods.items()},
        "random_control_exact_counts": control,
        "random_control_quota": control_quota,
        "margin_auc": margin_aucs,
        "category_delta_v3_seed0_vs_p1": {k: {"v3_seed0": a, "p1": b}
                                          for k, (a, b) in sorted(cat_delta.items())},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    ckpt = torch.load(HEAD, map_location="cpu", weights_only=False)
    head = head_scores(ROOT / "features" / "ocrbench", ckpt)
    thr = fixed_thresholds()
    mu_xb, sd_xb = cross_benchmark_norm()
    verify_xbench_reuse(mu_xb, sd_xb, corpus["Y"])
    xbench_state = torch.load(OUT.parent / "gain_head" / "ckpt_ocrbench_seed0.pt",
                              map_location="cpu", weights_only=False)
    splits = [run_split(sp, corpus, head, thr, xbench_state, mu_xb, sd_xb)
              for sp in SPLITS]

    pooled_methods = defaultdict(list)
    for sp in splits:
        for name, entry in sp["methods"].items():
            pooled_methods[name].append(entry["composed_score"])
    pooled = {name: {"scores": v, "mean": round(float(np.mean(v)), 2),
                     "sd_across_splits": round(float(np.std(v)), 2)}
              for name, v in pooled_methods.items()}
    diffs = {name: [sp["methods"][name]["ci_vs_p1_fixed"]["diff"] for sp in splits]
             for name in pooled_methods if name != "p1_fixed"}
    diffs_td = {name: [sp["methods"][name]["ci_vs_p1_transductive_dev"]["diff"] for sp in splits]
                for name in pooled_methods if name not in ("p1_fixed", "p1_transductive_dev")}

    summary = {
        "schema_version": 1,
        "protocol": {
            "question": "does in-domain gain supervision beat the fixed-threshold P1 baseline "
                        "on held-out OCRBench items?",
            "corpus": "OCRBench v1 has exactly 1,000 items, all already measured at three tiers "
                      "by the benchmark runs (vanilla 807 / vz70 709 / vz50 665), so no new GPU "
                      "data is collected; dev/eval are stratified splits of those outcomes",
            "splits": "3 split seeds; per split 700 dev / 300 eval stratified by question_type "
                      "(recognition 35/15, VQA 140/60, HME 70/30); an item may be dev in one "
                      "split and eval in another -- each split's eval is unseen by its models",
            "quota": QUOTA,
            "models": "identical to eval_gain_indomain.py (3-prob v3 and direct-delta, seeds 0/1/2)",
            "headline": "per split, seed 0; pooled mean over splits; all CIs exploratory",
            "xbench_reuse": "ckpt_ocrbench_seed0 with reconstructed ChartQA+MME pool "
                            "normalization, verified by reproducing the frozen 751 route",
            "numpy_version": np.__version__, "torch_version": str(torch.__version__),
        },
        "inputs": corpus["inputs"],
        "pooled": pooled,
        "pooled_diff_vs_p1_fixed": diffs,
        "pooled_diff_vs_p1_transductive_dev": diffs_td,
        "splits": splits,
    }
    atomic_write(OUT / "summary.json", json_text(summary))
    print("== OCRBench in-domain (3 splits x 300 eval items, quota 126/84/90) ==")
    for name, stats in pooled.items():
        print(f"{name:22s} scores={stats['scores']} mean={stats['mean']:.2f}")
    print("diffs vs p1_fixed:", diffs)
    print("saved", OUT / "summary.json")


if __name__ == "__main__":
    main()
