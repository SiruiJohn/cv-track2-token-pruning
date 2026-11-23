# Fixed-threshold P1 validation (CPU only).
# Calibrates two numeric routing thresholds per rule on the Smart-Val holdout
# partition -- no target-benchmark scores are touched -- then applies them
# unchanged to the saved OCRBench/ChartQA/MME prediction logs. Compares each
# rule against the transductive (per-target quantile) route and an exact-count
# random routing matched to the realized tier counts.
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_ci import (
    A800, OCR_IDENTITY, ROOT, atomic_write, binary_scores, boot_binary,
    check_identity, comparison_seed, file_sha256, json_text, load_jsonl,
    mme_pairs, require_coverage, verify_total,
)
from compose_eval import HEAD, RET, head_scores
from train_budget_head import LABELS, auc_mw, build_xy

OUT = ROOT / "eval_results" / "fixed_threshold"
NOM_Q50, NOM_Q100 = 0.42, 0.70
NOMINAL = {"50": NOM_Q50, "70": NOM_Q100 - NOM_Q50, "100": 1 - NOM_Q100}
DRAWS = 200
TIERS = ("50", "70", "100")
RULES = ("p1", "s_mean", "n_vis")
RULE_NOTE = "higher rule score -> higher budget tier; thresholds are rule-score quantiles on the calibration partition"

BENCHES = {
    "ocrbench": dict(
        n=1000, skey="score", identity=OCR_IDENTITY, scale=1.0,
        unit="OCRBench score points (out of 1000)",
        runs={"50": "a800_vz50_ocrbench", "70": "a800_vz70_ocrbench",
              "100": "a800_vanilla_ocrbench"},
        meta=("question_type",), verify="final_score_of_1000"),
    "chartqa": dict(
        n=2500, skey="relaxed_overall", identity=("split",), scale=100.0 / 2500,
        unit="ChartQA percentage points",
        runs={"50": "a800_chartqa_vz50", "70": "a800_chartqa_vz70",
              "100": "a800_chartqa_vanilla"},
        meta=("split",), verify="relaxed_overall_pct"),
    "mme": dict(
        n=2374, skey="score", identity=("category", "question_id", "key"), scale=1.0,
        unit="MME correct items (out of 2374)",
        runs={"50": "a800_mme_vz50", "70": "a800_mme_vz70", "100": "a800_mme_vanilla"},
        meta=("category", "question_id"), verify="mme_total"),
}


def feature_stats(name, n_expected):
    prefix = ROOT / "features" / name
    blob = torch.load(prefix.with_suffix(".pt"), map_location="cpu", weights_only=False)
    rows = list(load_jsonl(prefix.with_suffix(".jsonl")).values())
    if len(rows) != n_expected or any(row["idx"] != i for i, row in enumerate(rows)):
        raise ValueError(f"features/{name}: rows are not contiguous idx 0..{n_expected - 1}")
    if any(blob[key].shape != (n_expected, 2048) for key in ("v_mean", "q_emb")):
        raise ValueError(f"features/{name}: tensors and metadata have incompatible shapes")
    return rows


def assign_tiers(values, low, high):
    v = np.asarray(values, dtype=np.float64)
    if low >= high:
        raise ValueError("thresholds must be distinct")
    return np.where(v <= low, "50", np.where(v >= high, "100", "70"))


def compose(tiers, tier_scores):
    t = np.asarray(tiers)
    return np.where(t == "50", tier_scores["50"],
                    np.where(t == "70", tier_scores["70"], tier_scores["100"]))


def retained_per_tier(n_vis):
    # int(ratio * N) + max(int(0.05 * N), 1), matching the fork's selection math.
    ctx = np.maximum((0.05 * n_vis).astype(np.int64), 1)
    return {"50": (0.45 * n_vis).astype(np.int64) + ctx,
            "70": (0.65 * n_vis).astype(np.int64) + ctx,
            "100": n_vis.astype(np.int64).copy()}


def exact_count_control(tiers, tier_scores, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    totals = [int(compose(rng.permutation(tiers), tier_scores).sum()) for _ in range(DRAWS)]
    return {"mean": round(float(np.mean(totals)) * scale, 2),
            "sd": round(float(np.std(totals)) * scale, 2),
            "draws": DRAWS, "seed": str(seed)}


def paired_ci(per_item_a, per_item_b, seed, scale):
    diff, ci = boot_binary([float(x) for x in per_item_a], [float(x) for x in per_item_b],
                           seed, scale=scale)
    return {"diff": round(diff, 2), "ci95": [round(float(x), 2) for x in ci], "seed": str(seed)}


def calibration_context():
    labels = {}
    with Path(LABELS).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            labels[row["idx"]] = float(row["use_tool"])
    stats = feature_stats("smartval", 1036)
    X, y = build_xy(str(ROOT / "features" / "smartval"), labels)  # original training code path
    if len(y) != len(stats) or len(labels) != len(stats):
        raise ValueError("smartval: unlabeled feature rows would shift the original split")
    kept = [i for i, row in enumerate(stats) if row["idx"] in labels]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    n_tr = int(0.8 * len(y))
    tr, calib = perm[:n_tr], perm[n_tr:]
    calib_rows = [kept[p] for p in calib]

    ckpt = torch.load(HEAD, map_location="cpu", weights_only=False)
    mu = X[tr].mean(0, keepdims=True)
    sd = X[tr].std(0, keepdims=True) + 1e-6
    if not (np.allclose(mu, ckpt["mu"], rtol=1e-5, atol=1e-6)
            and np.allclose(sd, ckpt["sd"], rtol=1e-5, atol=1e-6)):
        raise ValueError("reconstructed seed-0 split does not match the checkpoint normalization")
    scores = head_scores(ROOT / "features" / "smartval", ckpt)
    calib_auc = auc_mw(scores[calib_rows], y[calib])
    if abs(calib_auc - ckpt["test_auc"]) > 1e-3:
        raise ValueError(f"recomputed calibration AUC {calib_auc:.4f} disagrees with stored "
                         f"{ckpt['test_auc']:.4f}")

    rule_values = {"p1": scores,
                   "s_mean": np.array([r["s_mean"] for r in stats], dtype=np.float64),
                   "n_vis": np.array([r["n_vis"] for r in stats], dtype=np.float64)}
    thresholds = {rule: [round(float(v), 6) for v in
                         np.quantile(values[calib_rows], [NOM_Q50, NOM_Q100], method="linear")]
                  for rule, values in rule_values.items()}
    return {
        "ckpt": ckpt, "labels_n": len(labels), "n": len(y),
        "train_n": int(n_tr), "calib_n": len(calib),
        "calib_positives": int(y[calib].sum()),
        "calib_auc": round(float(calib_auc), 4), "stored_test_auc": round(float(ckpt["test_auc"]), 4),
        "thresholds": thresholds,
        "source_paths": {"labels": Path(LABELS).relative_to(ROOT).as_posix(),
                         "features": "features/smartval.{jsonl,pt}",
                         "checkpoint": HEAD.relative_to(ROOT).as_posix()},
    }


def mme_straddle(rows, tiers):
    groups = defaultdict(list)
    for pos, row in rows.items():
        groups[(row["category"], row["question_id"])].append(pos)
    if any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("mme: expected exactly two answers per question_id")
    return sum(len({str(tiers[p]) for p in pair}) > 1 for pair in groups.values()), len(groups)


def evaluate_benchmark(name, cfg, calib):
    paths = {tier: A800 / run / "preds.jsonl" for tier, run in cfg["runs"].items()}
    rows = {tier: load_jsonl(path) for tier, path in paths.items()}
    n = cfg["n"]
    require_coverage(rows["100"], n, paths["100"])
    fixed_totals, scores = {}, {}
    for tier in TIERS:
        require_coverage(rows[tier], n, paths[tier])
        check_identity(rows["100"], rows[tier], [(i, i) for i in range(n)],
                       cfg["identity"], cfg["runs"][tier], required=cfg["identity"])
        scores[tier] = np.array([binary_scores(rows[tier], cfg["skey"])[i] for i in range(n)])
        total = float(scores[tier].sum()) * cfg["scale"]
        if cfg["verify"] == "mme_total":
            official = round(sum(round(sum(q.values()) / len(q), 2) for q in
                                 mme_pairs(rows[tier], binary_scores(rows[tier], "score")).values()), 2)
            verify_total(paths[tier], "mme_total", official, n)
            fixed_totals[tier] = {"correct_items": int(scores[tier].sum()), "mme_total": official}
        else:
            verify_total(paths[tier], cfg["verify"], total, n)
            fixed_totals[tier] = int(scores[tier].sum())

    stats = feature_stats(name, n)
    rule_values = {"p1": head_scores(ROOT / "features" / name, calib["ckpt"]),
                   "s_mean": np.array([r["s_mean"] for r in stats], dtype=np.float64),
                   "n_vis": np.array([r["n_vis"] for r in stats], dtype=np.float64)}
    retained = retained_per_tier(np.array([r["n_vis"] for r in stats], dtype=np.int64))
    tier_scores = {t: scores[t] for t in TIERS}

    results, tier_arrays, composed_arrays = {}, {}, {}
    for rule in RULES:
        low, high = calib["thresholds"][rule]
        tiers = assign_tiers(rule_values[rule], low, high)
        composed = compose(tiers, tier_scores)
        tier_arrays[rule], composed_arrays[rule] = tiers, composed
        counts = {t: int((tiers == t).sum()) for t in TIERS}
        kept = np.array([retained[t][i] for i, t in enumerate(tiers)])
        entry = {
            "thresholds_applied": [low, high], "tier_counts": counts,
            "tier_fractions": {t: round(counts[t] / n, 4) for t in TIERS},
            "realized_mean_retained_fraction": round(float((kept / retained["100"]).mean()), 4),
            "realized_mean_retained_tokens": round(float(kept.mean()), 1),
            "composed_score": round(float(composed.sum()) * cfg["scale"], 2),
            "random_control_exact_counts": exact_count_control(
                tiers, tier_scores, comparison_seed(f"fixed_threshold:{name}:{rule}"),
                scale=cfg["scale"]),
            "ci_vs_fixed70": paired_ci(composed, scores["70"],
                                       comparison_seed(f"fixed_threshold:{name}:{rule}:vs_fixed70"),
                                       cfg["scale"]),
        }
        if name == "mme":
            straddle, total_pairs = mme_straddle(rows["100"], tiers)
            entry["pairs_straddling_tiers"] = straddle
            entry["pairs_total"] = total_pairs
        results[rule] = entry
        if rule == "p1":
            # transductive reference: thresholds from this benchmark's own scores
            t_low, t_high = np.quantile(rule_values["p1"], [NOM_Q50, NOM_Q100], method="linear")
            t_tiers = assign_tiers(rule_values["p1"], t_low, t_high)
            t_composed = compose(t_tiers, tier_scores)
            tier_arrays["p1_transductive"], composed_arrays["p1_transductive"] = t_tiers, t_composed
            t_counts = {t: int((t_tiers == t).sum()) for t in TIERS}
            t_kept = np.array([retained[t][i] for i, t in enumerate(t_tiers)])
            trans = {
                "thresholds_on_target": [round(float(t_low), 6), round(float(t_high), 6)],
                "tier_counts": t_counts,
                "realized_mean_retained_fraction": round(float((t_kept / retained["100"]).mean()), 4),
                "composed_score": round(float(t_composed.sum()) * cfg["scale"], 2),
                "random_control_exact_counts": exact_count_control(
                    t_tiers, tier_scores, comparison_seed(f"fixed_threshold:{name}:p1_transductive"),
                    scale=cfg["scale"]),
            }
            if name == "mme":
                straddle, total_pairs = mme_straddle(rows["100"], t_tiers)
                trans["pairs_straddling_tiers"] = straddle
                trans["pairs_total"] = total_pairs
            results["transductive_p1"] = trans
            entry["ci_vs_transductive"] = paired_ci(
                composed, t_composed, comparison_seed(f"fixed_threshold:{name}:p1_vs_transductive"),
                cfg["scale"])

    routes = []
    for i in range(n):
        record = {"idx": i, "n_vis": int(retained["100"][i]),
                  "head_score": round(float(rule_values["p1"][i]), 6),
                  "s_mean": round(float(rule_values["s_mean"][i]), 6),
                  "score_50": int(scores["50"][i]), "score_70": int(scores["70"][i]),
                  "score_100": int(scores["100"][i])}
        for field in cfg["meta"]:
            record[field] = rows["100"][i][field]
        for key, tiers in tier_arrays.items():
            record[f"tier_{key}"] = str(tiers[i])
        for key, composed in composed_arrays.items():
            record[f"composed_{key}"] = int(composed[i])
        routes.append(record)
    return {"n": n, "unit": cfg["unit"], "inputs": [
                {"path": p.relative_to(ROOT).as_posix(), "sha256": file_sha256(p)}
                for p in paths.values()],
            "fixed_totals": fixed_totals, "rules": results}, routes


def main():
    calib = calibration_context()
    benchmarks = {}
    for name, cfg in BENCHES.items():
        block, routes = evaluate_benchmark(name, cfg, calib)
        text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in routes)
        atomic_write(OUT / f"routes_{name}.jsonl", text)
        block["routes"] = {"path": f"routes_{name}.jsonl",
                           "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        benchmarks[name] = block
        print(f"== {name} (n={block['n']}) fixed={block['fixed_totals']} ==")
        for rule, entry in block["rules"].items():
            if rule == "transductive_p1":
                print(f"transductive_p1 tiers={entry['tier_counts']} "
                      f"composed={entry['composed_score']:.2f} "
                      f"random={entry['random_control_exact_counts']['mean']}"
                      f"±{entry['random_control_exact_counts']['sd']}")
                continue
            extra = ""
            if "ci_vs_transductive" in entry:
                extra = (f"  vs transductive {entry['ci_vs_transductive']['diff']:+.2f} "
                         f"{entry['ci_vs_transductive']['ci95']}")
            print(f"{rule:7s} tiers={entry['tier_counts']} composed={entry['composed_score']:.2f} "
                  f"retention={entry['realized_mean_retained_fraction']:.3f} "
                  f"random={entry['random_control_exact_counts']['mean']}"
                  f"±{entry['random_control_exact_counts']['sd']} "
                  f"vs fixed70 {entry['ci_vs_fixed70']['diff']:+.2f} "
                  f"{entry['ci_vs_fixed70']['ci95']}{extra}")
    summary = {
        "schema_version": 1,
        "protocol": {
            "question": "does the P1 routing benefit persist when thresholds are fixed numbers "
                        "calibrated on Smart-Val instead of per-target score quantiles?",
            "calibration_rule": f"thresholds = {NOM_Q50:.2f}/{NOM_Q100:.2f} quantiles (linear) of the "
                                "rule's scores on the Smart-Val holdout partition; applied unchanged "
                                "to every target benchmark",
            "nominal_tier_fractions_on_calibration": NOMINAL,
            "nominal_design_retention": round(sum(RET[t] * NOMINAL[t] for t in TIERS), 4),
            "rule_direction": RULE_NOTE,
            "disclosure": "the calibration partition is the original seed-0 208-item holdout; the "
                          "same partition selected the training epoch (stored test_auc), so it is "
                          "not fully independent of the checkpoint. No target-benchmark scores were "
                          "used for calibration.",
            "random_control": "exact-count permutations of each realized tier assignment, "
                              f"{DRAWS} draws, seed = first 8 bytes of SHA-256 of "
                              "'1234:fixed_threshold:<bench>:<rule>'",
            "paired_ci": "10000 paired percentile bootstrap draws on the saved logs; exploratory, "
                         "unadjusted for multiplicity",
            "mme_unit_note": "MME composition is reported as correct-item counts; question pairs "
                             "may straddle tiers, so the official pair-based total is not defined "
                             "for a composed route (straddle counts reported)",
            "retention_identity": "retained = int(dominant_ratio * n_vis) + max(int(0.05 * n_vis), 1) "
                                  "per tier; vanilla = n_vis",
            "numpy_version": np.__version__, "torch_version": str(torch.__version__),
        },
        "calibration": {k: v for k, v in calib.items() if k != "ckpt"},
        "benchmarks": benchmarks,
    }
    atomic_write(OUT / "summary.json", json_text(summary))
    print("saved", OUT / "summary.json")


if __name__ == "__main__":
    main()
