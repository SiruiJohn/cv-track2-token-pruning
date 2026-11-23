# P1-b: offline deployment composition. Assign a budget tier per test sample
# via the trained head, then read that sample's score from the ALREADY-RUN
# per-condition jsonls (vanilla=100%, vz70, vz50). Zero extra GPU.
# Controls: fixed tiers (known) + seeded random-tier at identical tier rates.
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from bootstrap_ci import (
    A800, OCR_IDENTITY, ROOT, atomic_write, binary_scores, boot_binary,
    check_identity, comparison_seed, file_sha256, json_text, load_jsonl,
    require_coverage, verify_total,
)

HEAD = ROOT / "models" / "budget_head.pt"
_T70 = os.environ.get("TIER70_RUN")  # P1+P2 combo: set to the learned70 run dir
COMPOSE_OUT = ROOT / "eval_results" / "compose_ocrbench"

BENCH = {
    "ocrbench": dict(base=A800,
                     runs={"100": "a800_vanilla_ocrbench",
                           "70": _T70 or "a800_vz70_ocrbench",
                           "50": "a800_vz50_ocrbench"},
                     skey="score", feat=ROOT / "features" / "ocrbench"),
    "mme": dict(base=A800,
                runs={"100": "a800_mme_vanilla", "70": _T70 or "a800_mme_vz70",
                      "50": "a800_mme_vz50"},
                skey="score", feat=ROOT / "features" / "mme"),
    "chartqa": dict(base=A800,
                    runs={"100": "a800_chartqa_vanilla", "70": _T70 or "a800_chartqa_vz70",
                          "50": "a800_chartqa_vz50"},
                    skey="relaxed_overall", feat=ROOT / "features" / "chartqa"),
}
RET = {"100": 1.0, "70": 0.7, "50": 0.5}


def head_scores(feat_prefix, ckpt):
    blob = torch.load(feat_prefix.with_suffix(".pt"), map_location="cpu", weights_only=False)
    stats = list(load_jsonl(feat_prefix.with_suffix(".jsonl")).values())
    if any(row["idx"] != i for i, row in enumerate(stats)):
        raise ValueError(f"{feat_prefix}: feature metadata is not in tensor row order")
    if any(blob[key].shape != (len(stats), 2048) for key in ("v_mean", "q_emb")):
        raise ValueError(f"{feat_prefix}: feature tensors and metadata have incompatible shapes")
    X = []
    for i, st in enumerate(stats):
        scal = np.array([st["n_vis"], st["q_len"], st["s_mean"], st["s_max"],
                         st["s_top1"], st["s_top10"], st["conc30"], st["s_std"]],
                        dtype=np.float32)
        X.append(np.concatenate([scal, blob["v_mean"][i].float().numpy(),
                                 blob["q_emb"][i].float().numpy()]))
    X = np.stack(X)
    Xt = torch.tensor((X - ckpt["mu"]) / ckpt["sd"])
    net = torch.nn.Sequential(torch.nn.Linear(ckpt["in_dim"], 256),
                              torch.nn.ReLU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(256, 1))
    net.load_state_dict(ckpt["state"]); net.eval()
    with torch.no_grad():
        return net(Xt).squeeze(1).numpy()


def load_scores(bench):
    out = {}
    for tier, run in bench["runs"].items():
        per = {}
        for line in open(os.path.join(bench["base"], run, "preds.jsonl"),
                         encoding="utf-8"):
            r = json.loads(line)
            per[r["idx"]] = r[bench["skey"]]
        out[tier] = per
    return out


def compose(tiers, scores, order):
    return sum(scores[t][i] for i, t in zip(order, tiers))


def route_scores(scores, q50, q100):
    if not np.isfinite(scores).all() or not 0 < q50 < q100 < 1:
        raise ValueError("Routing requires finite scores and 0 < Q50 < Q100 < 1")
    low, high = np.quantile(scores, [q50, q100], method="linear")
    if low >= high:
        raise ValueError("Routing thresholds must be distinct")
    tiers = np.where(scores <= low, "50", np.where(scores >= high, "100", "70"))
    return tiers, (float(low), float(high))


def random_routes(tiers, *, exact_counts, seed, draws):
    rng = np.random.default_rng(seed)
    if exact_counts:
        for _ in range(draws):
            yield rng.permutation(tiers)
    else:
        f50, f70 = (float((tiers == tier).mean()) for tier in ("50", "70"))
        for _ in range(draws):
            u = rng.random(len(tiers))
            yield np.where(u < f50, "50", np.where(u < f50 + f70, "70", "100"))


def freeze_ocrbench():
    """Export the original P1 routes and swap only the 70% tier between variants."""
    variants = {
        "p1_visionzip": "a800_vz70_ocrbench",
        "p1_learned_v2": "a800_learned70v2_ocrbench",
        "p1_learned_historical": "a800_learned70_ocrbench",
    }
    runs = {"50": "a800_vz50_ocrbench", "100": "a800_vanilla_ocrbench", **variants}
    paths = {label: A800 / run / "preds.jsonl" for label, run in runs.items()}
    rows = {label: load_jsonl(path) for label, path in paths.items()}
    n = 1000
    ids = range(n)
    indices = list(zip(ids, ids))
    all_scores, verified = {}, {}
    for label, records in rows.items():
        require_coverage(records, n, paths[label])
        fields = ("question_type",) if label == "p1_learned_historical" else OCR_IDENTITY
        verified[label] = check_identity(rows["100"], records, indices, OCR_IDENTITY,
                                         runs[label], required=fields)
        all_scores[label] = binary_scores(records, "score")
        verify_total(paths[label], "final_score_of_1000", sum(all_scores[label].values()), n)

    feature_prefix = BENCH["ocrbench"]["feat"]
    feature_rows = load_jsonl(feature_prefix.with_suffix(".jsonl"))
    require_coverage(feature_rows, n, feature_prefix)
    ckpt = torch.load(HEAD, map_location="cpu", weights_only=False)
    scores = head_scores(feature_prefix, ckpt)
    quantiles = (0.42, 0.70)
    tiers, thresholds = route_scores(scores, *quantiles)
    counts = {tier: int((tiers == tier).sum()) for tier in RET}
    outcome = {label: {"50": all_scores["50"], "70": all_scores[label], "100": all_scores["100"]}
               for label in variants}
    results = {label: {"score": compose(tiers, tier_scores, ids)}
               for label, tier_scores in outcome.items()}
    records = []
    for i, tier in enumerate(tiers.tolist()):
        records.append({
            "idx": i, "question_type": rows["100"][i]["question_type"],
            "head_score": float(scores[i]), "tier": int(tier),
            "fixed_scores": {"50": all_scores["50"][i], "100": all_scores["100"][i],
                             "70": {label: all_scores[label][i] for label in variants}},
            "composed_scores": {label: tier_scores[tier][i] for label, tier_scores in outcome.items()},
        })
    seed, draws = 1234, 200
    for name, exact in (("historical_iid", False), ("exact_tier_counts", True)):
        random_scores = {label: [] for label in variants}
        for shuffled in random_routes(tiers, exact_counts=exact, seed=seed, draws=draws):
            for label, tier_scores in outcome.items():
                random_scores[label].append(compose(shuffled, tier_scores, ids))
        for label, values in random_scores.items():
            results[label][name] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=0))}

    base = [r["composed_scores"]["p1_visionzip"] for r in records]
    for label in ("p1_learned_v2", "p1_learned_historical"):
        paired_seed = comparison_seed(f"{label}_vs_p1_visionzip")
        alternative = [r["composed_scores"][label] for r in records]
        delta, interval = boot_binary(alternative, base, paired_seed)
        results[label]["vs_p1_visionzip"] = {
            "diff": delta, "ci95": [round(float(x), 2) for x in interval], "seed": str(paired_seed),
        }

    def input_ref(path):
        return {"path": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path)}

    routes_text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records)
    summary = {
        "schema_version": 1, "benchmark": "OCRBench", "n": n,
        "unit": "OCRBench score points (out of 1000)",
        "numpy_version": np.__version__, "torch_version": str(torch.__version__),
        "inputs": {"head": input_ref(HEAD), "features": [input_ref(feature_prefix.with_suffix(ext))
                   for ext in (".jsonl", ".pt")], "predictions": {
                       label: {**input_ref(path), "verified_identity_fields": verified[label],
                               "fixed_score": sum(all_scores[label].values())}
                       for label, path in paths.items()}},
        "routing": {
            "protocol": "target-benchmark score quantiles (transductive offline routing)",
            "feature_alignment": "native dataset order, verified contiguous feature indices and tensor shapes",
            "quantiles": list(quantiles), "quantile_method": "linear", "thresholds": list(thresholds),
            "tier_rule": "50 at score <= low, 100 at score >= high, 70 otherwise",
            "tier_counts": counts, "nominal_mean_retention": round(sum(counts[t] * RET[t] for t in RET) / n, 6),
            "retained_token_counts": "unavailable in evaluated prediction logs",
        },
        "random_controls": {
            "seed": seed, "draws": draws, "rng": "NumPy PCG64", "sd_ddof": 0,
            "historical_iid": "independent item routes, tier counts matched in expectation",
            "exact_tier_counts": "permutations of the realized routes, matching tier counts and nominal mean retention",
        },
        "paired_ci": "10000 paired percentile bootstrap draws on fixed routes; exploratory",
        "routes": {"path": "routes.jsonl", "sha256": hashlib.sha256(routes_text.encode("utf-8")).hexdigest()},
        "results": results,
    }
    summary_text = json_text(summary)
    atomic_write(COMPOSE_OUT / "routes.jsonl", routes_text)
    atomic_write(COMPOSE_OUT / "summary.json", summary_text)
    print("frozen OCRBench composition:", {label: r["score"] for label, r in results.items()})
    print("saved", COMPOSE_OUT)


def main():
    if sys.argv[1:] == ["--freeze-ocrbench"]:
        freeze_ocrbench()
        return
    ckpt = torch.load(HEAD, map_location="cpu", weights_only=False)
    bench_name = sys.argv[1] if len(sys.argv) > 1 else "ocrbench"
    b = BENCH[bench_name]

    sc = head_scores(b["feat"], ckpt)
    scores = load_scores(b)
    n = len(scores["100"])

    # The historical offline protocol computes head-score quantiles on this benchmark.
    q50 = float(os.environ.get("Q50", "0.42"))
    q100 = float(os.environ.get("Q100", "0.70"))
    tiers, _ = route_scores(sc, q50, q100)
    order = list(range(n))
    composed = compose(tiers, scores, order)
    rates = {t: float((tiers == t).mean()) for t in ("50", "70", "100")}
    avg_ret = sum(RET[t] * r for t, r in rates.items())

    rng = np.random.default_rng(1234)
    rand_sc = []
    for _ in range(200):
        u = rng.random(n)
        rt = np.where(u < rates["50"], "50", np.where(u < rates["50"] + rates["70"], "70", "100"))
        rand_sc.append(compose(rt, scores, order))
    fixed = {t: sum(scores[t].values()) for t in ("50", "70", "100")}

    total = {t: len(scores[t]) for t in ("100",)}
    print(f"== {bench_name} (n={n}) ==")
    print(f"tier rates: {rates}  avg retention = {avg_ret:.3f}")
    print(f"fixed  50%={fixed['50']}  70%={fixed['70']}  100%={fixed['100']}")
    print(f"HEAD-composed = {composed}   random-tier control = "
          f"{np.mean(rand_sc):.1f} ± {np.std(rand_sc):.1f}")


if __name__ == "__main__":
    main()
