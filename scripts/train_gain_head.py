# Gain-supervised budget head v3 (CPU only).
# Trains a light 3-output head to predict P(correct | tier 50/70/100) from the
# frozen P1 features, supervised ONLY by the other two benchmarks' saved
# per-tier outcomes (no target-benchmark outcomes, features, or quantiles).
# Routes each target benchmark with an exact Hungarian assignment under the
# transductive P1 route's realized tier counts (budget held identical to the
# P1 route), and compares against the P1 route, an exact-count random routing,
# and the same-count oracle assignment on true outcomes.
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))

torch.set_num_threads(1)  # deterministic CPU reductions for byte-reproducible runs

from bootstrap_ci import (
    A800, ROOT, atomic_write, binary_scores, boot_binary, check_identity,
    comparison_seed, file_sha256, json_text, load_jsonl, require_coverage,
    verify_total,
)
from compose_eval import HEAD, head_scores, route_scores
from eval_fixed_threshold import (
    BENCHES, DRAWS, TIERS, compose, exact_count_control, feature_stats,
    mme_straddle, retained_per_tier,
)
from train_budget_head import auc_mw

OUT = ROOT / "eval_results" / "gain_head"
SEEDS = (0, 1, 2)
HEADLINE_SEED = 0
POOLS = {"ocrbench": ("chartqa", "mme"), "chartqa": ("ocrbench", "mme"),
         "mme": ("ocrbench", "chartqa")}
FROZEN_P1 = {"ocrbench": 746.0, "chartqa": 76.96, "mme": 1964.0}
TRANSITIONS = ((0, 1, "50->70"), (1, 2, "70->100"), (0, 2, "50->100"))
VAL_FRACTION = 0.10


def load_features(name, n_expected):
    prefix = ROOT / "features" / name
    blob = torch.load(prefix.with_suffix(".pt"), map_location="cpu", weights_only=False)
    rows = list(load_jsonl(prefix.with_suffix(".jsonl")).values())
    if len(rows) != n_expected or any(row["idx"] != i for i, row in enumerate(rows)):
        raise ValueError(f"features/{name}: rows are not contiguous idx 0..{n_expected - 1}")
    if any(blob[key].shape != (n_expected, 2048) for key in ("v_mean", "q_emb")):
        raise ValueError(f"features/{name}: tensors and metadata have incompatible shapes")
    X = np.stack([
        np.concatenate([
            np.array([r["n_vis"], r["q_len"], r["s_mean"], r["s_max"], r["s_top1"],
                      r["s_top10"], r["conc30"], r["s_std"]], dtype=np.float32),
            blob["v_mean"][i].float().numpy(), blob["q_emb"][i].float().numpy()])
        for i, r in enumerate(rows)])
    return X.astype(np.float32), rows


def load_outcomes(name, cfg):
    paths = {tier: A800 / run / "preds.jsonl" for tier, run in cfg["runs"].items()}
    rows = {tier: load_jsonl(path) for tier, path in paths.items()}
    n = cfg["n"]
    require_coverage(rows["100"], n, paths["100"])
    scores = {}
    for tier in TIERS:
        require_coverage(rows[tier], n, paths[tier])
        check_identity(rows["100"], rows[tier], [(i, i) for i in range(n)],
                       cfg["identity"], cfg["runs"][tier], required=cfg["identity"])
        scores[tier] = np.array([binary_scores(rows[tier], cfg["skey"])[i] for i in range(n)])
        total = float(scores[tier].sum()) * cfg["scale"]
        if cfg["verify"] == "mme_total":
            from bootstrap_ci import mme_pairs
            official = round(sum(round(sum(q.values()) / len(q), 2) for q in
                                 mme_pairs(rows[tier], binary_scores(rows[tier], "score")).values()), 2)
            verify_total(paths[tier], "mme_total", official, n)
        else:
            verify_total(paths[tier], cfg["verify"], total, n)
    Y = np.stack([scores["50"], scores["70"], scores["100"]], axis=1).astype(np.int64)
    rows100 = [rows["100"][i] for i in range(n)]
    return Y, [{"path": p.relative_to(ROOT).as_posix(), "sha256": file_sha256(p)}
               for p in paths.values()], rows100


def make_net(in_dim):
    return torch.nn.Sequential(torch.nn.Linear(in_dim, 256), torch.nn.ReLU(),
                               torch.nn.Dropout(0.3), torch.nn.Linear(256, 3))


def train_one(Xtr, Ytr, Xva, Yva, seed, max_epochs=300, patience=20):
    torch.manual_seed(seed)
    net = make_net(Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xtr_t, Ytr_t = torch.tensor(Xtr), torch.tensor(Ytr, dtype=torch.float32)
    Xva_t, Yva_t = torch.tensor(Xva), torch.tensor(Yva, dtype=torch.float32)
    best_loss, best_state, bad, epochs = float("inf"), None, 0, 0
    for ep in range(max_epochs):
        epochs = ep + 1
        net.train()
        perm = torch.randperm(len(Xtr_t))
        for b in range(0, len(Xtr_t), 64):
            j = perm[b:b + 64]
            opt.zero_grad()
            loss = lossf(net(Xtr_t[j]), Ytr_t[j])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(lossf(net(Xva_t), Yva_t))
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_state, round(best_loss, 6), epochs


def predict(state, in_dim, Xn):
    net = make_net(in_dim)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xn))).numpy()


def assign_by_probability(p, counts):
    slots = np.repeat([0, 1, 2], [counts["50"], counts["70"], counts["100"]])
    if len(slots) != len(p):
        raise ValueError("tier counts do not sum to n")
    _, col = linear_sum_assignment(-p[:, slots].astype(np.float64))
    return np.array(TIERS)[slots[col]]


def margin_diagnostic(score_fn, Y):
    out = {}
    for a, b, label in TRANSITIONS:
        delta = Y[:, b] - Y[:, a]
        pos = (delta > 0).astype(np.float64)
        flip = delta != 0
        entry = {"n_up": int(pos.sum()), "n_down": int((delta < 0).sum())}
        entry["auc_vs_all"] = (round(float(auc_mw(score_fn(label), pos)), 4)
                               if 0 < pos.sum() < len(pos) else None)
        if flip.any() and 0 < pos[flip].sum() < flip.sum():
            entry["auc_among_flips"] = round(float(auc_mw(score_fn(label)[flip], pos[flip])), 4)
        else:
            entry["auc_among_flips"] = None
        out[label] = entry
    return out


def category_delta(meta_rows, composed_a, composed_b, field):
    groups = defaultdict(lambda: [0, 0])
    for i, row in enumerate(meta_rows):
        groups[row[field]][0] += int(composed_a[i])
        groups[row[field]][1] += int(composed_b[i])
    return {k: {"v3_seed0": a, "p1": b} for k, (a, b) in sorted(groups.items())}


def indomain_diagnostic(name, cfg, X, Y, head):
    n = cfg["n"]
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    tr, ev = perm[:800], perm[800:]
    m = len(ev)
    c50, c70 = round(0.42 * m), round(0.28 * m)
    counts = {"50": c50, "70": c70, "100": m - c50 - c70}
    vrng = np.random.default_rng(0)
    vperm = vrng.permutation(len(tr))
    n_va = int(VAL_FRACTION * len(tr))
    va, trn = tr[vperm[:n_va]], tr[vperm[n_va:]]
    mu = X[trn].mean(0, keepdims=True)
    sd = X[trn].std(0, keepdims=True) + 1e-6
    state, val_loss, epochs = train_one((X[trn] - mu) / sd, Y[trn].astype(np.float32),
                                        (X[va] - mu) / sd, Y[va].astype(np.float32), seed=0)
    p = predict(state, X.shape[1], (X[ev] - mu) / sd)
    tiers = assign_by_probability(p, counts)
    tier_scores = {t: Y[ev][:, k] for k, t in enumerate(TIERS)}
    composed = compose(tiers, tier_scores)
    rng = np.random.default_rng(comparison_seed(f"gain_head:{name}:indomain_random"))
    totals = [int(compose(rng.permutation(tiers), tier_scores).sum()) for _ in range(DRAWS)]
    oracle = assign_by_probability(Y[ev].astype(np.float64), counts)
    thr_lo, thr_hi = np.quantile(head, [0.42, 0.70], method="linear")
    p1_tiers = np.where(head[ev] <= thr_lo, "50", np.where(head[ev] >= thr_hi, "100", "70"))
    routes = [{"subset_idx": int(i), "orig_idx": int(ev[k]),
               "head_score": round(float(head[ev[k]]), 6),
               "y50": int(Y[ev[k], 0]), "y70": int(Y[ev[k], 1]), "y100": int(Y[ev[k], 2]),
               "tier_v3_indomain": str(tiers[k]), "tier_oracle": str(oracle[k]),
               "tier_p1_full_thresholds": str(p1_tiers[k])}
              for k, i in enumerate(range(len(ev)))]
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in routes)
    atomic_write(OUT / f"routes_indomain_{name}.jsonl", text)
    torch.save(state, OUT / f"ckpt_{name}_indomain.pt")
    return {
        "split": {"train": int(len(trn)), "val": int(n_va), "eval": int(len(ev)),
                  "counts": counts, "seed": 0},
        "val_loss": val_loss, "epochs": epochs,
        "composed_v3": int(composed.sum()), "composed_random": {"mean": round(float(np.mean(totals)), 2),
                                                                "sd": round(float(np.std(totals)), 2),
                                                                "draws": DRAWS},
        "composed_oracle": int(compose(oracle, tier_scores).sum()),
        "composed_p1_full_thresholds": {"score": int(compose(p1_tiers, tier_scores).sum()),
                                        "tier_counts": {t: int((p1_tiers == t).sum()) for t in TIERS}},
        "routes": {"path": f"routes_indomain_{name}.jsonl",
                   "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
    }


def evaluate(name, cfg, data, ckpt):
    d = data[name]
    n = cfg["n"]
    tier_scores = {t: d["Y"][:, k] for k, t in enumerate(TIERS)}
    tiers_p1, thresholds = route_scores(d["head"], 0.42, 0.70)
    composed_p1 = compose(tiers_p1, tier_scores)
    counts = {t: int((tiers_p1 == t).sum()) for t in TIERS}
    assert round(float(composed_p1.sum()) * cfg["scale"], 2) == FROZEN_P1[name], name

    pool_names = POOLS[name]
    assert name not in pool_names
    X_pool = np.concatenate([data[p]["X"] for p in pool_names])
    Y_pool = np.concatenate([data[p]["Y"] for p in pool_names]).astype(np.float32)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Y_pool))
    n_va = int(VAL_FRACTION * len(Y_pool))
    va, trn = perm[:n_va], perm[n_va:]
    mu = X_pool[trn].mean(0, keepdims=True)
    sd = X_pool[trn].std(0, keepdims=True) + 1e-6

    v3 = {}
    for seed in SEEDS:
        state, val_loss, epochs = train_one((X_pool[trn] - mu) / sd, Y_pool[trn],
                                            (X_pool[va] - mu) / sd, Y_pool[va], seed=seed)
        torch.save(state, OUT / f"ckpt_{name}_seed{seed}.pt")
        p = predict(state, X_pool.shape[1], (d["X"] - mu) / sd)
        tiers = assign_by_probability(p, counts)
        v3[seed] = {"state": state, "p": p, "tiers": tiers,
                    "composed": compose(tiers, tier_scores),
                    "val_loss": val_loss, "epochs": epochs}

    s0 = v3[HEADLINE_SEED]
    control = exact_count_control(s0["tiers"], tier_scores,
                                  comparison_seed(f"gain_head:{name}"), scale=cfg["scale"])
    oracle_tiers = assign_by_probability(d["Y"].astype(np.float64), counts)
    oracle_composed = compose(oracle_tiers, tier_scores)
    assert s0["composed"].sum() <= oracle_composed.sum() and composed_p1.sum() <= oracle_composed.sum()

    retained = retained_per_tier(d["nvis"])
    kept_p1 = np.array([retained[str(t)][i] for i, t in enumerate(tiers_p1)])
    routes = []
    for i in range(n):
        record = {"idx": i, "n_vis": int(d["nvis"][i]),
                  "head_score": round(float(d["head"][i]), 6),
                  "y50": int(d["Y"][i, 0]), "y70": int(d["Y"][i, 1]), "y100": int(d["Y"][i, 2]),
                  "tier_p1": str(tiers_p1[i]), "composed_p1": int(composed_p1[i]),
                  "tier_oracle": str(oracle_tiers[i]), "composed_oracle": int(oracle_composed[i])}
        for seed in SEEDS:
            record[f"tier_v3_seed{seed}"] = str(v3[seed]["tiers"][i])
            record[f"composed_v3_seed{seed}"] = int(v3[seed]["composed"][i])
        for field in cfg["meta"]:
            record[field] = d["rows100"][i][field]
        routes.append(record)
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in routes)
    atomic_write(OUT / f"routes_{name}.jsonl", text)

    p1_margins = margin_diagnostic(lambda label: d["head"], d["Y"])
    p_map = {"50->70": s0["p"][:, 1] - s0["p"][:, 0],
             "70->100": s0["p"][:, 2] - s0["p"][:, 1],
             "50->100": s0["p"][:, 2] - s0["p"][:, 0]}
    v3_margins = margin_diagnostic(lambda label: p_map[label], d["Y"])

    movement = {f"{a}->{b}": int(((tiers_p1 == a) & (s0["tiers"] == b)).sum())
                for a in TIERS for b in TIERS if a != b}
    entry = {
        "n": n, "unit": cfg["unit"], "tier_counts_from_p1_route": counts,
        "inputs": d["inputs"],
        "p1_route": {"thresholds_on_target": [round(t, 6) for t in thresholds],
                     "composed_score": round(float(composed_p1.sum()) * cfg["scale"], 2),
                     "realized_mean_retained_fraction": round(float((kept_p1 / d["nvis"]).mean()), 4)},
        "random_control_exact_counts": control,
        "oracle_same_counts": {"composed_score": round(float(oracle_composed.sum()) * cfg["scale"], 2),
                               "note": "Hungarian assignment on true outcomes under identical tier counts; upper bound, not achievable"},
        "v3": {"pool": list(pool_names), "pool_n": int(len(Y_pool)),
               "train_n": int(len(trn)), "val_n": int(n_va),
               "headline_seed": HEADLINE_SEED,
               "per_seed": {str(seed): {"composed_score": round(float(v3[seed]["composed"].sum()) * cfg["scale"], 2),
                                        "val_loss": v3[seed]["val_loss"], "epochs": v3[seed]["epochs"]}
                            for seed in SEEDS},
               "composed_score": round(float(s0["composed"].sum()) * cfg["scale"], 2),
               "ci_vs_p1_route": None, "margin_auc": v3_margins,
               "tier_probability_calibration": {t: {"mean_predicted": round(float(s0["p"][:, k].mean()), 4),
                                                    "mean_actual": round(float(d["Y"][:, k].mean()), 4)}
                                                for k, t in enumerate(TIERS)},
               "movement_vs_p1": movement},
        "p1_margin_auc": p1_margins,
    }
    diff, ci = boot_binary([float(x) for x in s0["composed"]], [float(x) for x in composed_p1],
                           comparison_seed(f"gain_head:{name}:v3_vs_p1"), scale=cfg["scale"])
    entry["v3"]["ci_vs_p1_route"] = {"diff": round(diff, 2),
                                     "ci95": [round(float(x), 2) for x in ci],
                                     "seed": str(comparison_seed(f"gain_head:{name}:v3_vs_p1"))}
    if name == "mme":
        straddle, total_pairs = mme_straddle({i: r for i, r in enumerate(d["rows100"])}, s0["tiers"])
        entry["v3"]["pairs_straddling_tiers"] = straddle
        entry["v3"]["pairs_total"] = total_pairs
    if name == "ocrbench":
        entry["v3"]["category_delta_vs_p1"] = category_delta(d["rows100"], s0["composed"], composed_p1,
                                                             "question_type")
    if name == "chartqa":
        entry["v3"]["split_delta_vs_p1"] = category_delta(d["rows100"], s0["composed"], composed_p1,
                                                          "split")
    entry["indomain_diagnostic"] = indomain_diagnostic(name, cfg, d["X"], d["Y"], d["head"])
    print(f"== {name} (counts {counts}) ==")
    print(f"  p1={entry['p1_route']['composed_score']:.2f}  oracle={entry['oracle_same_counts']['composed_score']:.2f}  "
          f"random={control['mean']}±{control['sd']}")
    for seed in SEEDS:
        print(f"  v3 seed{seed} composed={entry['v3']['per_seed'][str(seed)]['composed_score']:.2f} "
              f"(val {v3[seed]['val_loss']}, {v3[seed]['epochs']} ep)")
    print(f"  v3 seed0 vs p1 {entry['v3']['ci_vs_p1_route']['diff']:+.2f} "
          f"{entry['v3']['ci_vs_p1_route']['ci95']}")
    print(f"  margin AUC v3 {v3_margins} p1 {p1_margins}")
    return entry


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(HEAD, map_location="cpu", weights_only=False)
    data = {}
    for name, cfg in BENCHES.items():
        X, rows = load_features(name, cfg["n"])
        Y, inputs, rows100 = load_outcomes(name, cfg)
        data[name] = {"X": X, "Y": Y, "rows100": rows100, "inputs": inputs,
                      "nvis": np.array([r["n_vis"] for r in rows], dtype=np.int64),
                      "head": head_scores(ROOT / "features" / name, ckpt)}
    benchmarks = {name: evaluate(name, cfg, data, ckpt) for name, cfg in BENCHES.items()}
    summary = {
        "schema_version": 1,
        "protocol": {
            "objective": "v3 head predicts P(correct | tier 50/70/100) per item from the frozen P1 "
                         "features (8 scalars + 2048-d visual + 2048-d question embeddings); routing "
                         "assigns tiers by exact Hungarian maximization of the sum of predicted "
                         "probabilities under the transductive P1 route's realized tier counts",
            "supervision": "per-tier correctness outcomes (0/1) from the OTHER two benchmarks' saved "
                           "prediction logs only -- no target-benchmark outcomes, features, or "
                           "quantiles enter training or calibration",
            "normalization": "pool-train mean/std (10% of pool held out for early stopping, patience 20)",
            "architecture": "Linear(4104,256) -> ReLU -> Dropout(0.3) -> Linear(256,3), BCEWithLogits over 3 tiers",
            "seeds": list(SEEDS), "headline_seed": HEADLINE_SEED,
            "headline_note": "seed 0 fixed by convention; no seed or epoch selected on target data",
            "budget_control": "tier counts identical to the P1 route on each benchmark, so v3 vs P1 "
                              "is a pure assignment-quality comparison at matched realized budget; "
                              "realized retention follows from the n_vis identity",
            "oracle": "same-count Hungarian assignment on true outcomes; upper bound on any router",
            "random_control": f"{DRAWS} exact-count permutations of the v3 seed-0 route, "
                              "seed = first 8 bytes of SHA-256 of '1234:gain_head:<bench>'",
            "indomain_diagnostic": "800/200 within-benchmark split (seed 0), tier counts set to the "
                                   "0.42/0.28/0.30 design fractions of the eval subset, "
                                   "in-domain normalization; measures learnability without cross-benchmark shift",
            "paired_ci": "10000 paired percentile bootstrap draws on the saved logs; exploratory, "
                         "unadjusted for multiplicity",
            "mme_unit_note": "MME composition reported as correct-item counts; question pairs may "
                             "straddle tiers (counts reported)",
            "determinism": "torch single-thread CPU, fixed seeds; summary byte-reproducible on rerun",
            "numpy_version": np.__version__, "torch_version": str(torch.__version__),
        },
        "benchmarks": benchmarks,
    }
    atomic_write(OUT / "summary.json", json_text(summary))
    print("saved", OUT / "summary.json")


if __name__ == "__main__":
    main()
