# In-domain gain-head training + held-out evaluation on ChartQA-train data.
# Run AFTER pulling the remote artifacts:
#   eval_results/chartqa_dev/{vanilla,vz70,vz50}/preds*.jsonl
#   features/chartqa_dev.{pt,jsonl}   eval_results/chartqa_dev_manifest.json
# Supervision = 1,000 ChartQA-train dev items with per-tier outcomes; the
# held-out 800 items are never used for training, early stopping, or model
# selection. Routes the held-out items at fixed quotas 336/224/240 and
# compares in-domain 3-probability and direct-delta heads against the
# fixed-threshold P1 baseline, the cross-benchmark v3 head, the n_vis rule,
# exact-count random routing, and the same-count oracle.
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

torch.set_num_threads(1)

from bootstrap_ci import (
    ROOT, atomic_write, binary_scores, boot_binary, comparison_seed,
    file_sha256, json_text, load_jsonl, require_coverage, verify_total,
)
from compose_eval import HEAD, head_scores
from eval_fixed_threshold import TIERS, compose, exact_count_control, retained_per_tier
from train_gain_head import (
    assign_by_probability, margin_diagnostic, make_net, predict, train_one,
)

OUT = ROOT / "eval_results" / "gain_indomain_chartqa"
BASE = ROOT / "eval_results" / "chartqa_dev"
N_DEV, N_EVAL = 1000, 800
QUOTA = {"50": 336, "70": 224, "100": 240}
SEEDS = (0, 1, 2)
RUNS = {"50": "vz50", "70": "vz70", "100": "vanilla"}
SCALE = 100.0 / N_EVAL
TRANSITIONS = ((0, 1, "50->70"), (1, 2, "70->100"), (0, 2, "50->100"))


def load_feature_matrix(name, n_expected):
    prefix = ROOT / "features" / name
    blob = torch.load(prefix.with_suffix(".pt"), map_location="cpu", weights_only=False)
    rows = list(load_jsonl(prefix.with_suffix(".jsonl")).values())
    if len(rows) != n_expected or any(row["idx"] != i for i, row in enumerate(rows)):
        raise ValueError(f"features/{name}: rows are not contiguous idx 0..{n_expected - 1}")
    X = np.stack([
        np.concatenate([
            np.array([r["n_vis"], r["q_len"], r["s_mean"], r["s_max"], r["s_top1"],
                      r["s_top10"], r["conc30"], r["s_std"]], dtype=np.float32),
            blob["v_mean"][i].float().numpy(), blob["q_emb"][i].float().numpy()])
        for i, r in enumerate(rows)])
    return X.astype(np.float32), rows


def load_corpus():
    Y, inputs = [], []
    n_all = N_DEV + N_EVAL
    for tier, run in RUNS.items():
        path = BASE / run / "preds.jsonl"
        rows = load_jsonl(path)
        require_coverage(rows, n_all, path)
        scores = binary_scores(rows, "relaxed_overall")
        verify_total(path, "relaxed_overall_pct",
                     round(sum(scores.values()) * 100.0 / n_all, 2), n_all)
        Y.append([scores[i] for i in range(n_all)])
        inputs.append({"path": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path)})
    Y = np.stack(Y, axis=1).astype(np.int64)

    manifest_path = BASE / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["n_dev"] != N_DEV or manifest["n_eval"] != N_EVAL:
        raise ValueError("manifest dev/eval sizes do not match the protocol")
    roles = [row["role"] for row in manifest["rows"]]
    if roles[:N_DEV] != ["dev"] * N_DEV or roles[N_DEV:] != ["eval"] * N_EVAL:
        raise ValueError("manifest role blocks are not contiguous dev|eval")

    X, feat_rows = load_feature_matrix("chartqa_dev", n_all)
    if len(feat_rows) != n_all:
        raise ValueError("features and predictions have different lengths")
    return {"X": X, "Y": Y, "nvis": np.array([r["n_vis"] for r in feat_rows], dtype=np.int64),
            "inputs": inputs, "manifest_path": manifest_path}


def fixed_thresholds():
    s = json.loads((ROOT / "eval_results" / "fixed_threshold" / "summary.json")
                   .read_text(encoding="utf-8"))
    return s["calibration"]["thresholds"]


def cross_benchmark_norm():
    """Reconstruct the gain_head chartqa pool normalization (OCR+MME, rng 0)."""
    X_pool = np.concatenate([load_feature_matrix("ocrbench", 1000)[0],
                             load_feature_matrix("mme", 2374)[0]])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X_pool))
    trn = perm[int(0.10 * len(X_pool)):]
    return X_pool[trn].mean(0, keepdims=True), X_pool[trn].std(0, keepdims=True) + 1e-6


def benchmark_chartqa_outcomes():
    """Relaxed_overall per tier for the 2,500 benchmark test rows."""
    Y = []
    for run in ("a800_chartqa_vz50", "a800_chartqa_vz70", "a800_chartqa_vanilla"):
        path = ROOT / "eval_results" / "a800" / run / "preds.jsonl"
        rows = load_jsonl(path)
        require_coverage(rows, 2500, path)
        scores = binary_scores(rows, "relaxed_overall")
        verify_total(path, "relaxed_overall_pct", sum(scores.values()) * 100.0 / 2500, 2500)
        Y.append([scores[i] for i in range(2500)])
    return np.stack(Y, axis=1).astype(np.int64)


def verify_cross_benchmark_reuse(mu, sd, Y_bench):
    """Predict on the old benchmark features; the transductive route must
    reproduce the frozen gain_head chartqa seed-0 result (77.04 @ 1050/700/750)."""
    X_bench, _ = load_feature_matrix("chartqa", 2500)
    state = torch.load(OUT.parent / "gain_head" / "ckpt_chartqa_seed0.pt",
                       map_location="cpu", weights_only=False)
    p = predict(state, X_bench.shape[1], (X_bench - mu) / sd)
    frozen = json.loads((ROOT / "eval_results" / "gain_head" / "summary.json")
                        .read_text(encoding="utf-8"))["benchmarks"]["chartqa"]
    counts = frozen["tier_counts_from_p1_route"]
    tiers = assign_by_probability(p, counts)
    composed = np.where(tiers == "50", Y_bench[:, 0],
                        np.where(tiers == "70", Y_bench[:, 1], Y_bench[:, 2]))
    got = round(float(composed.sum()) * 100.0 / 2500, 2)
    if got != frozen["v3"]["per_seed"]["0"]["composed_score"]:
        raise ValueError(f"cross-benchmark reconstruction gave {got}, frozen "
                         f"{frozen['v3']['per_seed']['0']['composed_score']}")


def train_delta(Xtr, Dtr, Xva, Dva, seed, max_epochs=300, patience=20):
    """Direct-delta head: two 3-way softmaxes over (down, stay, up)."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 256), torch.nn.ReLU(),
                              torch.nn.Dropout(0.3), torch.nn.Linear(256, 6))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = torch.nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(Xtr)
    Dtr_t = torch.tensor(Dtr, dtype=torch.long)
    Xva_t, Dva_t = torch.tensor(Xva), torch.tensor(Dva, dtype=torch.long)
    best_loss, best_state, bad, epochs = float("inf"), None, 0, 0
    for ep in range(max_epochs):
        epochs = ep + 1
        net.train()
        perm = torch.randperm(len(Xtr_t))
        for b in range(0, len(Xtr_t), 64):
            j = perm[b:b + 64]
            opt.zero_grad()
            logits = net(Xtr_t[j])
            loss = lossf(logits[:, :3], Dtr_t[j, 0]) + lossf(logits[:, 3:], Dtr_t[j, 1])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            logits = net(Xva_t)
            val_loss = float(lossf(logits[:, :3], Dva_t[:, 0])
                             + lossf(logits[:, 3:], Dva_t[:, 1]))
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_state, round(best_loss, 6), epochs


def predict_delta(state, in_dim, Xn):
    net = torch.nn.Sequential(torch.nn.Linear(in_dim, 256), torch.nn.ReLU(),
                              torch.nn.Dropout(0.3), torch.nn.Linear(256, 6))
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(Xn)).numpy()
    shape = (logits.shape[0], 2, 3)
    probs = np.zeros(shape)
    for t in (0, 1):
        e = np.exp(logits[:, 3 * t:3 * t + 3] - logits[:, 3 * t:3 * t + 3].max(axis=1, keepdims=True))
        probs[:, t] = e / e.sum(axis=1, keepdims=True)
    return probs


def delta_values(probs):
    m1 = probs[:, 0, 2] - probs[:, 0, 0]
    m2 = probs[:, 1, 2] - probs[:, 1, 0]
    return np.stack([np.zeros_like(m1), m1, m1 + m2], axis=1), m1, m2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    X, Y, nvis = corpus["X"], corpus["Y"], corpus["nvis"]
    Y_dev, Y_ev = Y[:N_DEV], Y[N_DEV:]
    X_dev, X_ev = X[:N_DEV], X[N_DEV:]
    nvis_ev = nvis[N_DEV:]

    # dev split for early stopping (no eval rows involved)
    rng = np.random.default_rng(0)
    perm = rng.permutation(N_DEV)
    va, trn = perm[:100], perm[100:]
    mu = X_dev[trn].mean(0, keepdims=True)
    sd = X_dev[trn].std(0, keepdims=True) + 1e-6

    v3_models, delta_models = {}, {}
    for seed in SEEDS:
        state, val_loss, epochs = train_one((X_dev[trn] - mu) / sd, Y_dev[trn].astype(np.float32),
                                            (X_dev[va] - mu) / sd, Y_dev[va].astype(np.float32), seed=seed)
        torch.save(state, OUT / f"ckpt_v3_seed{seed}.pt")
        v3_models[seed] = {"state": state, "val_loss": val_loss, "epochs": epochs}
        D = np.stack([Y_dev[:, 1] - Y_dev[:, 0], Y_dev[:, 2] - Y_dev[:, 1]], axis=1) + 1
        state, val_loss, epochs = train_delta((X_dev[trn] - mu) / sd, D[trn],
                                              (X_dev[va] - mu) / sd, D[va], seed=seed)
        torch.save(state, OUT / f"ckpt_delta_seed{seed}.pt")
        delta_models[seed] = {"state": state, "val_loss": val_loss, "epochs": epochs}

    mu_x, sd_x = cross_benchmark_norm()
    ckpt_dir = OUT.parent / "gain_head"
    xbench_state = torch.load(ckpt_dir / "ckpt_chartqa_seed0.pt", map_location="cpu",
                              weights_only=False)
    verify_cross_benchmark_reuse(mu_x, sd_x, benchmark_chartqa_outcomes())

    ckpt = torch.load(HEAD, map_location="cpu", weights_only=False)
    head_all = head_scores(ROOT / "features" / "chartqa_dev", ckpt)
    thr = fixed_thresholds()
    retained = retained_per_tier(nvis_ev)
    Y_ev = Y_ev  # [800, 3]
    tier_scores = {t: Y_ev[:, k] for k, t in enumerate(TIERS)}

    routes_tiers = {}
    methods = {}

    def add(name, tiers, meta=None):
        composed = compose(tiers, tier_scores)
        routes_tiers[name] = tiers
        entry = {"composed_score": round(float(composed.sum()) * SCALE, 2),
                 "tier_counts": {t: int((tiers == t).sum()) for t in TIERS},
                 "realized_mean_retained_fraction": round(float(
                     (np.array([retained[str(t)][i] for i, t in enumerate(tiers)]) / nvis_ev).mean()), 4)}
        if meta:
            entry.update(meta)
        methods[name] = (composed, entry)
        return composed

    # baselines
    head_ev = head_all[N_DEV:]
    add("p1_fixed", np.where(head_ev <= thr["p1"][0], "50",
                             np.where(head_ev >= thr["p1"][1], "100", "70")),
        {"thresholds_applied": thr["p1"], "source": "Smart-Val holdout calibration"})
    add("nvis_fixed", np.where(nvis_ev <= thr["n_vis"][0], "50",
                               np.where(nvis_ev >= thr["n_vis"][1], "100", "70")),
        {"thresholds_applied": thr["n_vis"]})
    low, high = np.quantile(head_ev, [0.42, 0.70], method="linear")
    add("p1_transductive", np.where(head_ev <= low, "50", np.where(head_ev >= high, "100", "70")),
        {"thresholds_on_target": [round(float(low), 6), round(float(high), 6)]})
    xb = predict(xbench_state, X.shape[1], (X_ev - mu_x) / sd_x)
    add("xbench_v3_seed0", assign_by_probability(xb, QUOTA),
        {"note": "gain_head ckpt_chartqa_seed0 (OCR+MME supervision), reused normalization verified"})
    for seed in SEEDS:
        p = predict(v3_models[seed]["state"], X.shape[1], (X_ev - mu) / sd)
        add(f"indomain_v3_seed{seed}", assign_by_probability(p, QUOTA),
            {"val_loss": v3_models[seed]["val_loss"], "epochs": v3_models[seed]["epochs"]})
    for seed in SEEDS:
        probs = predict_delta(delta_models[seed]["state"], X.shape[1], (X_ev - mu) / sd)
        values, m1, m2 = delta_values(probs)
        add(f"indomain_delta_seed{seed}", assign_by_probability(values, QUOTA),
            {"val_loss": delta_models[seed]["val_loss"], "epochs": delta_models[seed]["epochs"]})
    oracle = add("oracle", assign_by_probability(Y_ev.astype(np.float64), QUOTA),
                 {"note": "Hungarian on true outcomes; upper bound"})

    fixed_p1 = methods["p1_fixed"][0]
    control = exact_count_control(routes_tiers["p1_fixed"], tier_scores,
                                  comparison_seed("gain_indomain_chartqa"), scale=SCALE)
    for name, (composed, entry) in methods.items():
        if name == "p1_fixed":
            continue
        seed = comparison_seed(f"gain_indomain_chartqa:{name}:vs_p1_fixed")
        diff, ci = boot_binary([float(x) for x in composed], [float(x) for x in fixed_p1],
                               seed, scale=SCALE)
        entry["ci_vs_p1_fixed"] = {"diff": round(diff, 2),
                                   "ci95": [round(float(x), 2) for x in ci], "seed": str(seed)}

    margin_aucs = {}
    margin_aucs["p1_fixed"] = margin_diagnostic(lambda label: head_ev, Y_ev)
    margin_aucs["xbench_v3_seed0"] = margin_diagnostic(
        lambda label: {"50->70": xb[:, 1] - xb[:, 0], "70->100": xb[:, 2] - xb[:, 1],
                       "50->100": xb[:, 2] - xb[:, 0]}[label], Y_ev)
    p0 = predict(v3_models[0]["state"], X.shape[1], (X_ev - mu) / sd)
    margin_aucs["indomain_v3_seed0"] = margin_diagnostic(
        lambda label: {"50->70": p0[:, 1] - p0[:, 0], "70->100": p0[:, 2] - p0[:, 1],
                       "50->100": p0[:, 2] - p0[:, 0]}[label], Y_ev)
    probs0 = predict_delta(delta_models[0]["state"], X.shape[1], (X_ev - mu) / sd)
    _, m1, m2 = delta_values(probs0)
    margin_aucs["indomain_delta_seed0"] = margin_diagnostic(
        lambda label: {"50->70": m1, "70->100": m2, "50->100": m1 + m2}[label], Y_ev)

    records = []
    manifest = json.loads(corpus["manifest_path"].read_text(encoding="utf-8"))["rows"]
    for i in range(N_EVAL):
        record = {"eval_idx": i, "parquet_idx": N_DEV + i,
                  "row_id": manifest[N_DEV + i]["row_id"],
                  "head_score": round(float(head_ev[i]), 6), "n_vis": int(nvis_ev[i]),
                  "y50": int(Y_ev[i, 0]), "y70": int(Y_ev[i, 1]), "y100": int(Y_ev[i, 2])}
        for name, tiers in routes_tiers.items():
            record[f"tier_{name}"] = str(tiers[i])
            record[f"composed_{name}"] = int(methods[name][0][i])
        records.append(record)
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records)

    summary = {
        "schema_version": 1,
        "protocol": {
            "question": "does in-domain gain supervision beat the fixed-threshold P1 baseline "
                        "on held-out ChartQA-train items?",
            "corpus": "HuggingFaceM4/ChartQA official train split; dev = 1,000 items supervise "
                      "the heads, eval = 800 held-out items never used for training or selection; "
                      "the 2,500-item benchmark test set is untouched",
            "outcomes": "relaxed_overall at attention VisionZip 50/70% and vanilla, "
                        "max_pixels 1048576, min_pixels 3136 (matches benchmark protocol)",
            "features": "extract_features.py at min_pixels 262144 (matches P1 feature protocol)",
            "quota": QUOTA,
            "models": {"indomain_v3": "3-output P(correct|tier), BCE; Linear(4104,256)-ReLU-Dropout-Linear(256,3)",
                       "indomain_delta": "direct-delta: two 3-way softmaxes over (down,stay,up) for "
                                         "50->70 and 70->100; route values [0, m1, m1+m2] where "
                                         "m = P(up) - P(down)"},
            "seeds": list(SEEDS), "headline_seed": 0,
            "disclosure": "early stopping on a 100-item dev split (rng 0); no seed or model selected "
                          "on eval rows; all CIs exploratory and unadjusted for multiplicity",
            "random_control": "200 exact-count permutations, seed = SHA-256 '1234:gain_indomain_chartqa'",
            "xbench_reuse": "ckpt_chartqa_seed0 from eval_results/gain_head with reconstructed "
                            "pool normalization; verified by reproducing the frozen 77.04 route",
            "numpy_version": np.__version__, "torch_version": str(torch.__version__),
        },
        "inputs": corpus["inputs"] + [{"path": corpus["manifest_path"].relative_to(ROOT).as_posix(),
                                       "sha256": file_sha256(corpus["manifest_path"])}],
        "routes": {"path": "routes_eval.jsonl",
                   "sha256": __import__("hashlib").sha256(text.encode("utf-8")).hexdigest()},
        "methods": {name: entry for name, (_, entry) in methods.items()},
        "random_control_exact_counts": control,
        "margin_auc": margin_aucs,
        "delta_class_counts": {"50->70": {k: int((Y_dev[:, 1] - Y_dev[:, 0] == v).sum())
                                          for k, v in (("down", -1), ("stay", 0), ("up", 1))},
                               "70->100": {k: int((Y_dev[:, 2] - Y_dev[:, 1] == v).sum())
                                           for k, v in (("down", -1), ("stay", 0), ("up", 1))}},
    }
    atomic_write(OUT / "routes_eval.jsonl", text)
    atomic_write(OUT / "summary.json", json_text(summary))
    print("== ChartQA-train held-out (n=800, quotas 336/224/240) ==")
    for name, (_, entry) in methods.items():
        ci = entry.get("ci_vs_p1_fixed")
        extra = f"  vs p1_fixed {ci['diff']:+.2f} {ci['ci95']}" if ci else ""
        print(f"{name:22s} composed={entry['composed_score']:.2f} "
              f"retention={entry['realized_mean_retained_fraction']:.3f}{extra}")
    print(f"random={control['mean']}±{control['sd']}")
    print("saved", OUT / "summary.json")


if __name__ == "__main__":
    main()
