# P1 v2: unbiased budget-head evaluation with an independent test split.
# 828/104/104 by seeded permutation; early stop + best epoch on VAL only,
# test touched once per seed. Also reports the free-feature s_mean AUC on the
# SAME test split and the SAME 1024^2 features (matched-protocol comparison).
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "features" / "smartval"
LABELS = ROOT / "eval_results" / "smartval_precheck" / "per_sample.jsonl"
OUT = ROOT / "eval_results" / "budget_head_v2"


def build_xy():
    blob = torch.load(FEAT.with_suffix(".pt"), map_location="cpu", weights_only=False)
    stats = [json.loads(line) for line in FEAT.with_suffix(".jsonl").open(encoding="utf-8")]
    labels = {json.loads(line)["idx"]: float(json.loads(line)["use_tool"])
              for line in LABELS.open(encoding="utf-8")}
    X, y, idxs = [], [], []
    for i, st in enumerate(stats):
        if st["idx"] not in labels:
            continue
        scal = np.array([st["n_vis"], st["q_len"], st["s_mean"], st["s_max"],
                         st["s_top1"], st["s_top10"], st["conc30"], st["s_std"]],
                        dtype=np.float32)
        X.append(np.concatenate([scal,
                                 blob["v_mean"][i].float().numpy(),
                                 blob["q_emb"][i].float().numpy()]))
        y.append(labels[st["idx"]])
        idxs.append(st["idx"])
    return np.stack(X), np.array(y, dtype=np.float32), np.array(idxs), \
        np.array([st["s_mean"] for st in stats if st["idx"] in labels], dtype=np.float32)


def auc_mw(s, y):
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = y.sum(), (1 - y).sum()
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def run_seed(seed, X, y, s_mean):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_tr, n_va = int(0.8 * len(y)), int(0.1 * len(y))
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    mu, sd = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
    Xt = (X - mu) / sd
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
                              torch.nn.Dropout(0.3), torch.nn.Linear(256, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xtr = torch.tensor(Xt[tr]); ytr = torch.tensor(y[tr]).unsqueeze(1)
    Xva = torch.tensor(Xt[va]); Xte = torch.tensor(Xt[te])
    best_auc, best_state, patience = 0.0, None, 0
    for ep in range(300):
        net.train()
        perm = torch.randperm(len(tr))
        for b in range(0, len(tr), 64):
            j = perm[b:b + 64]
            opt.zero_grad()
            loss = lossf(net(Xtr[j]), ytr[j])
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            va_auc = auc_mw(net(Xva).squeeze(1).numpy(), y[va])
        if va_auc > best_auc:
            best_auc, best_state, patience = va_auc, \
                {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 20:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        te_auc = auc_mw(net(Xte).squeeze(1).numpy(), y[te])
    return {"seed": seed, "val_auc": round(best_auc, 4), "test_auc": round(te_auc, 4),
            "free_smean_test_auc": round(auc_mw(s_mean[te], y[te]), 4),
            "epochs": ep + 1, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, _, s_mean = build_xy()
    print(f"n={len(y)} pos_rate={y.mean():.3f} dim={X.shape[1]}")
    results = [run_seed(seed, X, y, s_mean) for seed in (0, 1, 2)]
    te = [r["test_auc"] for r in results]
    fr = [r["free_smean_test_auc"] for r in results]
    summary = {
        "protocol": "828/104/104 seeded permutation; early stop + best epoch on val only",
        "features": "1024^2 extract_features.py frozen features",
        "per_seed": results,
        "test_auc_mean": round(float(np.mean(te)), 4),
        "test_auc_sd": round(float(np.std(te, ddof=1)), 4),
        "free_smean_test_auc_mean": round(float(np.mean(fr)), 4),
        "free_smean_test_auc_sd": round(float(np.std(fr, ddof=1)), 4),
        "old_holdout_auc": 0.837,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
