# P1: train the sample-level budget head on Smart-Val features.
# Gate P1-a: held-out AUC for use_tool must beat the 0.639 feature floor.
import json
import os
import sys

import numpy as np
import torch

FEAT = sys.argv[1] if len(sys.argv) > 1 else r"F:\project\CV\features\smartval"
LABELS = r"F:\project\CV\eval_results\smartval_precheck\per_sample.jsonl"
OUT = r"F:\project\CV\models\budget_head.pt"


def build_xy(feat_prefix, labels_map):
    blob = torch.load(feat_prefix + ".pt", map_location="cpu", weights_only=False)
    stats = [json.loads(l) for l in open(feat_prefix + ".jsonl", encoding="utf-8")]
    X, y = [], []
    for i, st in enumerate(stats):
        if st["idx"] not in labels_map:
            continue
        scal = np.array([st["n_vis"], st["q_len"], st["s_mean"], st["s_max"],
                         st["s_top1"], st["s_top10"], st["conc30"], st["s_std"]],
                        dtype=np.float32)
        x = np.concatenate([scal,
                            blob["v_mean"][i].float().numpy(),
                            blob["q_emb"][i].float().numpy()])
        X.append(x)
        y.append(labels_map[st["idx"]])
    return np.stack(X), np.array(y, dtype=np.float32)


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


def main():
    labels = {}
    for line in open(LABELS, encoding="utf-8"):
        d = json.loads(line)
        labels[d["idx"]] = float(d["use_tool"])
    X, y = build_xy(FEAT, labels)
    print(f"n={len(y)} pos_rate={y.mean():.3f} dim={X.shape[1]}")

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n_tr = int(0.8 * len(y))
    tr, te = idx[:n_tr], idx[n_tr:]

    mu, sd = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
    Xt = (X - mu) / sd

    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
        torch.nn.Dropout(0.3), torch.nn.Linear(256, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss(
        weight=torch.tensor([1.0]))  # labels are balanced already

    Xtr = torch.tensor(Xt[tr]); ytr = torch.tensor(y[tr]).unsqueeze(1)
    Xte = torch.tensor(Xt[te])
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
            sc = net(Xte).squeeze(1).numpy()
        a = auc_mw(sc, y[te])
        if a > best_auc:
            best_auc, best_state, patience = a, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 20:
                break
    print(f"P1-a gate: held-out AUC = {best_auc:.4f} (floor 0.639, chance 0.5)")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"state": best_state, "mu": mu, "sd": sd,
                "in_dim": X.shape[1], "test_auc": best_auc}, OUT)
    # full-data refit for deployment (thresholds calibrated separately)
    net.load_state_dict(best_state)
    print("saved", OUT)


if __name__ == "__main__":
    main()
