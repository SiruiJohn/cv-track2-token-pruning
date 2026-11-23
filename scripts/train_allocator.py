# P2 step 2: train the token-level allocator g(v_i, q) on mined necessity.
# Input per token: [v_i; q; v_i*q] (6144). Loss: MSE to per-sample min-max
# normalized necessity + pairwise ranking hinge. Splits BY SAMPLE.
import glob
import json
import os
import sys

import torch

DATA = sys.argv[1] if len(sys.argv) > 1 else "/root/cv/necessity"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/root/cv/models/allocator.pt"
IN_DIM, HID = 6144, 256


def load_samples():
    samples = []
    for f in sorted(glob.glob(os.path.join(DATA, "s*.pt"))):
        d = torch.load(f, map_location="cpu", weights_only=False)
        v, q, nec = d["v"].float(), d["q"].float(), d["nec"].float()
        lo, hi = nec.min(), nec.max()
        nec = (nec - lo) / (hi - lo + 1e-6)
        samples.append((v, q, nec))
    return samples


def main():
    samples = load_samples()
    print(f"samples: {len(samples)}, tokens: {sum(s[0].shape[0] for s in samples)}")
    n_val = max(1, len(samples) // 5)
    rng = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(samples), generator=rng).tolist()
    val, tr = perm[:n_val], perm[n_val:]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.nn.Sequential(torch.nn.Linear(IN_DIM, HID), torch.nn.ReLU(),
                              torch.nn.Linear(HID, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    bce_rank = lambda d: torch.nn.functional.relu(0.5 - d).mean()

    def tokens_of(idx):
        v, q, nec = samples[idx]
        x = torch.cat([v, q.unsqueeze(0).expand(v.shape[0], -1), v * q], dim=1)
        return x.to(dev), nec.to(dev)

    best, best_state, patience = 1e9, None, 0
    for ep in range(60):
        net.train(); tr_loss = 0.0
        for idx in tr:
            x, y = tokens_of(idx)
            s = net(x).squeeze(1)
            loss = torch.nn.functional.mse_loss(s, y)
            # pairwise ranking on sampled token pairs
            pi = torch.randint(0, x.shape[0], (2048,), device=dev)
            pj = torch.randint(0, x.shape[0], (2048,), device=dev)
            m = y[pi] > y[pj] + 0.1
            if m.any():
                loss = loss + bce_rank((s[pi[m]] - s[pj[m]]))
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += float(loss)
        net.eval(); val_loss = 0.0
        with torch.no_grad():
            for idx in val:
                x, y = tokens_of(idx)
                val_loss += float(torch.nn.functional.mse_loss(net(x).squeeze(1), y))
        vl = val_loss / len(val)
        if vl < best - 1e-5:
            best, best_state, patience = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 8:
                break
        if ep % 5 == 0:
            print(f"ep{ep} train {tr_loss/len(tr):.4f} val {vl:.4f}", flush=True)
    print(f"best val MSE {best:.4f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"state": best_state, "in": IN_DIM, "hid": HID}, OUT)
    # spearman on val for a sanity readout
    from math import comb
    net.load_state_dict(best_state); net.eval()
    rho = []
    with torch.no_grad():
        for idx in val:
            x, y = tokens_of(idx)
            s = net(x).squeeze(1)
            r1 = s.argsort().argsort().float(); r2 = y.argsort().argsort().float()
            n = x.shape[0]
            num = ((r1 - r1.mean()) * (r2 - r2.mean())).sum()
            den = ((r1 - r1.mean()).pow(2).sum() * (r2 - r2.mean()).pow(2).sum()).sqrt()
            rho.append(float(num / (den + 1e-6)))
    print(f"val spearman(mean)={sum(rho)/len(rho):.4f}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
