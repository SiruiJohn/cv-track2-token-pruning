# Solve pixel caps C70/C50 per benchmark such that the unpruned model's mean
# visual-token count equals the mean kept-token count of the VZ70 / VZ50 runs
# (equal average budget, resolution axis vs selection axis).
#
# Validation gate: the token counts computed here must match the frozen
# features n_vis EXACTLY, item by item, under the feature-extraction protocol
# (min_pixels=262144, max_pixels=1048576). Only after that gate passes are the
# solved caps reported.
#
# Run locally with the cvtz env:
#   HF_HOME=F:/project/CV/data/hf_cache HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
#   python -I scripts/remote/compute_caps.py
import json
import os
import pathlib

os.environ.setdefault("HF_HOME", r"F:\project\CV\data\hf_cache")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from datasets import load_dataset
from qwen_vl_utils import smart_resize

ROOT = pathlib.Path(r"F:\project\CV")
OUT = ROOT / "eval_results" / "cost_round"
REF_CAP = 1048576
CAPS = (REF_CAP, 2097152, 4194304)
BENCH = {
    # benchmark: (local HF repo id, runner min_pixels, runner default cap)
    "ocrbench": ("echo840/OCRBench", 262144, REF_CAP),
    "mme": ("lmms-lab-encoder/MME", 3136, REF_CAP),
    "chartqa": ("lmms-lab-encoder/ChartQA", 3136, REF_CAP),
}


def tokens_after_guard(size, min_px, max_px):
    """Replicate the harnesses' <28px guard, then the processor resize."""
    w, h = size
    if h < 28 or w < 28:
        s = (28 + 1) / min(h, w)
        w, h = max(28, round(w * s)), max(28, round(h * s))
    h_bar, w_bar = smart_resize(h, w, factor=28, min_pixels=min_px, max_pixels=max_px)
    return (h_bar * w_bar) // 784


def kept_by_pruning(n, ratio):
    ctx = max(int(0.05 * n), 1)
    return int(ratio * n) + ctx


def solve_cap(sizes_px, min_px, target):
    """Largest cap whose mean token count stays <= target (monotone in cap).

    The search lower bound is the floor itself: below it nothing changes, so
    if the target is under the all-floors mean the cap is floor-bound and we
    return the floor with a flag.
    """
    lo, hi = min_px, 40 * 1024 * 1024

    def mean_at(cap):
        return sum(tokens_after_guard(img, min_px, cap) for img in sizes_px) / len(sizes_px)

    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mean_at(mid) <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo, mean_at(lo)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for bench, (repo, run_min, run_cap) in BENCH.items():
        ds = load_dataset(repo, split="test")
        assert len(ds) == {"ocrbench": 1000, "mme": 2374, "chartqa": 2500}[bench], (bench, len(ds))
        sizes = []
        for doc in ds:
            img = doc["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            sizes.append(img.size)

        # validation gate vs frozen features (feature protocol, per item)
        feat_path = ROOT / "features" / f"{bench}.jsonl"
        feat_n = [json.loads(l)["n_vis"] for l in feat_path.open(encoding="utf-8") if l.strip()]
        feat_proto = [tokens_after_guard(s, 262144, REF_CAP) for s in sizes]
        mismatch = [i for i, (a, b) in enumerate(zip(feat_proto, feat_n)) if a != b]
        if mismatch:
            raise SystemExit(f"{bench}: feature validation failed on {len(mismatch)} items, "
                             f"first at {mismatch[:5]}: computed {feat_proto[mismatch[0]]} vs stored {feat_n[mismatch[0]]}")

        # run-protocol token counts (runner min_pixels), and pruned-run targets
        n_run = [tokens_after_guard(s, run_min, run_cap) for s in sizes]
        t70 = sum(kept_by_pruning(n, 0.65) for n in n_run) / len(n_run)
        t50 = sum(kept_by_pruning(n, 0.45) for n in n_run) / len(n_run)
        # Resolution-arm runs use a permissive floor (3136, the same value the
        # MME/ChartQA runner uses by default): OCRBench's own 262144 floor
        # already corresponds to ~338 mean tokens, above the VZ50 target, so
        # with it the low-budget resolution condition would be unreachable.
        res_min = 3136
        c70, m70 = solve_cap(sizes, res_min, t70)
        c50, m50 = solve_cap(sizes, res_min, t50)
        report[bench] = {
            "run_min_pixels": run_min, "resolution_arm_min_pixels": res_min,
            "n_items": len(ds),
            "mean_tokens_full": round(sum(n_run) / len(n_run), 2),
            "vz70_mean_kept": round(t70, 2), "vz50_mean_kept": round(t50, 2),
            "cap70": c70, "cap70_mean_tokens": round(m70, 2),
            "cap50": c50, "cap50_mean_tokens": round(m50, 2),
            "cap50_floor_bound": m50 > t50 + 0.5,
            "mean_tokens_2m": round(sum(tokens_after_guard(s, run_min, 2097152)
                                        for s in sizes) / len(sizes), 2),
            "mean_tokens_4m": round(sum(tokens_after_guard(s, run_min, 4194304)
                                        for s in sizes) / len(sizes), 2),
            "mean_pixels": round(sum(w * h for w, h in sizes) / len(sizes), 0),
        }
        print(bench, json.dumps(report[bench]), flush=True)
    (OUT / "caps.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("saved", OUT / "caps.json")


if __name__ == "__main__":
    main()
