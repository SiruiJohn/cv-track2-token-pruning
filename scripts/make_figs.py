# Generate report figures from saved evaluation results. CPU only.
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "eval_results" / "a800"
OUT = ROOT / "report" / "figs"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 120, "savefig.dpi": 300,
})
VAN, ATT, LEARNED, RANDOM = "#333333", "#0072B2", "#009E73", "#D55E00"


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summary(run):
    return json.loads((BASE / run / "preds_summary.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


def gap_closed(score, control, vanilla):
    return 100 * (np.asarray(score) - control) / (np.asarray(vanilla) - control)


def recovery():
    benches = ["OCRBench", "ChartQA", "MME"]
    files = [
        ("final_score_of_1000", "a800_vanilla_ocrbench", "a800_vz70_ocrbench", "a800_b2rand70_ocrbench"),
        ("relaxed_overall_pct", "a800_chartqa_vanilla", "a800_chartqa_vz70", "a800_chartqa_b2rand70"),
        ("mme_total", "a800_mme_vanilla", "a800_mme_vz70", "a800_mme_b2rand70"),
    ]
    fixed = []
    for key, vanilla, attention, random in files:
        v, a, r = [summary(run)[key] for run in (vanilla, attention, random)]
        fixed.append(float(gap_closed(a, r, v)))
    fig, ax = plt.subplots(figsize=(5.0, 2.9), layout="constrained")
    x = np.arange(len(benches))
    ax.bar(x, fixed, width=.46, color=ATT)
    ax.set_xticks(x, benches)
    ax.set_ylim(-8, 40)
    ax.axhline(0, color=".28", lw=.8)
    ax.grid(axis="y", alpha=.20)
    ax.set_axisbelow(True)
    ax.bar_label(ax.containers[0], fmt="%.1f", padding=3, fontsize=9)
    ax.set_ylabel("Unpruned-to-random-70% gap closed (%)")
    print(f"Recovery (%), fixed={fixed}")
    save(fig, "fig_recovery")


def _paper_module():
    import importlib
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module("redraw_paper_figs")


def budget():
    paper = _paper_module()
    paper.apply_style()
    paper.draw_budget()


def categories():
    names = {
        "Regular Text Recognition": "Regular text", "Irregular Text Recognition": "Irregular text",
        "Artistic Text Recognition": "Artistic text", "Handwriting Recognition": "Handwriting",
        "Digit String Recognition": "Digit strings", "Non-Semantic Text Recognition": "Non-semantic text",
        "Scene Text-centric VQA": "Scene-text VQA", "Doc-oriented VQA": "Document VQA",
        "Key Information Extraction": "Key information extraction",
        "Handwritten Mathematical Expression Recognition": "Handwritten math",
    }
    series = [("Unpruned", VAN, "a800_vanilla_ocrbench"),
              ("VisionZip-70%", ATT, "a800_vz70_ocrbench"),
              ("Learned-70% (fixed labels)", LEARNED, "a800_learned70v2_ocrbench")]
    maxima, results = None, []
    for _, _, run in series:
        records = rows(BASE / run / "preds.jsonl")
        counts = Counter(r["question_type"] for r in records)
        if maxima is None:
            maxima = counts
        assert counts == maxima and sum(counts.values()) == 1000
        scores = Counter({c: 0 for c in counts})
        for r in records:
            scores[r["question_type"]] += r["score"]
        assert dict(scores) == summary(run)["per_category"]
        results.append(scores)
    order = sorted(maxima, key=lambda c: results[0][c] - results[1][c])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.9, 4.15), layout="constrained")
    for i, (name, color, _) in enumerate(series):
        ax.barh(y + (1 - i) * .24, [scores for scores in (results[i][c] for c in order)],
                height=.22, color=color, label=name)
    ax.set_yticks(y, [f"{names[c]} ({maxima[c]})" for c in order])
    ax.set(xlabel="Correct items", xlim=(0, max(max(r.values()) for r in results) * 1.10))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=3, borderaxespad=0)
    ax.grid(axis="x", alpha=.20)
    ax.set_axisbelow(True)
    print("Categories (correct counts):", {names[c]: [r[c] for r in results] for c in order})
    save(fig, "fig_categories")


def signal():
    paper = _paper_module()
    paper.apply_style()
    paper.draw_signal()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    categories()
    recovery()
    budget()
    signal()
