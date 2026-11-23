# Generate report figures from saved evaluation results. CPU only.
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "eval_results" / "a800"
PRECHECK = ROOT / "eval_results" / "smartval_precheck"
BUDGET_HEAD = ROOT / "eval_results" / "budget_head_v2"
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
    ax.set_ylabel("Vanilla-to-random-70% gap closed (%)")
    print(f"Recovery (%), fixed={fixed}")
    save(fig, "fig_recovery")


def budget():
    key = "final_score_of_1000"
    # Entries are (retained %, run, label dy in points); dy != 0 shifts the value
    # label above (+) or below (-) the point to keep 655/664 at 70% readable.
    series = [
        ("Vanilla", VAN, "D", [(100, "a800_vanilla_ocrbench", 0)]),
        ("VisionZip", ATT, "o", [(50, "a800_vz50_ocrbench", 0), (70, "a800_vz70_ocrbench", 0)]),
        ("Learned (fixed labels)", LEARNED, "s", [(50, "a800_learned50v2_ocrbench", 0),
                                                  (70, "a800_learned70v2_ocrbench", -1)]),
        ("Random", RANDOM, "^", [(50, "a800_b2rand50_ocrbench", 0),
                                 (70, "a800_b2rand70_ocrbench", 1)]),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 2.85), layout="constrained")
    for label, color, marker, entries in series:
        pts = [(retained, summary(run)[key]) for retained, run, _ in entries]
        x, y = zip(*pts)
        ax.scatter(x, y, c=color, marker=marker, s=40, label=label, zorder=3)
        for (xi, yi), (_, _, dy) in zip(pts, entries):
            ax.annotate(str(yi), (xi, yi), xytext=(7, dy), textcoords="offset points",
                        va="center" if dy == 0 else ("bottom" if dy > 0 else "top"),
                        color=color, fontsize=9)
    scores = [summary(run)[key] for *_, entries in series for _, run, _ in entries]
    ax.set(xlim=(43, 109), ylim=(min(scores) - 9, 838), ylabel="OCRBench score (out of 1,000)",
           xlabel="Nominal visual-token budget (%)")
    ax.set_xticks([50, 70, 100])
    ax.grid(axis="y", alpha=.20)
    ax.legend(loc="upper left", ncols=2)
    save(fig, "fig_budget")


def categories():
    names = {
        "Regular Text Recognition": "Regular text", "Irregular Text Recognition": "Irregular text",
        "Artistic Text Recognition": "Artistic text", "Handwriting Recognition": "Handwriting",
        "Digit String Recognition": "Digit strings", "Non-Semantic Text Recognition": "Non-semantic text",
        "Scene Text-centric VQA": "Scene-text VQA", "Doc-oriented VQA": "Document VQA",
        "Key Information Extraction": "Key information extraction",
        "Handwritten Mathematical Expression Recognition": "Handwritten math",
    }
    series = [("Vanilla", VAN, "a800_vanilla_ocrbench"),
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
    samples = rows(PRECHECK / "per_sample.jsonl")
    precheck = json.loads((PRECHECK / "summary.json").read_text(encoding="utf-8"))
    auc = precheck["auc"]["s_mean"]
    low = [r["s_mean"] for r in samples if not r["use_tool"]]
    high = [r["s_mean"] for r in samples if r["use_tool"]]
    assert len(low) + len(high) == precheck["n"] and len(high) == precheck["pos"]
    head = json.loads((BUDGET_HEAD / "summary.json").read_text(encoding="utf-8"))
    splits = {(s["n_train"], s["n_val"], s["n_test"]) for s in head["per_seed"]}
    assert len(splits) == 1
    n_train, n_val, n_test = splits.pop()
    test_auc, test_sd = head["test_auc_mean"], head["test_auc_sd"]
    smean_auc, smean_sd = head["free_smean_test_auc_mean"], head["free_smean_test_auc_sd"]
    fig, (hist, result) = plt.subplots(1, 2, figsize=(7.5, 2.9),
                                       width_ratios=(1.55, 1), layout="constrained")
    bins = np.linspace(min(low + high), max(low + high), 29)
    for vals, name, color in [(low, "No high resolution", ATT), (high, "Needs high resolution", RANDOM)]:
        hist.hist(vals, bins=bins, histtype="step", lw=1.6, label=name, color=color)
    hist.set(title="(a) Training-free precheck", xlabel="Mean question relevance", ylabel="Examples")
    hist.xaxis.set_major_locator(MaxNLocator(nbins=4))
    hist.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    hist.legend(fontsize=8)
    hist.text(.98, .73, f"AUC {auc:.3f}\nFull set (n = 1,036)\n589,824 pixel cap", transform=hist.transAxes,
              ha="right", va="top", fontsize=9)
    result.axis("off")
    result.set_title("(b) Learned budget head")
    result.text(.05, .65, f"AUC {test_auc:.3f} ± {test_sd:.3f}", transform=result.transAxes, va="center",
                fontsize=16, weight="bold", color=ATT)
    result.text(.05, .48, f"Independent matched test\n3 seeds × ({n_train}/{n_val}/{n_test} "
                          f"train/val/test)\n1024² pixel cap\n"
                          f"s_mean matched AUC {smean_auc:.3f} ± {smean_sd:.3f}",
                transform=result.transAxes, va="top", linespacing=1.45)
    print(f"Signal: precheck AUC {auc:.3f}; head test AUC {test_auc:.3f} ± {test_sd:.3f}; "
          f"s_mean matched {smean_auc:.3f} ± {smean_sd:.3f}")
    save(fig, "fig_signal")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    categories()
    recovery()
    budget()
    signal()
