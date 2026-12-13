# Redraw the NeurIPS report figures for the fixed-tier scores, example 505, and
# the Smart-Val resolution-label panel. Scores, intervals, and conclusions are
# read from the saved logs; this script only changes the artwork.
#
# NeurIPS text width is 5.5 in (single column, 10 pt Times). Figures are drawn
# at the width they occupy in report/main.tex so 8 pt labels stay 8 pt in print.
# Type is Liberation Serif (Times-metric) embedded as TrueType.

from pathlib import Path
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "eval_results" / "a800"
PRECHECK = ROOT / "eval_results" / "smartval_precheck"
BUDGET_HEAD = ROOT / "eval_results" / "budget_head_v2"
OUT = ROOT / "report" / "figs"
DATA = OUT / "src"
MEDIA = Path("/cursor/stores/bc-504af6f3-53ec-476a-a018-997ac1e746fd/media")

# Official NeurIPS text block. main.tex places these figures at the fractions below.
TEXTWIDTH = 5.5
WIDTH = {
    "fig_budget": 0.92 * TEXTWIDTH,
    "fig_heatmap": 1.00 * TEXTWIDTH,
    "gallery_0": 1.00 * TEXTWIDTH,
    "fig_signal": 1.00 * TEXTWIDTH,
}

# Okabe–Ito, distinguished by marker as well as color.
VAN, ATT, LEARNED, RANDOM = "#000000", "#0072B2", "#009E73", "#D55E00"

# Archived example 505. Strings are the saved predictions, not paraphrases.
# Learned-70 is the historical scorer (a800_learned70_ocrbench), which the
# caption identifies as predating the corrected supervision run.
CASE = {
    "idx": 505,
    "question_type": "Doc-oriented VQA",
    "question": "Where is the Breakfast ?",
    "reference": "Adam's Mark Hotel",
    "rows": [
        ("Unpruned", "The breakfast is at Adam's Mark Hotel.", "correct"),
        ("VisionZip-70%", "The breakfast is scheduled for 7:00 to 8:45 a.m. on Tuesday, January 6th.", "incorrect"),
        ("Learned-70%", "The breakfast is at Adam's Mark Hotel.", "correct"),
    ],
}

# Displayed Figure 6 annotations. They are the three-decimal rounding of the
# saved means and seed SDs (0.8226±0.0456 and 0.6157±0.0600).
SIGNAL_LABELS = ("0.823 ± 0.046", "0.616 ± 0.060")


def apply_style():
    for name in ("Regular", "Bold", "Italic", "BoldItalic"):
        path = f"/usr/share/fonts/truetype/liberation/LiberationSerif-{name}.ttf"
        matplotlib.font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "Liberation Serif",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.handlelength": 1.15,
        "legend.handletextpad": 0.35,
        "legend.columnspacing": 0.9,
        "savefig.dpi": 300,
        "figure.dpi": 120,
    })


def summary(run):
    return json.loads((BASE / run / "preds_summary.json").read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{name}.pdf"
    png = OUT / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    return pdf


def style_axes(ax):
    ax.tick_params(pad=1.5)
    ax.grid(axis="y", color="0.85", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)


def draw_budget():
    """Figure 3. OCRBench scores by nominal fixed tier."""
    key = "final_score_of_1000"
    # (legend, color, marker, [(retained %, run, label dx, label dy)])
    # dy shifts the numeric label so 655 and 664 at 70% do not collide.
    series = [
        ("Unpruned", VAN, "D", [(100, "a800_vanilla_ocrbench", -6, 0)]),
        ("VisionZip", ATT, "o", [(50, "a800_vz50_ocrbench", 5, 0),
                                 (70, "a800_vz70_ocrbench", 5, 0)]),
        ("Learned (fixed labels)", LEARNED, "s", [(50, "a800_learned50v2_ocrbench", 6, -7),
                                                  (70, "a800_learned70v2_ocrbench", 8, -8)]),
        ("Random", RANDOM, "^", [(50, "a800_b2rand50_ocrbench", 6, 6),
                                 (70, "a800_b2rand70_ocrbench", 8, 7)]),
    ]
    expected = {
        "a800_vanilla_ocrbench": 807,
        "a800_vz70_ocrbench": 709,
        "a800_vz50_ocrbench": 665,
        "a800_b2rand70_ocrbench": 664,
        "a800_learned70v2_ocrbench": 655,
        "a800_b2rand50_ocrbench": 615,
        "a800_learned50v2_ocrbench": 597,
    }
    for run, score in expected.items():
        got = summary(run)[key]
        if got != score:
            raise SystemExit(f"{run} score {got} != {score}")

    fig, ax = plt.subplots(figsize=(WIDTH["fig_budget"], 2.42))
    for label, color, marker, entries in series:
        pts = [(retained, summary(run)[key]) for retained, run, _, _ in entries]
        xs, ys = zip(*pts)
        if len(xs) > 1:
            ax.plot(xs, ys, color=color, lw=0.7, zorder=2, solid_capstyle="round")
        ax.scatter(xs, ys, c=color, marker=marker, s=22, linewidths=0.4,
                   edgecolors=color, label=label, zorder=3)
        for (xi, yi), (_, _, dx, dy) in zip(pts, entries):
            ax.annotate(
                str(yi), (xi, yi), xytext=(dx, dy), textcoords="offset points",
                va="center", ha="left" if dx >= 0 else "right",
                color=color, fontsize=7,
            )
    ax.set_xlim(43, 108)
    ax.set_ylim(575, 832)
    ax.set_xticks([50, 70, 100])
    ax.set_ylabel("OCRBench score (out of 1,000)")
    ax.set_xlabel("Nominal visual-token budget (%)")
    style_axes(ax)
    ax.legend(loc="upper left", ncols=2, borderaxespad=0.2)
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.16, top=0.97)
    save(fig, "fig_budget")


def draw_signal():
    """Figure 6. Full-set precheck histogram and held-out test AUC.

    The two panels stay on the protocols in the caption: the histogram is the
    training-free full-set precheck, and the AUC panel is the three held-out
    test splits. They are not a single comparison.
    """
    samples = rows(PRECHECK / "per_sample.jsonl")
    precheck = json.loads((PRECHECK / "summary.json").read_text(encoding="utf-8"))
    low = [r["s_mean"] for r in samples if not r["use_tool"]]
    high = [r["s_mean"] for r in samples if r["use_tool"]]
    if len(low) + len(high) != precheck["n"] or len(high) != precheck["pos"]:
        raise SystemExit("precheck counts do not match summary.json")
    if precheck["n"] != 1036 or precheck["pos"] != 518:
        raise SystemExit("unexpected Smart-Val precheck size")

    head = json.loads((BUDGET_HEAD / "summary.json").read_text(encoding="utf-8"))
    if (round(head["test_auc_mean"], 3), round(head["test_auc_sd"], 3)) != (0.823, 0.046):
        raise SystemExit("P1 test AUC rounding changed")
    if (round(head["free_smean_test_auc_mean"], 3), round(head["free_smean_test_auc_sd"], 3)) != (0.616, 0.060):
        raise SystemExit("s_mean test AUC rounding changed")
    seeds = head["per_seed"]
    if [s["n_test"] for s in seeds] != [105, 105, 105]:
        raise SystemExit("held-out test size is not three sets of 105")

    fig, (hist, result) = plt.subplots(
        1, 2, figsize=(WIDTH["fig_signal"], 2.28),
        gridspec_kw={"width_ratios": (1.55, 1.0), "wspace": 0.38},
    )
    bins = np.linspace(min(low + high), max(low + high), 29)
    for vals, name, color in (
        (low, "No high resolution", ATT),
        (high, "Needs high resolution", RANDOM),
    ):
        hist.hist(vals, bins=bins, histtype="step", lw=1.0, label=name, color=color, zorder=2)
    hist.set_title("(a)  Full-set precheck", loc="left", pad=3)
    hist.set_xlabel("Mean question relevance")
    hist.set_ylabel("Examples")
    hist.xaxis.set_major_locator(MaxNLocator(nbins=4))
    hist.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    hist.legend(loc="upper left", borderaxespad=0.15)
    style_axes(hist)

    means = [head["test_auc_mean"], head["free_smean_test_auc_mean"]]
    sds = [head["test_auc_sd"], head["free_smean_test_auc_sd"]]
    seed_vals = [
        [s["test_auc"] for s in seeds],
        [s["free_smean_test_auc"] for s in seeds],
    ]
    xs = np.arange(2)
    result.errorbar(
        xs, means, yerr=sds, fmt="o", color="#222222", ms=4.5, lw=0.7,
        capsize=2.2, capthick=0.6, elinewidth=0.7, zorder=3,
    )
    for x, vals in zip(xs, seed_vals):
        result.scatter(np.full(len(vals), x) - 0.16, vals, s=11, facecolors="none",
                       edgecolors="#555555", linewidths=0.6, zorder=2)
    for x, text, mean, sd in zip(xs, SIGNAL_LABELS, means, sds):
        result.text(x, mean + sd + 0.03, text, ha="center", va="bottom", fontsize=7, color="#222222")
    result.set_xlim(-0.62, 1.55)
    result.set_ylim(0.46, 1.06)
    result.set_xticks(xs, ["P1 head", r"$s_{\mathrm{mean}}$"])
    result.set_ylabel("AUC")
    result.set_title("(b)  Held-out test", loc="left", pad=3)
    result.set_xlabel("Not comparable to (a)")
    style_axes(result)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.90)
    save(fig, "fig_signal")


def _page_crop():
    """Document region of the archived example-505 card, with a small margin."""
    DATA.mkdir(parents=True, exist_ok=True)
    dest = DATA / "ocrbench505_page.png"
    if dest.exists():
        return Image.open(dest).convert("RGB")
    source = np.array(Image.open(OUT / "gallery_0.png").convert("RGB"))
    # Ink bbox of the page to the right of the card's left margin, above the
    # question block. Coordinates were measured on gallery_0.png.
    y1, y2, x1, x2 = 138, 955, 693, 1354
    pad = 14
    crop = source[y1 - pad:y2 + pad + 1, x1 - pad:x2 + pad + 1]
    Image.fromarray(crop).save(dest)
    return Image.fromarray(crop)


def _recover_grids():
    """Invert the archived jet overlays (alpha 0.45) on an 8 px cell grid.

    The archived figure draws each min--max-normalized map with jet at alpha
    0.45 over the page. Cell centers are constant enough to snap back to the
    colormap index. The Pearson correlation of the recovered maps prints as 0.20,
    matching the caption.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    dest = DATA / "ocrbench505_grids.npz"
    if dest.exists():
        loaded = np.load(dest)
        return loaded["attn"], loaded["rel"]

    archive = DATA / "ocrbench505_heatmap_source.png"
    if not archive.exists():
        shutil.copyfile(OUT / "fig_heatmap.png", archive)
    rgb = np.array(Image.open(archive).convert("RGB")).astype(np.float64)
    panels = (rgb[115:427, 425:657], rgb[115:427, 830:1062])
    alpha = 0.45
    jet = plt.get_cmap("jet")(np.linspace(0, 1, 256))[:, :3] * 255
    cs, gh, gw = 8, 39, 29
    grids = []
    for obs in panels:
        idx = np.zeros((gh, gw), dtype=np.int16)
        for i in range(gh):
            for j in range(gw):
                block = obs[i * cs + 3:(i + 1) * cs - 3, j * cs + 3:(j + 1) * cs - 3]
                color = block.mean(axis=(0, 1))
                recovered = (color - (1 - alpha) * 255) / alpha
                recovered = np.clip(recovered, 0, 255)
                idx[i, j] = int(((jet - recovered) ** 2).sum(1).argmin())
        grids.append(idx / 255.0)
    attn, rel = grids
    corr = float(np.corrcoef(attn.ravel(), rel.ravel())[0, 1])
    if f"{corr:.2f}" != "0.20":
        raise SystemExit(f"recovered map correlation prints as {corr:.2f}, not 0.20")
    np.savez(dest, attn=attn, rel=rel, correlation=corr)
    return attn, rel


def draw_heatmap():
    """Figure 4. Equal panels, one normalized color scale, no jet overlay."""
    page = np.array(_page_crop())
    attn, rel = _recover_grids()
    fig = plt.figure(figsize=(WIDTH["fig_heatmap"], 2.62))
    spec = fig.add_gridspec(
        1, 4, width_ratios=(1, 1, 1, 0.055), wspace=0.10,
        left=0.012, right=0.985, bottom=0.14, top=0.90,
    )
    panels = (
        (spec[0], page, None, "(a)  Input"),
        (spec[1], attn, "cividis", "(b)  Attention"),
        (spec[2], rel, "cividis", "(c)  Question relevance"),
    )
    mesh = None
    for slot, data, cmap, title in panels:
        ax = fig.add_subplot(slot)
        if cmap is None:
            ax.imshow(data, interpolation="nearest", aspect="auto")
        else:
            mesh = ax.pcolormesh(
                np.arange(data.shape[1] + 1), np.arange(data.shape[0] + 1), data,
                cmap=cmap, vmin=0, vmax=1, shading="flat",
            )
            ax.set_xlim(0, data.shape[1])
            ax.set_ylim(data.shape[0], 0)
            ax.set_aspect("auto")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.4)
            spine.set_color("0.35")
        ax.set_title(title, loc="left", pad=3, fontsize=8)
    cax = fig.add_subplot(spec[3])
    bar = fig.colorbar(mesh, cax=cax)
    bar.outline.set_linewidth(0.4)
    bar.set_ticks([0, 0.5, 1])
    bar.ax.tick_params(labelsize=6.5, width=0.4, length=2.0, pad=1)
    bar.set_label("Normalized", fontsize=7)
    save(fig, "fig_heatmap")


def draw_case():
    """Figure 5. Example 505 as a page plus a compact results list."""
    page = np.array(_page_crop())
    # Confirm the archived verdicts still match the prediction logs.
    checks = {
        "a800_vanilla_ocrbench": (1, "The breakfast is at Adam's Mark Hotel.", "prediction"),
        "a800_vz70_ocrbench": (0, "The breakfast is scheduled for 7:00 to 8:45 a.m. on Tuesday, January 6th.", "prediction"),
        "a800_learned70_ocrbench": (1, "The breakfast is at Adam's Mark Hotel.", "pred"),
    }
    for run, (score, text, field) in checks.items():
        found = None
        with (BASE / run / "preds.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("idx") == 505:
                    found = row
                    break
        if found is None or found["score"] != score or found[field] != text:
            raise SystemExit(f"example 505 changed in {run}")

    fig = plt.figure(figsize=(WIDTH["gallery_0"], 3.20))
    image_ax = fig.add_axes([0.018, 0.035, 0.38, 0.93])
    image_ax.imshow(page, interpolation="nearest", aspect="equal")
    image_ax.set_xticks([])
    image_ax.set_yticks([])
    for spine in image_ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)
        spine.set_color("0.25")

    text = fig.add_axes([0.44, 0.035, 0.54, 0.93])
    text.set_xlim(0, 1)
    text.set_ylim(0, 1)
    text.axis("off")

    def rule(y):
        text.plot([0, 1], [y, y], color="0.72", lw=0.45, clip_on=False)

    text.text(0, 0.985, "OCRBench 505", fontsize=9, va="top", color="#111111")
    text.text(0, 0.905, CASE["question_type"], fontsize=8, va="top", color="#333333")
    rule(0.855)
    # y is the top of each block. The answer sits one line below the label.
    blocks = [
        (0.815, "Question", None, "Where is the Breakfast ?"),
        (0.655, "Reference", None, "Adam's Mark Hotel"),
        (0.495, "Unpruned", "correct", "The breakfast is at Adam's Mark Hotel."),
        (0.335, "VisionZip-70%", "incorrect",
         "The breakfast is scheduled for 7:00 to\n8:45 a.m. on Tuesday, January 6th."),
        (0.125, "Learned-70%", "correct", "The breakfast is at Adam's Mark Hotel."),
    ]
    rules_between = (0.705, 0.545, 0.385, 0.215)
    for y in rules_between:
        rule(y)
    rule(0.025)
    for y, name, status, body in blocks:
        text.text(0, y, name, fontsize=8, va="top", color="#111111")
        if status:
            text.text(1, y, status, fontsize=8, va="top", ha="right", style="italic", color="#222222")
        text.text(0, y - 0.058, body, fontsize=8, va="top", color="#222222", linespacing=1.28)
    save(fig, "gallery_0")


def export_previews():
    """Write the four review PNGs under the names requested for the report figures."""
    mapping = {
        "fig_budget.png": "fig3.png",
        "fig_heatmap.png": "fig4.png",
        "gallery_0.png": "fig5.png",
        "fig_signal.png": "fig6.png",
    }
    MEDIA.mkdir(parents=True, exist_ok=True)
    for src, dest in mapping.items():
        shutil.copyfile(OUT / src, MEDIA / dest)


def main():
    apply_style()
    draw_budget()
    draw_signal()
    draw_heatmap()
    draw_case()
    export_previews()
    print("wrote", WIDTH)


if __name__ == "__main__":
    main()
