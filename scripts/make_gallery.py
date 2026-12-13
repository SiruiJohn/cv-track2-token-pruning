# Sample gallery + spatial-signal heatmaps.
# The report figures for example 505 and the fixed-tier / Smart-Val panels are
# drawn by scripts/redraw_paper_figs.py. This file still builds the archived
# cards and, with --heatmaps, the CUDA token grids.
# Cards: OCRBench cases where vanilla is right, attention-70% wrong, learned-70%
# right (recovery cases). Heatmaps: per-token attention importance s_attn vs
# question relevance s_rel on the post-merge grid (needs the patched VZ visual,
# which returns (embeddings, attn_logits, attn_key) -- logits are per merged
# token, size h2*w2).
import argparse
from io import BytesIO
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "eval_results" / "a800"
OUT = ROOT / "report" / "figs"
plt.rcParams.update({"font.size": 10, "savefig.dpi": 300})
VZ_DIR = ROOT / "VisionZip" / "code" / "Qwen2_5_VL"
MODEL_DIR = ROOT / "data" / "models" / "Qwen2.5-VL-3B-Instruct"


def load_scores(run):
    d = {}
    with (BASE / run / "preds.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d[r["idx"]] = r
    return d


def pick_cases(van, att, lea, want=3):
    out = []
    for idx, r in van.items():
        if r["score"] == 1 and att[idx]["score"] == 0 and lea[idx]["score"] == 1:
            out.append((idx, r))
    out.sort(key=lambda t: t[1]["question_type"] in
             ("Key Information Extraction", "Doc-oriented VQA"), reverse=True)
    return out[:want]


def render_card(idx, doc, img, preds, path):
    entries = [("Question", doc["question"], "#222222"),
               ("Reference", " / ".join(doc["answer"]), "#222222")]
    for name, prediction, score in preds:
        status, color = ("Correct", "#006044") if score == 1 else ("Incorrect", "#a33d00")
        entries.append((f"{name} ({status})", prediction, color))

    width = 7.0
    img_height = min(3.0, width * img.height / img.width)
    text_height = .25
    wrapped = []
    for label, text, color in entries:
        text = fill(" ".join(text.split()), width=82, break_long_words=False)
        height = .36 + .18 * text.count("\n")
        wrapped.append((label, text, color, height))
        text_height += height
    total = img_height + text_height + .28
    fig = plt.figure(figsize=(width, total))
    ax = fig.add_axes([.02, (text_height + .10) / total, .96, img_height / total])
    ax.imshow(img)
    ax.axis("off")
    fig.text(.02, 1 - .07 / total, f"OCRBench #{idx} | {doc['question_type']}",
             va="top", fontsize=10, weight="bold")
    y = text_height
    for label, text, color, height in wrapped:
        fig.text(.02, y / total, label, va="top", color=color, weight="bold", fontsize=9.5)
        fig.text(.02, (y - .16) / total, text, va="top", color="#222222", fontsize=9.5,
                 linespacing=1.18)
        y -= height
    fig.savefig(path, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def heat(model, processor, img, q, path, title_extra=""):
    import torch
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if h < 28 or w < 28:
        s = (28 + 1) / min(h, w)
        img = img.resize((max(28, round(w * s)), max(28, round(h * s))))
    with torch.no_grad():
        iv = processor.image_processor(images=[img], return_tensors="pt")
        emb, sa, _ = model.visual(iv["pixel_values"].to("cuda", torch.bfloat16),
                                  grid_thw=iv["image_grid_thw"].to("cuda"))
        qids = processor.tokenizer(q, add_special_tokens=False,
                                   return_tensors="pt").input_ids.to("cuda")
        qe = model.get_input_embeddings()(qids)[0].float().mean(0)
        qe = qe / (qe.norm() + 1e-6)
        ve = emb.float()
        ve = ve / (ve.norm(dim=-1, keepdim=True) + 1e-6)
        sr = ve @ qe
    sa = sa.float().cpu().numpy()
    sr = sr.float().cpu().numpy()
    thw = iv["image_grid_thw"][0]
    h2, w2 = int(thw[1]) // 2, int(thw[2]) // 2
    g_a = sa.reshape(h2, w2)
    g_r = sr.reshape(h2, w2)
    g_a = (g_a - g_a.min()) / (g_a.max() - g_a.min() + 1e-6)
    g_r = (g_r - g_r.min()) / (g_r.max() - g_r.min() + 1e-6)
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.2))
    axs[0].imshow(img.resize((w2 * 12, h2 * 12)))
    axs[0].set_title("input", fontsize=8)
    for ax, g, name in [(axs[1], g_a, r"$s_{attn}$ (attention)"),
                        (axs[2], g_r, r"$s_{rel}$ (question)")]:
        ax.imshow(img.resize((w2 * 12, h2 * 12)))
        ax.imshow(g, cmap="jet", alpha=0.45)
        ax.set_title(name, fontsize=8)
    for ax in axs:
        ax.axis("off")
    r = np.corrcoef(sa, sr)[0, 1]
    fig.suptitle(f"Example-level Pearson r = {r:.2f} {title_extra}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description="Render OCRBench case cards from saved predictions")
    parser.add_argument("--ocrbench-parquet", type=Path, required=True)
    parser.add_argument("--heatmaps", action="store_true", help="also recompute spatial maps on CUDA")
    args = parser.parse_args()
    runs = [("Unpruned", load_scores("a800_vanilla_ocrbench")),
            ("VisionZip-70%", load_scores("a800_vz70_ocrbench")),
            ("Learned-70%", load_scores("a800_learned70_ocrbench"))]
    table = pq.read_table(args.ocrbench_parquet, columns=["image", "question", "answer", "question_type"])
    van, att, lea = (records for _, records in runs)
    if not (table.num_rows == len(van) == len(att) == len(lea) == 1000):
        raise ValueError("Expected the full OCRBench split and three complete prediction logs")
    cases = pick_cases(van, att, lea)
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []
    for k, (idx, rec) in enumerate(cases):
        doc = table.slice(idx, 1).to_pylist()[0]
        if doc["question_type"] != rec["question_type"] or doc["answer"] != rec["ground_truth"]:
            raise ValueError(f"OCRBench source and prediction log disagree for row {idx}")
        with Image.open(BytesIO(doc["image"]["bytes"])) as source:
            img = source.convert("RGB")
        preds = []
        for name, records in runs:
            row = records[idx]
            pred = row["prediction"] if "prediction" in row else row["pred"]
            preds.append((name, pred, row["score"]))
        render_card(idx, doc, img, preds, OUT / f"gallery_{k}.png")
        sources.append((img, doc["question"]))
    print("Recovery cases:", [idx for idx, _ in cases])
    if not args.heatmaps:
        return

    import sys
    import torch
    sys.path.insert(0, str(VZ_DIR))
    from qwen2_5vl_visionzip import Qwen2_5_VLForConditionalGeneration
    from transformers import AutoProcessor

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()
    processor = AutoProcessor.from_pretrained(MODEL_DIR, min_pixels=262144, max_pixels=589824)
    heat(model, processor, *sources[0], OUT / "fig_heatmap.png")
    heat(model, processor, VZ_DIR.parent / "imgs" / "titanic.png",
         "What are the two people doing?", OUT / "fig_heatmap_nat.png")


if __name__ == "__main__":
    main()
