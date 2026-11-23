# Smart-Val signal feasibility precheck (PROJECT_PLAN §4.2b / §11-14).
#
# Question: does the training-free question-relevance signal s_rel carry
# information about which samples NEED high resolution (use_tool=True)?
# If yes -> RQ2 premise holds before spending GPU time on full benchmarks.
#
# Cost: one vision-tower forward per sample, no generation.
# Signal: mean-pooled question embedding vs per-visual-token cosine (plan §3.2).
# Aggregates reported per-sample (all later reusable for RQ1/RQ3 analysis):
#   mean / max / top1pct / top10pct / conc30 (mass share of top-30% tokens) / std
import json
import os
import time

import torch
from datasets import load_from_disk

MODEL_DIR = os.environ.get("MODEL_DIR", r"F:\project\CV\data\models\Qwen2.5-VL-3B-Instruct")
DS_DIR = os.environ.get("SMARTVAL_DIR", r"F:\project\CV\data\datasets\VisionThink-Smart-Val")
OUT = os.environ.get("SMARTVAL_OUT", r"F:\project\CV\eval_results\smartval_precheck")

import os

os.makedirs(OUT, exist_ok=True)


def auc_mw(scores, labels):
    """Mann-Whitney AUC (rank-based, tie-aware). labels: 1 = use_tool True."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    n_pos = sum(labels)
    n_neg = n - n_pos
    sum_pos = sum(rk for rk, (_, lb) in zip(ranks, pairs) if lb == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        MODEL_DIR, min_pixels=262144, max_pixels=589824)  # same budget as harness
    embed = model.get_input_embeddings()

    ds = load_from_disk(DS_DIR)
    print("rows:", len(ds))

    rows = []
    t_start = time.perf_counter()
    for i, sample in enumerate(ds):
        info = sample["info"]
        img = sample["images"]
        if isinstance(img, list):
            img = img[0]
        img = img.convert("RGB")
        w, h = img.size
        if h < 28 or w < 28:
            s = (28 + 1) / min(h, w)
            img = img.resize((max(28, round(w * s)), max(28, round(h * s))))

        with torch.no_grad():
            iv = processor.image_processor(images=[img], return_tensors="pt")
            image_embeds = model.visual(
                iv["pixel_values"].to(model.device, torch.bfloat16),
                grid_thw=iv["image_grid_thw"].to(model.device),
            )  # [N, 2048], post-merger visual tokens as fed to the LLM

            q_ids = processor.tokenizer(
                sample["problem"], add_special_tokens=False,
                return_tensors="pt").input_ids.to(model.device)
            q_emb = embed(q_ids)[0]  # [Tq, 2048]
            q_mean = (q_emb / q_emb.norm(dim=-1, keepdim=True)).mean(0)
            q_last = q_emb[-1] / q_emb[-1].norm()
            ve = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
            s_rel_mean = (ve @ q_mean).float().cpu()
            s_rel_last = (ve @ q_last).float().cpu()

        n = s_rel_mean.numel()
        srt = torch.sort(s_rel_mean, descending=True).values
        k1 = max(1, n // 100)
        k30 = max(1, n * 3 // 10)
        rows.append({
            "idx": i, "use_tool": bool(info["use_tool"]),
            "data_source": sample["data_source"],
            "tgt": [info["tgt_height"], info["tgt_width"]],
            "n_vis": int(n), "orig": [w, h],
            "s_mean": float(s_rel_mean.mean()),
            "s_max": float(s_rel_mean.max()),
            "s_top1pct": float(srt[:k1].mean()),
            "s_top10pct": float(srt[: max(1, n // 10)].mean()),
            "conc30": float(srt[:k30].sum() / srt.sum()),
            "s_std": float(s_rel_mean.std()),
            "s_last_max": float(s_rel_last.max()),
            "s_last_mean": float(s_rel_last.mean()),
            "latency_s": round(time.perf_counter() - t_start, 1),
        })
        if (i + 1) % 100 == 0:
            print(f"[{i+1}/{len(ds)}] elapsed {time.perf_counter()-t_start:.0f}s", flush=True)

    with open(os.path.join(OUT, "per_sample.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    labels = [int(r["use_tool"]) for r in rows]
    signals = ["s_mean", "s_max", "s_top1pct", "s_top10pct", "conc30", "s_std",
               "s_last_max", "s_last_mean", "n_vis"]
    summary = {"n": len(rows), "pos": sum(labels),
               "elapsed_s": round(time.perf_counter() - t_start, 1), "auc": {}}
    for sig in signals:
        vals = [r[sig] for r in rows]
        summary["auc"][sig] = round(auc_mw(vals, labels), 4)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
