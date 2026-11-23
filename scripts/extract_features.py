# P1 feature extraction: one frozen vision-tower forward per sample.
# Saves per-sample: scalar stats of s_rel (as in smartval precheck) +
# pooled visual embedding (2048) + question embedding (2048), fp16.
# Datasets: smartval | ocrbench | mme | chartqa (native row order preserved,
# matching the eval harness idx — required for offline composition later).
import argparse
import json
import os
import time

import torch

DS = {
    "smartval": dict(src="local", path="SMARTVAL_DIR"),
    "ocrbench": dict(src="hf", rid="echo840/OCRBench", split="test", qfield="question"),
    "mme": dict(src="parquet", dirn="MME", qfield="question"),
    "chartqa": dict(src="parquet", dirn="ChartQA", qfield="question"),
}


def load_ds(name):
    from datasets import load_dataset, load_from_disk
    d = DS[name]
    if d["src"] == "local":
        return load_from_disk(os.environ.get(d["path"], "/root/cv/data/datasets/VisionThink-Smart-Val"))
    if d["src"] == "parquet":
        base = os.environ.get("BENCH_DATA_DIR", "/root/cv/data/datasets")
        local = os.path.join(base, d["dirn"], "data")
        files = sorted(f for f in os.listdir(local) if f.endswith(".parquet"))
        return load_dataset("parquet", data_files=[os.path.join(local, f) for f in files], split="train")
    return load_dataset(d["rid"], split=d["split"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DS))
    p.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/root/cv/data/models/Qwen2.5-VL-3B-Instruct"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(
        args.model_dir, min_pixels=262144, max_pixels=1048576)
    embed = model.get_input_embeddings()

    ds = load_ds(args.dataset)
    if args.limit:
        ds = ds.select(range(args.limit))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    stats, v_means, q_embs = [], [], []
    t0 = time.perf_counter()
    for i, doc in enumerate(ds):
        if DS[args.dataset]["src"] == "local":
            q = doc["problem"]
            img = doc["images"]
            if isinstance(img, list):
                img = img[0]
        else:
            q = doc[DS[args.dataset]["qfield"]]
            img = doc["image"]
        img = img.convert("RGB")
        w, h = img.size
        if h < 28 or w < 28:
            s = (28 + 1) / min(h, w)
            img = img.resize((max(28, round(w * s)), max(28, round(h * s))))
        with torch.no_grad():
            iv = processor.image_processor(images=[img], return_tensors="pt")
            out = model.visual(
                iv["pixel_values"].to(model.device, torch.bfloat16),
                grid_thw=iv["image_grid_thw"].to(model.device))
            ve = out[0] if isinstance(out, (tuple, list)) else out  # [N,2048]
            ve = ve.float()
            ve = ve / (ve.norm(dim=-1, keepdim=True) + 1e-6)
            q_ids = processor.tokenizer(q, add_special_tokens=False,
                                        return_tensors="pt").input_ids.to(model.device)
            qe = embed(q_ids)[0].float()
            qe = qe / (qe.norm(dim=-1, keepdim=True) + 1e-6)
            q_mean = qe.mean(0)
            q_mean = q_mean / (q_mean.norm() + 1e-6)
            s_rel = (ve @ q_mean).cpu()

        n = s_rel.numel()
        srt = torch.sort(s_rel, descending=True).values
        stats.append({
            "idx": i, "n_vis": int(n), "q_len": int(q_ids.shape[1]),
            "s_mean": float(s_rel.mean()), "s_max": float(s_rel.max()),
            "s_top1": float(srt[:max(1, n // 100)].mean()),
            "s_top10": float(srt[:max(1, n // 10)].mean()),
            "conc30": float(srt[:max(1, n * 3 // 10)].sum() / srt.sum()),
            "s_std": float(s_rel.std()),
        })
        v_means.append(ve.mean(0).to(torch.float16).cpu())
        q_embs.append(q_mean.to(torch.float16).cpu())
        if (i + 1) % 200 == 0:
            print(f"[{i+1}/{len(ds)}] {time.perf_counter()-t0:.0f}s", flush=True)

    torch.save({"v_mean": torch.stack(v_means), "q_emb": torch.stack(q_embs)},
               args.out + ".pt")
    with open(args.out + ".jsonl", "w", encoding="utf-8") as f:
        for r in stats:
            f.write(json.dumps(r) + "\n")
    print(f"DONE {len(stats)} samples in {time.perf_counter()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
