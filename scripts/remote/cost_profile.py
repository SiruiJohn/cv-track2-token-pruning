# Stage-level cost profiling for the resolution-vs-pruning round (exp 2).
#
# Splits per-item cost into: vision-tower forward (which for VisionZip includes
# token selection), LLM prefill (+1 decode step), and multi-token decode, each
# with its own CUDA peak-memory reading. Also runs every config at a FIXED
# generation length (64) so decode time is not confounded by answer length.
#
# Timing caveats handled here:
# - torch.cuda.synchronize() around every timed segment;
# - max_new_tokens=1 isolates vision+prefill from decode;
# - per-item medians are reported (long-tail latency on OCR crops).
#
# Usage (on the GPU box): python cost_profile.py --model vanilla --attn sdpa \
#   --out /root/cv/eval_results/profile_ocrbench/vanilla_sdpa
import argparse
import json
import os
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["vanilla", "visionzip"], required=True)
p.add_argument("--attn", default="sdpa")
p.add_argument("--dominant", type=float, default=0.65)
p.add_argument("--contextual", type=float, default=0.05)
p.add_argument("--model-dir", default=os.environ.get(
    "MODEL_DIR", "/root/cv/data/models/Qwen2.5-VL-3B-Instruct"))
p.add_argument("--min-pixels", type=int, default=262144)
p.add_argument("--max-pixels", type=int, default=1048576)
p.add_argument("--n", type=int, default=150, help="even-stride subset size")
p.add_argument("--decode-tokens", type=int, default=64)
p.add_argument("--out", required=True)
args = p.parse_args()

from datasets import load_dataset
from lmms_eval.tasks.ocrbench.utils import ocrbench_doc_to_text

if args.model == "visionzip":
    import sys
    sys.path.insert(0, os.environ["VZ_CODE_DIR"])
    from qwen2_5vl_visionzip import Qwen2_5_VLForConditionalGeneration
    os.environ["VZ_DOMINANT"] = str(args.dominant)
    os.environ["VZ_CONTEXTUAL"] = str(args.contextual)
    attn = "eager"
else:
    from transformers import Qwen2_5_VLForConditionalGeneration
    attn = args.attn

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
    attn_implementation=attn).eval()
processor = __import__("transformers").AutoProcessor.from_pretrained(
    args.model_dir, min_pixels=args.min_pixels, max_pixels=args.max_pixels)

ds = load_dataset("echo840/OCRBench", split="test")
idx = sorted({round(i * len(ds) / args.n) for i in range(args.n)})
assert len(idx) == args.n


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**30, result


rows = []
with torch.no_grad():
    for k, i in enumerate(idx):
        doc = ds[i]
        text = ocrbench_doc_to_text(doc, {})
        img = doc["image"].convert("RGB")
        w, h = img.size
        if h < 28 or w < 28:
            s = (28 + 1) / min(h, w)
            img = img.resize((max(28, round(w * s)), max(28, round(h * s))))
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": text}]}]
        input_text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)

        t0 = time.perf_counter()
        inputs = processor(text=[input_text], images=[img], return_tensors="pt")
        inputs = inputs.to(model.device, torch.bfloat16)
        t_proc = time.perf_counter() - t0

        # (a) vision tower alone (includes VisionZip selection when active)
        pv = inputs.pop("pixel_values")
        gt = inputs.pop("image_grid_thw")
        t_vis, peak_vis, vis_out = timed(
            lambda: model.visual(pv.to(model.device, torch.bfloat16),
                                 gt.to(model.device)))  # grid stays int64
        if isinstance(vis_out, (tuple, list)):  # the fork returns (hidden, extras)
            vis_out = vis_out[0]
        n_vis = int(vis_out.shape[0]) if hasattr(vis_out, "shape") else -1
        inputs["pixel_values"] = pv
        inputs["image_grid_thw"] = gt

        # (b) vision + prefill + a single decode step
        one = {**inputs, "do_sample": False, "num_beams": 1, "temperature": None,
               "top_p": None, "max_new_tokens": 1}
        t_pre1, peak_pre, g1 = timed(lambda: model.generate(**one))

        # (c) full fixed-length generation (decode-length control)
        full = {**inputs, "do_sample": False, "num_beams": 1, "temperature": None,
                "top_p": None, "max_new_tokens": args.decode_tokens}
        t_full, peak_full, gfull = timed(lambda: model.generate(**full))
        n_prompt = inputs.input_ids.shape[1]
        gen_len = int(gfull.shape[1] - n_prompt)

        rows.append({"idx": i, "prompt_tokens": int(n_prompt), "n_vis": n_vis,
                     "t_proc": round(t_proc, 4), "t_vis": round(t_vis, 4),
                     "t_prefill1": round(t_pre1, 4), "t_full": round(t_full, 4),
                     "t_decode_per_token": round((t_full - t_pre1) / max(1, gen_len - 1), 5),
                     "peak_vis_gib": round(peak_vis, 3), "peak_prefill_gib": round(peak_pre, 3),
                     "peak_full_gib": round(peak_full, 3), "gen_len": gen_len})
        if (k + 1) % 25 == 0:
            print(f"[{k+1}/{len(idx)}] last25 t_vis={sum(r['t_vis'] for r in rows[-25:])/25:.3f} "
                  f"t_pre={sum(r['t_prefill1'] for r in rows[-25:])/25:.3f} "
                  f"t_full={sum(r['t_full'] for r in rows[-25:])/25:.3f} "
                  f"peak={max(r['peak_full_gib'] for r in rows[-25:]):.2f}GiB", flush=True)

med = lambda xs: sorted(xs)[len(xs) // 2]
summary = {
    "model": args.model, "attn": attn if args.model == "vanilla" else "eager(visionzip)",
    "dominant": args.dominant if args.model == "visionzip" else None,
    "min_pixels": args.min_pixels, "max_pixels": args.max_pixels,
    "n_items": len(rows), "stride": "round(i*n/%d)" % args.n,
    "decode_tokens": args.decode_tokens,
    "median": {k: med([r[k] for r in rows]) for k in
               ("t_proc", "t_vis", "t_prefill1", "t_full", "t_decode_per_token")},
    "mean": {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in
             ("t_proc", "t_vis", "t_prefill1", "t_full", "t_decode_per_token")},
    "peak_gib_max": {k: max(r[k] for r in rows) for k in
                     ("peak_vis_gib", "peak_prefill_gib", "peak_full_gib")},
    "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
    "mean_n_vis": round(sum(r["n_vis"] for r in rows) / len(rows), 1),
    "gen_len_hist": {str(g): sum(1 for r in rows if r["gen_len"] == g)
                     for g in sorted({r["gen_len"] for r in rows})},
}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out + ".jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(args.out + "_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1), flush=True)
