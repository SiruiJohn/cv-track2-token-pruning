# Unified OCRBench harness: identical prompt/generation path for
#   --model vanilla | visionzip (B0 / B1 baselines; later also Method A/B).
# Reuses lmms-eval's official OCRBench scoring utils. Records per-sample
# latency and token counts (W1 deliverable: single-sample timing).
#
# VisionZip notes (verified 2026-09-18): needs transformers 4.49 pin, eager
# attention (its vision sdpa class ignores return_logits), attention_mask=None
# (batch=1, no padding), and local patches (cache_position trim + env ratios).
import argparse
import json
import os
import sys
import time

import torch


def build_model(args):
    from transformers import AutoProcessor

    if args.model == "visionzip":
        sys.path.insert(0, os.environ.get(
            "VZ_CODE_DIR", r"F:\project\CV\VisionZip\code\Qwen2_5_VL"))
        from qwen2_5vl_visionzip import Qwen2_5_VLForConditionalGeneration
        os.environ["VZ_DOMINANT"] = str(args.dominant)
        os.environ["VZ_CONTEXTUAL"] = str(args.contextual)
        attn = "eager"
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration
        attn = args.attn

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=attn,
    )
    processor = AutoProcessor.from_pretrained(
        args.model_dir, min_pixels=args.min_pixels, max_pixels=args.max_pixels,
    )
    return model, processor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["vanilla", "visionzip"], required=True)
    p.add_argument("--model-dir", default=os.environ.get(
        "MODEL_DIR", r"F:\project\CV\data\models\Qwen2.5-VL-3B-Instruct"))
    p.add_argument("--dominant", type=float, default=0.65)
    p.add_argument("--contextual", type=float, default=0.05)
    p.add_argument("--attn", default="sdpa", help="LLM attention impl (vanilla only)")
    p.add_argument("--min-pixels", type=int, default=262144)
    p.add_argument("--max-pixels", type=int, default=589824)
    p.add_argument("--limit", type=int, default=0, help="0 = full 1000")
    p.add_argument("--subsample", type=int, default=0,
                   help="N evenly spaced samples over the FULL set (OCRBench is "
                        "category-ordered, so --limit is category-biased)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from datasets import load_dataset
    from lmms_eval.tasks.ocrbench.utils import (
        ocrbench_doc_to_text,
        ocrbench_process_results,
    )

    model, processor = build_model(args)
    ds = load_dataset("echo840/OCRBench", split="test")
    if args.subsample:
        idx = sorted({round(i * len(ds) / args.subsample) for i in range(args.subsample)})
        ds = ds.select(idx)
    elif args.limit:
        ds = ds.select(range(args.limit))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = []
    times = []
    with open(args.out, "w", encoding="utf-8") as fout:
        for i, doc in enumerate(ds):
            text = ocrbench_doc_to_text(doc, {})
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": text},
                ]},
            ]
            input_text = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            img = doc["image"].convert("RGB")
            w, h = img.size  # tiny OCR crops can fall below the 28px ViT factor
            if h < 28 or w < 28:
                s = (28 + 1) / min(h, w)
                img = img.resize((max(28, round(w * s)), max(28, round(h * s))))
            inputs = processor(
                text=[input_text], images=[img],
                return_tensors="pt",
            ).to(model.device, torch.bfloat16)
            inputs["attention_mask"] = None  # b=1 no padding; keeps VisionZip consistent

            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(
                    **inputs, do_sample=False, num_beams=1, temperature=None,
                    top_p=None, max_new_tokens=128,
                )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            times.append(dt)

            n_prompt = inputs.input_ids.shape[1]
            pred = processor.tokenizer.decode(
                gen[0][n_prompt:], skip_special_tokens=True).strip()
            scored = ocrbench_process_results(doc, [pred])["ocrbench_accuracy"]
            rec = {
                "idx": i, "question_type": doc["question_type"],
                "dataset": doc["dataset"], "latency_s": round(dt, 2),
                "prompt_tokens": int(n_prompt),
                "new_tokens": int(gen.shape[1] - n_prompt), **scored,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if (i + 1) % 50 == 0:
                mean_t = sum(times[-50:]) / 50
                running = sum(r["score"] for r in results) + scored["score"]
                print(f"[{i+1}/{len(ds)}] running_score={running} "
                      f"last50_mean={mean_t:.2f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
            results.append(scored)

    # aggregate (same bucketing as lmms-eval utils)
    import collections
    agg = collections.defaultdict(int)
    for r in results:
        agg[r["question_type"]] += r["score"]
    final = sum(agg.values())
    times_s = sorted(times)
    summary = {
        "model": args.model, "dominant": args.dominant, "contextual": args.contextual,
        "attn": "eager" if args.model == "visionzip" else args.attn,
        "max_pixels": args.max_pixels, "n": len(ds),
        "final_score_of_1000": final,
        "per_category": dict(agg),
        "latency_s": {
            "mean": sum(times) / len(times), "median": times_s[len(times) // 2],
            "p95": times_s[int(len(times) * 0.95)], "max": times_s[-1],
        },
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    with open(args.out.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
