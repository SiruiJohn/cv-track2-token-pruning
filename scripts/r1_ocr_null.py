# R1 minimal OCRBench runner with INLINE scoring (no lmms-eval dependency).
# Measures VZ_RECOVERY variants end-to-end. Budget-identity audit via VZ_LOG_BUDGET.
# Scoring copied verbatim from lmms_eval.tasks.ocrbench.utils (deterministic).
import argparse
import json
import os
import sys
import time

import torch


def fold_fullwidth(text):
    out = []
    for ch in text:
        cp = ord(ch)
        if 0xFF01 <= cp <= 0xFF5E:
            out.append(chr(cp - 0xFEE0))
        elif ch == "\u3000":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def score(doc, pred):  # ocrbench_process_results verbatim
    gt = doc["answer"]
    ds = doc["dataset"]
    s = 0
    if ds == "HME100k":
        a = gt.strip().replace("\n", " ").replace(" ", "") if not isinstance(gt, list) else None
        p = pred.strip().replace("\n", " ").replace(" ", "")
        if isinstance(gt, list):
            for g in gt:
                if g.strip().replace("\n", " ").replace(" ", "") in p:
                    s = 1
        elif a in p:
            s = 1
    else:
        p = fold_fullwidth(pred).lower().strip().replace("\n", " ")
        if isinstance(gt, list):
            for g in gt:
                if fold_fullwidth(g).lower().strip().replace("\n", " ") in p:
                    s = 1
        elif fold_fullwidth(gt).lower().strip().replace("\n", " ") in p:
            s = 1
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="/root/cv/data/models/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--vz-code-dir", default="/root/cv")
    p.add_argument("--data-dir", default="/root/cv/data/datasets/OCRBench/data")
    p.add_argument("--dominant", type=float, required=True)
    p.add_argument("--contextual", type=float, default=0.05)
    p.add_argument("--max-pixels", type=int, default=1048576)
    p.add_argument("--budget-log", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.budget_log:
        os.environ["VZ_LOG_BUDGET"] = args.budget_log
    os.environ["VZ_DOMINANT"] = str(args.dominant)
    os.environ["VZ_CONTEXTUAL"] = str(args.contextual)

    sys.path.insert(0, args.vz_code_dir)
    from qwen2_5vl_visionzip import Qwen2_5_VLForConditionalGeneration
    from transformers import AutoProcessor
    from datasets import load_dataset

    files = sorted(f for f in os.listdir(args.data_dir) if f.endswith(".parquet"))
    ds = load_dataset("parquet",
                      data_files=[os.path.join(args.data_dir, f) for f in files],
                      split="train")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()
    processor = AutoProcessor.from_pretrained(
        args.model_dir, min_pixels=262144, max_pixels=args.max_pixels)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.budget_log, "w").close() if args.budget_log else None
    agg, times = {}, []
    fout = open(args.out, "w", encoding="utf-8")
    for i, doc in enumerate(ds):
        q = doc["question"].strip()
        img = doc["image"].convert("RGB")
        w, h = img.size
        if h < 28 or w < 28:
            s = (28 + 1) / min(h, w)
            img = img.resize((max(28, round(w * s)), max(28, round(h * s))))
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]},
        ]
        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], images=[img],
                           return_tensors="pt").to("cuda", torch.bfloat16)
        inputs["attention_mask"] = None
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**inputs, do_sample=False, num_beams=1,
                                 temperature=None, top_p=None, max_new_tokens=128)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        times.append(dt)
        n = inputs.input_ids.shape[1]
        pred = processor.tokenizer.decode(gen[0][n:], skip_special_tokens=True).strip()
        sc = score(doc, pred)
        agg[doc["question_type"]] = agg.get(doc["question_type"], 0) + sc
        fout.write(json.dumps({"idx": i, "qtype": doc["question_type"], "score": sc,
                               "pred": pred[:80], "latency_s": round(dt, 2)}) + "\n")
        fout.flush()
        if (i + 1) % 100 == 0:
            print(f"[{i+1}/{len(ds)}] total={sum(agg.values())} "
                  f"last100={sum(times[-100:])/100:.2f}s", flush=True)
    fout.close()
    summary = {"final_score_of_1000": sum(agg.values()), "per_category": agg,
               "recovery": os.environ.get("VZ_RECOVERY", "uniform"),
               "dominant": args.dominant, "contextual": args.contextual,
               "n": len(ds),
               "latency_s_mean": sum(times) / len(times),
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    with open(args.out.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
