# Unified harness for OCRBench / MME / ChartQA (vanilla | visionzip | B2).
# Prompts and scoring are copied from lmms-eval task utils (deterministic
# metrics only, per PROJECT_PLAN §4.6: no GPT judge).
#
#   --task ocrbench : substring match, final score /1000, per-question-type
#   --task mme      : yes/no pairwise acc+acc_plus per category, report
#                     perception_total / cognition_total / total
#   --task chartqa  : relaxed_overall accuracy (%) + human/augmented splits
import argparse
import collections
import json
import os
import sys
import time

import torch

TASKS = {}


def register(task):
    TASKS[task] = {}
    return TASKS[task]


# ---------------- OCRBench ----------------
t = register("ocrbench")
t["dataset_id"] = "echo840/OCRBench"; t["dir"] = "OCRBench"
t["split"] = "test"
t["max_new_tokens"] = 128


def t_ocr_doc(doc):
    from lmms_eval.tasks.ocrbench.utils import ocrbench_doc_to_text
    return ocrbench_doc_to_text(doc, {})


def t_ocr_score(doc, pred):
    from lmms_eval.tasks.ocrbench.utils import ocrbench_process_results
    r = ocrbench_process_results(doc, [pred])["ocrbench_accuracy"]
    return {"score": r["score"], "question_type": r["question_type"]}


def t_ocr_agg(recs):
    agg = collections.Counter()
    for r in recs:
        agg[r["question_type"]] += r["score"]
    return {"final_score_of_1000": sum(agg.values()), "per_category": dict(agg)}


t["doc_to_text"] = t_ocr_doc
t["score"] = t_ocr_score
t["aggregate"] = t_ocr_agg


# ---------------- MME ----------------
t = register("mme")
t["dataset_id"] = "lmms-lab-encoder/MME"; t["dir"] = "MME"
t["split"] = "test"
t["max_new_tokens"] = 16
MME_POST = "\nAnswer the question using a single word or phrase."


def t_mme_doc(doc):
    return doc["question"].strip() + MME_POST


def t_mme_score(doc, pred):
    from lmms_eval.tasks.mme.utils import parse_pred_ans, eval_type_dict
    pred_ans = parse_pred_ans(pred)
    gt = doc["answer"].lower().strip().replace(".", "")
    score = 1.0 if pred_ans == gt else 0.0
    key = "perception" if doc["category"] in eval_type_dict["Perception"] else "cognition"
    return {"score": score, "key": key, "category": doc["category"],
            "question_id": doc["question_id"]}


def t_mme_agg(recs):
    pairs = collections.defaultdict(dict)
    for r in recs:
        pairs[r["category"]].setdefault(r["question_id"], []).append(r["score"])
    per_cat = {}
    skipped = 0
    for cat, qs in pairs.items():
        total = 0.0
        for qid, scores in qs.items():
            if len(scores) != 2:  # pair split by --subsample; official metric needs both
                skipped += 1
                continue
            acc = sum(scores) / len(scores) * 100.0
            acc_plus = (sum(scores) == 2) * 100.0
            total += acc_plus + acc
        per_cat[cat] = round(total / max(1, len(qs)), 2)
    p = sum(v for k, v in per_cat.items() if k in
            ("existence", "count", "position", "color", "posters", "celebrity",
             "scene", "landmark", "artwork", "OCR"))
    c = sum(v for k, v in per_cat.items() if k in
            ("commonsense_reasoning", "numerical_calculation",
             "text_translation", "code_reasoning"))
    raw = sum(r["score"] for r in recs) / len(recs) * 100
    return {"mme_perception": round(p, 2), "mme_cognition": round(c, 2),
            "mme_total": round(p + c, 2), "raw_acc_pct": round(raw, 2),
            "pairs_skipped": skipped, "per_category": per_cat}


t["doc_to_text"] = t_mme_doc
t["score"] = t_mme_score
t["aggregate"] = t_mme_agg


# ---------------- ChartQA ----------------
t = register("chartqa")
t["dataset_id"] = "lmms-lab-encoder/ChartQA"; t["dir"] = "ChartQA"
t["split"] = "test"
t["max_new_tokens"] = 16
CQ_POST = "\nAnswer the question with a single word."


def t_cq_doc(doc):
    return doc["question"] + CQ_POST


def t_cq_score(doc, pred):
    from lmms_eval.tasks.chartqa.utils import chartqa_process_results
    r = chartqa_process_results(doc, [pred])
    return {"relaxed_overall": r["relaxed_overall"],
            "split": "human" if "relaxed_human_split" in r else "augmented"}


def t_cq_agg(recs):
    over = sum(r["relaxed_overall"] for r in recs) / len(recs) * 100
    hum = [r for r in recs if r["split"] == "human"]
    aug = [r for r in recs if r["split"] == "augmented"]
    return {"relaxed_overall_pct": round(over, 2),
            "relaxed_human_pct": round(sum(r["relaxed_overall"] for r in hum) /
                                       max(1, len(hum)) * 100, 2),
            "relaxed_augmented_pct": round(sum(r["relaxed_overall"] for r in aug) /
                                           max(1, len(aug)) * 100, 2)}


t["doc_to_text"] = t_cq_doc
t["score"] = t_cq_score
t["aggregate"] = t_cq_agg


# ---------------- engine ----------------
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
        attn_implementation=attn)
    processor = AutoProcessor.from_pretrained(
        args.model_dir, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    return model, processor


def load_ds(task_def, args):
    from datasets import load_dataset
    data_dir = os.environ.get("BENCH_DATA_DIR")  # offline: hf download --local-dir tree
    if data_dir:
        local = os.path.join(data_dir, task_def["dir"], "data")
        files = sorted(f for f in os.listdir(local) if f.endswith(".parquet"))
        ds = load_dataset("parquet",
                          data_files=[os.path.join(local, f) for f in files],
                          split="train")
    else:
        ds = load_dataset(task_def["dataset_id"], split=task_def["split"])
    if args.subsample:
        idx = sorted({round(i * len(ds) / args.subsample) for i in range(args.subsample)})
        ds = ds.select(idx)
    elif args.limit:
        ds = ds.select(range(args.limit))
    return ds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--model", choices=["vanilla", "visionzip"], required=True)
    p.add_argument("--model-dir", default=os.environ.get(
        "MODEL_DIR", r"F:\project\CV\data\models\Qwen2.5-VL-3B-Instruct"))
    p.add_argument("--dominant", type=float, default=0.65)
    p.add_argument("--contextual", type=float, default=0.05)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--min-pixels", type=int, default=28 * 28 * 4)
    p.add_argument("--max-pixels", type=int, default=1048576)  # 1024^2 paper budget
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--subsample", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t = TASKS[args.task]
    model, processor = build_model(args)
    ds = load_ds(t, args)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    recs, times = [], []
    with open(args.out, "w", encoding="utf-8") as fout:
        for i, doc in enumerate(ds):
            text = t["doc_to_text"](doc)
            img = doc["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            w, h = img.size
            if h < 28 or w < 28:
                s = (28 + 1) / min(h, w)
                img = img.resize((max(28, round(w * s)), max(28, round(h * s))))

            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": text},
                ]},
            ]
            input_text = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=[input_text], images=[img],
                               return_tensors="pt").to(model.device, torch.bfloat16)
            inputs["attention_mask"] = None

            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(
                    **inputs, do_sample=False, num_beams=1, temperature=None,
                    top_p=None, max_new_tokens=t["max_new_tokens"])
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            times.append(dt)

            n = inputs.input_ids.shape[1]
            pred = processor.tokenizer.decode(gen[0][n:], skip_special_tokens=True).strip()
            rec = {"idx": i, "latency_s": round(dt, 2), "pred": pred,
                   **t["score"](doc, pred)}
            fout.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fout.flush()
            if (i + 1) % 100 == 0:
                print(f"[{i+1}/{len(ds)}] last100_mean="
                      f"{sum(times[-100:])/min(100, len(times)):.2f}s "
                      f"peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB",
                      flush=True)
            recs.append(rec)

    summary = {"task": args.task, "model": args.model,
               "dominant": args.dominant, "contextual": args.contextual,
               "attn": "eager" if args.model == "visionzip" else args.attn,
               "max_pixels": args.max_pixels, "n": len(ds),
               "latency_s": {"mean": sum(times) / len(times),
                             "median": sorted(times)[len(times) // 2]},
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
               **t["aggregate"](recs)}
    with open(args.out.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
