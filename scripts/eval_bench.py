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
        os.environ.pop("VZ_PASSTHROUGH", None)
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


# Frozen Smart-Val P1 cutoffs (eval_results/fixed_threshold). Do not retune on targets.
P1_LOW, P1_HIGH = -0.725853, 1.212287
FEATURE_MIN_PIXELS = 262144  # extract_features.py, the resolution the head was scored on
RAW_QUESTION = {"ocrbench": "question", "mme": "question", "chartqa": "question"}
OFFLINE_P1 = {
    "ocrbench": {"tiers": {"50": 587, "70": 243, "100": 170},
                 "score_key": "final_score_of_1000", "score": 730.0},
    "chartqa": {"tiers": {"50": 837, "70": 815, "100": 848},
                "score_key": "relaxed_overall_pct", "score": 77.72},
    "mme": {"tiers": {"50": 2320, "70": 54, "100": 0},
            "score_key": "correct_items", "score": 1946.0},
}


def harmonize(task, doc):
    # HuggingFaceM4 ChartQA uses query/label/human_or_machine. The harness and the
    # lmms scorer expect question/answer/type, which is also what the frozen routes used.
    if task != "chartqa" or ("question" in doc and "answer" in doc and "type" in doc):
        return doc
    row = dict(doc)
    if "question" not in row and "query" in row:
        row["question"] = row["query"]
    if "answer" not in row and "label" in row:
        label = row["label"]
        row["answer"] = label[0] if isinstance(label, (list, tuple)) else label
    if "type" not in row and "human_or_machine" in row:
        row["type"] = "human_test" if int(row["human_or_machine"]) == 0 else "augmented"
    return row


def prepare_image(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if h < 28 or w < 28:
        s = (28 + 1) / min(h, w)
        img = img.resize((max(28, round(w * s)), max(28, round(h * s))))
    return img


def budget_tokens(n_vis, dominant, contextual=0.05):
    # int(dominant * N) + max(int(contextual * N), 1), the fork's selection math.
    n = int(n_vis)
    return int(dominant * n) + max(int(contextual * n), 1)


def grid_tokens(inputs):
    g = inputs["image_grid_thw"][0].tolist()
    t, h, w = (int(x) for x in g)
    return t * (h // 2) * (w // 2)


def apply_tier(tier):
    # Read inside VisionZip.forward on the next generate. Tier 100 skips pruning.
    if tier == "50":
        os.environ.pop("VZ_PASSTHROUGH", None)
        os.environ["VZ_DOMINANT"] = "0.45"
        os.environ["VZ_CONTEXTUAL"] = "0.05"
    elif tier == "70":
        os.environ.pop("VZ_PASSTHROUGH", None)
        os.environ["VZ_DOMINANT"] = "0.65"
        os.environ["VZ_CONTEXTUAL"] = "0.05"
    elif tier == "100":
        os.environ["VZ_PASSTHROUGH"] = "1"
        os.environ["VZ_DOMINANT"] = "1"
        os.environ["VZ_CONTEXTUAL"] = "0"
    else:
        raise ValueError(f"unknown tier {tier}")


def load_p1_head(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = torch.nn.Sequential(
        torch.nn.Linear(ckpt["in_dim"], 256), torch.nn.ReLU(),
        torch.nn.Dropout(0.3), torch.nn.Linear(256, 1))
    net.load_state_dict(ckpt["state"])
    net.eval()
    return net, ckpt["mu"], ckpt["sd"]


def routing_observation(model, feat_processor, img, question):
    # Same recipe as scripts/extract_features.py, including the fp16 round-trip
    # the saved head was scored on.
    embed = model.get_input_embeddings()
    with torch.no_grad():
        iv = feat_processor.image_processor(images=[img], return_tensors="pt")
        out = model.visual(
            iv["pixel_values"].to(model.device, torch.bfloat16),
            grid_thw=iv["image_grid_thw"].to(model.device))
        ve = out[0] if isinstance(out, (tuple, list)) else out
        ve = ve.float()
        ve = ve / (ve.norm(dim=-1, keepdim=True) + 1e-6)
        q_ids = feat_processor.tokenizer(
            question, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(model.device)
        qe = embed(q_ids)[0].float()
        qe = qe / (qe.norm(dim=-1, keepdim=True) + 1e-6)
        q_mean = qe.mean(0)
        q_mean = q_mean / (q_mean.norm() + 1e-6)
        s_rel = (ve @ q_mean).cpu()
    n = int(s_rel.numel())
    srt = torch.sort(s_rel, descending=True).values
    stats = {
        "n_vis": n, "q_len": int(q_ids.shape[1]),
        "s_mean": float(s_rel.mean()), "s_max": float(s_rel.max()),
        "s_top1": float(srt[:max(1, n // 100)].mean()),
        "s_top10": float(srt[:max(1, n // 10)].mean()),
        "conc30": float(srt[:max(1, n * 3 // 10)].sum() / srt.sum()),
        "s_std": float(s_rel.std()),
    }
    v_mean = ve.mean(0).to(torch.float16).float().cpu()
    q_emb = q_mean.to(torch.float16).float().cpu()
    return stats, v_mean, q_emb


def p1_score(net, mu, sd, stats, v_mean, q_emb):
    import numpy as np
    scal = np.array([stats["n_vis"], stats["q_len"], stats["s_mean"], stats["s_max"],
                     stats["s_top1"], stats["s_top10"], stats["conc30"], stats["s_std"]],
                    dtype=np.float32)
    x = np.concatenate([scal, v_mean.numpy(), q_emb.numpy()])
    xt = torch.tensor((x - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        return float(net(xt).reshape(-1)[0].item())


def smart_resize(height, width, factor, min_pixels, max_pixels):
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as impl
    except ImportError:
        from transformers.models.qwen2_5_vl.image_processing_qwen2_5_vl import smart_resize as impl
    return impl(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)


def resize_to_vz70(img, min_pixels, max_pixels):
    # Same pixel cap. Pick a 28-aligned grid whose token count matches VisionZip-70
    # retention, int(0.65*N)+max(int(0.05*N),1), and keep the capped aspect ratio.
    w, h = img.size
    fh, fw = smart_resize(h, w, 28, min_pixels, max_pixels)
    n = (fh // 28) * (fw // 28)
    target = budget_tokens(n, 0.65, 0.05)
    if target >= n or n <= 1:
        return img, n, n, target
    scale = (target / n) ** 0.5
    th0 = max(1, int(round((fh * scale) / 28.0)))
    tw0 = max(1, int(round((fw * scale) / 28.0)))
    best = None
    for dh in range(-6, 7):
        for dw in range(-6, 7):
            gh, gw = th0 + dh, tw0 + dw
            if gh < 1 or gw < 1:
                continue
            th, tw = gh * 28, gw * 28
            if th * tw > max_pixels:
                continue
            got = gh * gw
            aspect = abs((th / tw) - (fh / fw))
            key = (abs(got - target), aspect)
            if best is None or key < best[0]:
                best = (key, th, tw, got)
    if best is None:
        return img, n, n, target
    _, th, tw, got = best
    return img.resize((tw, th), resample=3), n, got, target


def check_routes():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eval_fixed_threshold import assign_tiers
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ok = True
    for name, exp in OFFLINE_P1.items():
        path = os.path.join(root, "eval_results", "fixed_threshold", f"routes_{name}.jsonl")
        scores, labels = [], []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                scores.append(row["head_score"])
                labels.append(row["tier_p1"])
        pred = assign_tiers(scores, P1_LOW, P1_HIGH)
        bad = sum(str(a) != b for a, b in zip(pred, labels))
        counts = {tier: int((pred == tier).sum()) for tier in ("50", "70", "100")}
        print(f"{name} tiers={counts} mismatches={bad}")
        if bad or counts != exp["tiers"]:
            ok = False
    if ok:
        print("TIER_OK frozen cutoffs reproduce the offline routes")
    else:
        print("TIER_MISMATCH frozen cutoffs do not reproduce the offline routes")
    return 0 if ok else 1


def load_ds(task_def, args):
    from datasets import load_dataset
    data_dir = os.environ.get("BENCH_DATA_DIR")  # offline: hf download --local-dir tree
    if data_dir:
        local = os.path.join(data_dir, task_def["dir"], "data")
        files = sorted(f for f in os.listdir(local) if f.endswith(".parquet"))
        test_files = [f for f in files if f.startswith("test")]
        # ChartQA ships val next to test. The frozen routes and A800 logs are the test split.
        if test_files:
            files = test_files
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
    if "--check-routes" in sys.argv:
        raise SystemExit(check_routes())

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
    p.add_argument("--route", choices=["none", "p1"], default="none",
                   help="p1: per sample, routing features then frozen-threshold VisionZip tier")
    p.add_argument("--head", default=os.environ.get(
        "P1_HEAD", os.path.join(os.path.dirname(__file__), "..", "models", "budget_head.pt")))
    p.add_argument("--resize-ratio", type=float, default=0.0,
                   help="vanilla only. 0.7 resizes each image to the VisionZip-70 token count under the same max-pixels")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.route == "p1" and args.model != "visionzip":
        raise SystemExit("P1 routing loads the VisionZip class and switches VZ_DOMINANT per sample")
    if args.resize_ratio and (args.model != "vanilla" or abs(args.resize_ratio - 0.7) > 1e-6):
        raise SystemExit("Resize-70 is --model vanilla --resize-ratio 0.7")
    if args.route == "p1" and args.resize_ratio:
        raise SystemExit("routing and Resize-70 are separate runs")

    t = TASKS[args.task]
    model, processor = build_model(args)
    # Do not reset peak stats: the reported peak is max_memory_allocated of this
    # whole process, weights included.
    feat_processor = net = mu = sd = None
    if args.route == "p1":
        from transformers import AutoProcessor
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from eval_fixed_threshold import assign_tiers
        feat_processor = AutoProcessor.from_pretrained(
            args.model_dir, min_pixels=FEATURE_MIN_PIXELS, max_pixels=args.max_pixels)
        net, mu, sd = load_p1_head(args.head)
    ds = load_ds(t, args)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    recs, times, route_times, kept_tokens = [], [], [], []
    tier_counts = {"50": 0, "70": 0, "100": 0}
    with open(args.out, "w", encoding="utf-8") as fout:
        for i, doc in enumerate(ds):
            doc = harmonize(args.task, doc)
            text = t["doc_to_text"](doc)
            img = prepare_image(doc["image"])
            route_img = img
            n_full = retained = resize_target = None
            pixel_token = None
            if args.resize_ratio:
                img, n_full, retained, resize_target = resize_to_vz70(
                    img, args.min_pixels, args.max_pixels)
                ip = processor.image_processor
                pixel_token = (ip.min_pixels, ip.max_pixels)
                area = img.size[0] * img.size[1]
                ip.min_pixels = area
                ip.max_pixels = area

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
            if pixel_token is not None:
                processor.image_processor.min_pixels, processor.image_processor.max_pixels = pixel_token

            tier = head_score = n_vis = None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.route == "p1":
                stats, v_mean, q_emb = routing_observation(
                    model, feat_processor, route_img, doc[RAW_QUESTION[args.task]])
                head_score = p1_score(net, mu, sd, stats, v_mean, q_emb)
                tier = str(assign_tiers([head_score], P1_LOW, P1_HIGH)[0])
                apply_tier(tier)
                n_vis = stats["n_vis"]
                dominant = {"50": 0.45, "70": 0.65}[tier] if tier != "100" else None
                retained = n_vis if tier == "100" else budget_tokens(n_vis, dominant, 0.05)
                torch.cuda.synchronize()
            t_route = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(
                    **inputs, do_sample=False, num_beams=1, temperature=None,
                    top_p=None, max_new_tokens=t["max_new_tokens"])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            route_s = t_route - t0
            dt = t1 - t0
            times.append(dt)
            route_times.append(route_s)

            n = inputs.input_ids.shape[1]
            pred = processor.tokenizer.decode(gen[0][n:], skip_special_tokens=True).strip()
            rec = {"idx": i, "latency_s": round(dt, 4), "pred": pred,
                   **t["score"](doc, pred)}
            if args.route == "p1":
                rec.update({"tier": tier, "head_score": round(head_score, 6),
                            "n_vis": n_vis, "retained": int(retained),
                            "route_s": round(route_s, 4),
                            "gen_s": round(t1 - t_route, 4)})
                tier_counts[tier] += 1
                kept_tokens.append(int(retained))
            elif args.resize_ratio:
                rec.update({"n_vis_capped": int(n_full), "retained": int(retained),
                            "resize_target": int(resize_target),
                            "n_vis_gen": grid_tokens(inputs)})
                kept_tokens.append(int(grid_tokens(inputs)))
            elif args.model == "visionzip":
                n_gen = grid_tokens(inputs)
                kept = budget_tokens(n_gen, args.dominant, args.contextual)
                rec.update({"n_vis": n_gen, "retained": kept})
                kept_tokens.append(kept)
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
               "min_pixels": args.min_pixels, "max_pixels": args.max_pixels,
               "route": args.route, "resize_ratio": args.resize_ratio,
               "n": len(ds),
               "latency_s": {"mean": sum(times) / len(times),
                             "median": sorted(times)[len(times) // 2]},
               "latency_includes_routing": args.route == "p1",
               "route_latency_fraction": (sum(route_times) / sum(times)) if args.route == "p1" else 0.0,
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
               "peak_memory": "max_memory_allocated over the whole process, including weights",
               **t["aggregate"](recs)}
    if args.task == "mme":
        summary["correct_items"] = int(sum(r["score"] for r in recs))
    if kept_tokens:
        summary["estimated_total_tokens"] = int(sum(kept_tokens))
        summary["estimated_mean_retained_tokens"] = round(sum(kept_tokens) / len(kept_tokens), 1)
    if args.route == "p1":
        summary["thresholds"] = [P1_LOW, P1_HIGH]
        summary["feature_min_pixels"] = FEATURE_MIN_PIXELS
        summary["tier_counts"] = tier_counts
        summary["tier100"] = "VZ_PASSTHROUGH=1 inside the eager VisionZip module"
    with open(args.out.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if args.route == "p1" and args.limit == 0 and args.subsample == 0:
        exp = OFFLINE_P1[args.task]
        got = summary.get(exp["score_key"])
        print(f"SCORE {args.task} got={got} offline_replay={exp['score']}", flush=True)
        if tier_counts != exp["tiers"]:
            print(f"TIER_MISMATCH {args.task} got={tier_counts} expected={exp['tiers']}",
                  flush=True)
            print("thresholds stay frozen; inspect tier assignment before any other change",
                  flush=True)
            raise SystemExit(2)
        print(f"TIER_OK {args.task} {tier_counts}", flush=True)


if __name__ == "__main__":
    main()
