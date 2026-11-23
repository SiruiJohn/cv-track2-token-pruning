# P2 step 1: mine oracle necessity labels by block ablation.
# For each Smart-Train sample (streamed, filtered by greedy-match correctness):
#   teacher-force the GOLD answer, measure answer logprob with each 8x8-token
#   block of visual embeddings zeroed; necessity(block) = lp_full - lp_block.
# Saved per sample: vision-tower outputs v [n,2048], pooled question embedding
# q [2048] (same tensors the deployment-time scorer will see), per-token
# necessity [n].
import argparse
import json
import os
import time

import torch

GOLD_TOK_CAP = 24
SPECIALS = (151643, 151644, 151645, 151655)


def norm_text(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="/root/cv/data/models/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--n-stream", type=int, default=500)
    p.add_argument("--max-keep", type=int, default=250)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    from datasets import load_dataset
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(
        args.model_dir, min_pixels=262144, max_pixels=1048576)
    embed = model.get_input_embeddings()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = []
    t0 = time.perf_counter()
    kept = tried = 0
    stream = load_dataset("Senqiao/VisionThink-Smart-Train", split="train", streaming=True)
    for doc in stream:
        if tried >= args.n_stream or kept >= args.max_keep:
            break
        tried += 1
        try:
            # R1 §8.2 fix: strip literal <image> placeholder (Smart-Train problems
            # carry it; eval-prompt tails never do — recipes must match)
            q = doc["problem"].replace("<image>", " ").replace("<|image|>", " ").strip()
            gold = str(doc["original_answer"]).strip()
            img = doc["images"]
            if isinstance(img, list):
                img = img[0]
            img = img.convert("RGB")
            w, h = img.size
            if h < 28 or w < 28:
                s = (28 + 1) / min(h, w)
                img = img.resize((max(28, round(w * s)), max(28, round(h * s))))

            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]},
            ]
            text = processor.apply_chat_template(messages, add_generation_prompt=True,
                                                 tokenize=False)
            inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
            # greedy filter: model must answer the gold string (loose containment)
            with torch.no_grad():
                gen = model.generate(**inputs, do_sample=False, max_new_tokens=32,
                                     num_beams=1)
            pred = processor.tokenizer.decode(gen[0][inputs.input_ids.shape[1]:],
                                              skip_special_tokens=True).strip()
            if norm_text(gold)[:24] not in norm_text(pred):
                continue

            hp, wp = int(inputs.image_grid_thw[0][1]), int(inputs.image_grid_thw[0][2])
            h2, w2 = hp // 2, wp // 2  # post-merge grid
            span_mask = (inputs.input_ids[0] == model.config.image_token_id)
            n_vis = int(span_mask.sum())
            if n_vis != h2 * w2:
                continue  # layout mismatch; skip

            with torch.no_grad():
                ve = model.visual(inputs.pixel_values.to(torch.bfloat16),
                                  grid_thw=inputs.image_grid_thw)
                ve = ve if ve.dim() == 2 else ve[0]
                # teacher-forced gold logprob machinery
                ans_ids = processor.tokenizer(gold, add_special_tokens=False,
                                              return_tensors="pt").input_ids[0][:GOLD_TOK_CAP]
                full_ids = torch.cat([inputs.input_ids[0],
                                      ans_ids.to(inputs.input_ids.device)])
                emb_all = embed(full_ids.to("cuda")).clone()
                span_idx = span_mask.nonzero(as_tuple=True)[0]
                emb_all[span_idx] = ve.to(emb_all.dtype)
                L = int(inputs.input_ids.shape[1])
                A = int(ans_ids.numel())

                # R1 §8.2 fix: explicit MRoPE positions from get_rope_index on the
                # full sequence (old code passed no position_ids, so model.model
                # fell back to sequential positions on all 3 rope dims — distorted
                # image-text geometry; labels minted before 2026-11 carry this skew)
                _ones = torch.ones_like(full_ids).unsqueeze(0)
                pos_full, _ = model.get_rope_index(           # (pos, rope_deltas)
                    full_ids.unsqueeze(0), inputs.image_grid_thw, _ones)  # [3,1,L+A]

                def ans_logprob(emb_row):
                    out = model.model(input_ids=None, inputs_embeds=emb_row.unsqueeze(0),
                                      attention_mask=None, position_ids=pos_full)
                    logits = model.lm_head(out.last_hidden_state[0, L - 1: L + A - 1])
                    lp = torch.log_softmax(logits.float(), dim=-1)
                    return lp[torch.arange(A), ans_ids.to("cuda")].sum().item()

                lp_full = ans_logprob(emb_all)
                # 8x8-token blocks
                blk = 8
                n_br, n_bc = (h2 + blk - 1) // blk, (w2 + blk - 1) // blk
                nec = torch.zeros(n_vis, dtype=torch.float32)
                for br in range(n_br):
                    for bc in range(n_bc):
                        rows = range(br * blk, min((br + 1) * blk, h2))
                        cols = range(bc * blk, min((bc + 1) * blk, w2))
                        toks = [r * w2 + c for r in rows for c in cols]
                        emb_ab = emb_all.clone()
                        emb_ab[span_idx[toks]] = 0
                        d = lp_full - ans_logprob(emb_ab)
                        for t in toks:
                            nec[t] = d

                # question embedding (deployment-time input, same recipe as fused mode)
                tid = inputs.input_ids[0]
                tail = tid[span_idx[-1] + 1:]
                end = (tail == 151645).nonzero(as_tuple=True)[0]
                if end.numel() > 0:
                    tail = tail[:end[0]]
                keep = torch.tensor([int(t) not in SPECIALS for t in tail.tolist()])
                qe = embed(tail[keep].unsqueeze(0).to("cuda"))[0].float().mean(0)
                qe = qe / (qe.norm() + 1e-6)

            sid = f"{kept:04d}"
            torch.save({
                "v": ve.float().cpu().to(torch.float16),
                "q": qe.to(torch.float16).cpu(),
                "nec": nec.cpu(),
                "meta": {"data_source": doc.get("data_source"), "h2": h2, "w2": w2,
                         "lp_full": lp_full, "q": q[:80], "gold": gold[:60]},
            }, os.path.join(args.out_dir, f"s{sid}.pt"))
            manifest.append({"sid": sid, "lp_full": lp_full,
                             "data_source": doc.get("data_source")})
            kept += 1
            if kept % 25 == 0:
                el = time.perf_counter() - t0
                print(f"kept {kept}/{tried} tried, {el:.0f}s elapsed", flush=True)
        except Exception as e:
            print("skip:", type(e).__name__, str(e)[:60], flush=True)

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump({"kept": kept, "tried": tried, "samples": manifest}, f, indent=1)
    print(f"MINE_DONE kept={kept} tried={tried} in {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
