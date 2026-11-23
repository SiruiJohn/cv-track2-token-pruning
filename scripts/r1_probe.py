# R1 Stage-0 probe (R1_FEASIBILITY_v2.md §8.3): matched-budget recovery
# variants on streamed Smart-Train samples, MRoPE-corrected, single script.
#
# Per kept sample (greedy-correct filter, like mine_necessity):
#   - fork visual outputs: emb [N,2048], attn_logits [N], attn_key [1,N,80]
#   - nec labels: 8x8-block zero-ablation gold-logprob drop, fixed positions
#   - budgets {50: .45+.05, 70: .65+.05} x conditions:
#       A0   anchors keep own content (slot-preserving null)
#       A1   anchor + uniform group mean   (stock VisionZip semantics)
#       A2   anchor + seeded random convex group mean
#       AOR  anchor + nec-weighted group mean        (oracle weighting)
#       AORR slot = raw embedding of group's top-nec dropped token (oracle content)
#     plus budget-free lp_full reference.
#   - metric: teacher-forced gold logprob (same currency as nec labels).
# Selection/anchor/assignment replicate the fork's select_pixel math exactly;
# retained count = dom + ctx per sample, identical across conditions.
# Decision numbers: A800 @1024^2. Local 768^2 = smoke only.
import argparse
import json
import os
import sys
import time

import torch

SPECIALS = (151643, 151644, 151645, 151655)  # noqa: F841 (kept for parity notes)
GOLD_TOK_CAP = 24
BUDGETS = {"50": (0.45, 0.05), "70": (0.65, 0.05)}
CONDS = ("A0", "A1", "A2", "AOR", "AORR")


def norm_text(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="/root/cv/data/models/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--vz-code-dir", default="/root/cv")
    p.add_argument("--n-stream", type=int, default=60)
    p.add_argument("--max-keep", type=int, default=30)
    p.add_argument("--max-pixels", type=int, default=1048576)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dataset", choices=["smarttrain", "smartval"], default="smarttrain")
    p.add_argument("--dataset-dir", default=r"F:\project\CV\data\datasets\VisionThink-Smart-Val")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    sys.path.insert(0, args.vz_code_dir)
    from datasets import load_dataset
    from transformers import AutoProcessor
    from qwen2_5vl_visionzip import Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager").eval()
    processor = AutoProcessor.from_pretrained(
        args.model_dir, min_pixels=262144, max_pixels=args.max_pixels)
    embed = model.get_input_embeddings()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fout = open(args.out, "w", encoding="utf-8")
    kept_n = tried = 0
    t0 = time.perf_counter()

    if args.dataset == "smartval":  # local arrow copy, no network (smoke path)
        from datasets import load_from_disk
        stream = load_from_disk(args.dataset_dir)
    else:
        stream = load_dataset("Senqiao/VisionThink-Smart-Train", split="train",
                              streaming=True)
    for doc in stream:
        if tried >= args.n_stream or kept_n >= args.max_keep:
            break
        tried += 1
        try:
            q = doc["problem"].replace("<image>", " ").strip()  # §8.2 fix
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
            text = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
            inputs["attention_mask"] = None  # b=1 fork convention

            with torch.no_grad():
                gen = model.generate(**inputs, do_sample=False, max_new_tokens=32,
                                     num_beams=1)
            pred = processor.tokenizer.decode(
                gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            if norm_text(gold)[:24] not in norm_text(pred):
                continue

            hp, wp = int(inputs.image_grid_thw[0][1]), int(inputs.image_grid_thw[0][2])
            h2, w2 = hp // 2, wp // 2
            span_mask = (inputs.input_ids[0] == model.config.image_token_id)
            n_vis = int(span_mask.sum())
            if n_vis != h2 * w2:
                continue
            span_idx = span_mask.nonzero(as_tuple=True)[0]

            with torch.no_grad():
                emb, attn_logits, attn_key = model.visual(
                    inputs.pixel_values.to(torch.bfloat16),
                    grid_thw=inputs.image_grid_thw)          # [N,2048], [N], [1,N,80]

                ans_ids = processor.tokenizer(
                    gold, add_special_tokens=False,
                    return_tensors="pt").input_ids[0][:GOLD_TOK_CAP].cuda()
                L = int(inputs.input_ids.shape[1])
                A = int(ans_ids.numel())
                full_ids = torch.cat([inputs.input_ids[0], ans_ids])
                pos_full, _ = model.get_rope_index(           # [3,1,L+A] MRoPE fix
                    full_ids.unsqueeze(0), inputs.image_grid_thw,
                    torch.ones_like(full_ids).unsqueeze(0))   # (pos, rope_deltas) in 4.49

                base = embed(full_ids.cuda()).clone()
                base[span_idx] = emb.to(base.dtype)

                def ans_lp(row, pos):
                    out = model.model(input_ids=None, inputs_embeds=row.unsqueeze(0),
                                      attention_mask=None, position_ids=pos)
                    lg = model.lm_head(out.last_hidden_state[0, row.shape[0] - A - 1:
                                                              row.shape[0] - 1])
                    lp = torch.log_softmax(lg.float(), dim=-1)
                    return float(lp[torch.arange(A, device=row.device), ans_ids].sum())

                lp_full = ans_lp(base, pos_full)

                # nec labels: 8x8-block zero-ablation (positions fixed per §8.2)
                blk = 8
                nec = torch.zeros(n_vis, device=emb.device)
                for br in range((h2 + blk - 1) // blk):
                    for bc in range((w2 + blk - 1) // blk):
                        toks = [r * w2 + c
                                for r in range(br * blk, min((br + 1) * blk, h2))
                                for c in range(bc * blk, min((bc + 1) * blk, w2))]
                        ab = base.clone()
                        ab[span_idx[toks]] = 0
                        d = lp_full - ans_lp(ab, pos_full)
                        for t in toks:
                            nec[t] = d

                rec = {"sid": kept_n, "n_vis": n_vis, "q": q[:80], "gold": gold[:60],
                       "lp_full": lp_full, "budgets": {}}

                for bname, (dr, cr) in BUDGETS.items():
                    dom = int(dr * n_vis)
                    ctx = max(int(cr * n_vis), 1)
                    topk_idx = torch.topk(attn_logits, dom).indices
                    sel = torch.zeros(n_vis, dtype=torch.bool, device=attn_logits.device)
                    sel[topk_idx] = True
                    drop_pos = (~sel).nonzero(as_tuple=True)[0]
                    step = max(1, drop_pos.numel() // ctx)     # VZ L1981-82 semantics
                    anc_didx = torch.arange(0, drop_pos.numel(), step,
                                            device=drop_pos.device)[:ctx]
                    anc_raster = drop_pos[anc_didx]
                    keyn = attn_key[0] / (attn_key[0].norm(dim=-1, keepdim=True) + 1e-6)
                    na_mask = torch.ones(drop_pos.numel(), dtype=torch.bool,
                                         device=keyn.device)
                    na_mask[anc_didx] = False
                    na_pos = drop_pos[na_mask]                  # non-anchor dropped
                    assign = (keyn[na_pos] @ keyn[anc_raster].T).argmax(dim=1)

                    sel[anc_raster] = True                      # kept = dom + anchors
                    first, last = int(span_idx[0]), int(span_idx[-1])
                    kept_mask = span_mask.clone()
                    kept_mask[first:last + 1] = sel
                    kept_mask[:first] = True
                    kept_mask[last + 1:] = True
                    K = int(kept_mask.sum())
                    pos_row = torch.cat([pos_full[:, :, :L][:, :, kept_mask],
                                         pos_full[:, :, L:]], dim=2)  # [3,1,K+A]

                    base_kept = base[:L][kept_mask]              # [K,D] anchors raw
                    kept_span = sel.nonzero(as_tuple=True)[0]
                    rank = {int(v): i for i, v in enumerate(kept_span.tolist())}
                    anc_rank = torch.tensor([rank[int(a)] for a in anc_raster.tolist()],
                                            device=base.device)
                    chk = int(topk_idx.sum().item())            # A2 seed / audit

                    lp_conds = {}
                    for cond in CONDS:
                        row = base_kept.clone()
                        if cond == "A0":
                            pass
                        elif cond in ("A1", "A2", "AOR"):
                            for j in range(ctx):
                                m = na_pos[assign == j]
                                if m.numel() == 0:
                                    continue
                                memb = emb[m].float()
                                if cond == "A1":
                                    agg = memb.mean(0)
                                elif cond == "A2":
                                    g = torch.Generator().manual_seed(
                                        args.seed + chk * 1009 + j)
                                    w = torch.rand(m.numel(), generator=g).to(memb.device)
                                    agg = ((w / (w.sum() + 1e-6)).unsqueeze(1) * memb).sum(0)
                                else:                           # AOR nec-weighted
                                    nw = nec[m].clamp_min(0)
                                    agg = ((nw / (nw.sum() + 1e-6)).unsqueeze(1)
                                           * memb).sum(0)
                                row[anc_rank[j]] += agg.to(row.dtype)
                        else:                                   # AORR raw top-nec content
                            for j in range(ctx):
                                m = na_pos[assign == j]
                                if m.numel() == 0:
                                    continue
                                row[anc_rank[j]] = emb[m[int(nec[m].argmax())]].to(row.dtype)
                        lp_conds[cond] = ans_lp(torch.cat([row, base[L:]]), pos_row)
                    rec["budgets"][bname] = {"dom": dom, "ctx": ctx,
                                             "retained": dom + ctx, "chk": chk,
                                             "lp": lp_conds}

                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                kept_n += 1
                print(f"[{kept_n}] {time.perf_counter() - t0:.0f}s", flush=True)
        except Exception as e:
            import traceback
            print("skip:", type(e).__name__, str(e)[:90], flush=True)
            traceback.print_exc()
            if tried == 1:
                break  # fail fast on systematic errors during bring-up

    fout.close()
    print(f"PROBE_DONE kept={kept_n} tried={tried} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
