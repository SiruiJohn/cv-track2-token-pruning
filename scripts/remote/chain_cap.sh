#!/usr/bin/env bash
# Resolution-vs-pruning cost round: exp 2 (stage profiling), exp 1 (matched
# mean-budget resolution arm vs pruning arm, same machine), exp 3 (extended
# visual context). One process per run; a failed run never aborts the chain.
# Progress = preds_summary.json files appearing under $RES, not just markers.
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export HF_HOME=/root/cv/data/hf_cache
export VZ_CODE_DIR=/root/cv/VisionZip/code/Qwen2_5_VL
export MODEL_DIR=/root/cv/data/models/Qwen2.5-VL-3B-Instruct
PY=/root/miniconda3/envs/cvtz/bin/python
RES=/root/cv/eval_results/cap_round
LOG=/root/logs_cap
C70_OCR=923462; C50_OCR=529983
C70_CQ=363397;  C50_CQ=253357
C70_MME=567302; C50_MME=339863
mkdir -p "$RES" "$LOG"
cd /root/cv

run_ocr () {  # name extra-args...
  local name=$1; shift
  echo "[chain] START ocr $name $(date +%H:%M:%S)"
  $PY scripts/eval_ocrbench.py --model-dir "$MODEL_DIR" "$@" \
    --out "$RES/$name/preds.jsonl" > "$LOG/$name.log" 2>&1 \
    && echo "[chain] OK ocr $name" || echo "[chain] FAIL ocr $name"
}
run_bench () {  # task name extra-args...
  local task=$1; local name=$2; shift 2
  echo "[chain] START $task $name $(date +%H:%M:%S)"
  $PY scripts/eval_bench.py --task "$task" --model-dir "$MODEL_DIR" "$@" \
    --out "$RES/$name/preds.jsonl" > "$LOG/$name.log" 2>&1 \
    && echo "[chain] OK $task $name" || echo "[chain] FAIL $task $name"
}

########## exp 2: stage profiling (150-item even stride, OCRBench protocol) ##########
prof () {
  local name=$1; shift
  echo "[chain] START prof $name $(date +%H:%M:%S)"
  $PY scripts/remote/cost_profile.py --n 150 --decode-tokens 64 \
    --model-dir "$MODEL_DIR" --out "$RES/prof_$name" "$@" \
    > "$LOG/prof_$name.log" 2>&1 \
    && echo "[chain] OK prof $name" || echo "[chain] FAIL prof $name"
}
prof vanilla_sdpa --model vanilla --attn sdpa
prof vanilla_eager --model vanilla --attn eager
prof vz70 --model visionzip --dominant 0.65
prof vz50 --model visionzip --dominant 0.45
echo "[chain] EXP2_DONE $(date +%H:%M:%S)"

########## exp 1: OCRBench (runner floor 262144; resolution arm floor 3136) ##########
run_ocr ocr_vanilla_sdpa_full --model vanilla --attn sdpa  --min-pixels 262144 --max-pixels 1048576
run_ocr ocr_vanilla_eager_full --model vanilla --attn eager --min-pixels 262144 --max-pixels 1048576
run_ocr ocr_vz70_full  --model visionzip --dominant 0.65 --min-pixels 262144 --max-pixels 1048576
run_ocr ocr_vz50_full  --model visionzip --dominant 0.45 --min-pixels 262144 --max-pixels 1048576
run_ocr ocr_vanilla_sdpa_c70 --model vanilla --attn sdpa  --min-pixels 3136 --max-pixels $C70_OCR
run_ocr ocr_vanilla_sdpa_c50 --model vanilla --attn sdpa  --min-pixels 3136 --max-pixels $C50_OCR
run_ocr ocr_vanilla_eager_c70 --model vanilla --attn eager --min-pixels 3136 --max-pixels $C70_OCR
run_ocr ocr_vanilla_eager_c50 --model vanilla --attn eager --min-pixels 3136 --max-pixels $C50_OCR
echo "[chain] EXP1_OCR_DONE $(date +%H:%M:%S)"

########## exp 1: ChartQA + MME (floor 3136 everywhere) ##########
run_bench chartqa cq_vanilla_sdpa_full --model vanilla --attn sdpa  --max-pixels 1048576
run_bench chartqa cq_vanilla_sdpa_c70  --model vanilla --attn sdpa  --max-pixels $C70_CQ
run_bench chartqa cq_vanilla_sdpa_c50  --model vanilla --attn sdpa  --max-pixels $C50_CQ
run_bench chartqa cq_vanilla_eager_full --model vanilla --attn eager --max-pixels 1048576
run_bench chartqa cq_vz70_full --model visionzip --dominant 0.65 --max-pixels 1048576
run_bench mme mme_vanilla_sdpa_full --model vanilla --attn sdpa  --max-pixels 1048576
run_bench mme mme_vanilla_sdpa_c70  --model vanilla --attn sdpa  --max-pixels $C70_MME
run_bench mme mme_vanilla_sdpa_c50  --model vanilla --attn sdpa  --max-pixels $C50_MME
run_bench mme mme_vanilla_eager_full --model vanilla --attn eager --max-pixels 1048576
run_bench mme mme_vz70_full --model visionzip --dominant 0.65 --max-pixels 1048576
echo "[chain] EXP1_DONE $(date +%H:%M:%S)"

########## exp 3: extended visual context (OCRBench, floor 262144) ##########
run_ocr ocr_vanilla_sdpa_2m --model vanilla --attn sdpa  --min-pixels 262144 --max-pixels 2097152
run_ocr ocr_vanilla_eager_2m --model vanilla --attn eager --min-pixels 262144 --max-pixels 2097152
run_ocr ocr_vz70_2m --model visionzip --dominant 0.65 --min-pixels 262144 --max-pixels 2097152
run_ocr ocr_vz50_2m --model visionzip --dominant 0.45 --min-pixels 262144 --max-pixels 2097152
echo "[chain] EXP3_2M_DONE $(date +%H:%M:%S)"
# 4M attempts: OOM is a valid outcome, record it and keep going.
run_ocr ocr_vanilla_sdpa_4m --model vanilla --attn sdpa --min-pixels 262144 --max-pixels 4194304
run_ocr ocr_vz70_4m --model visionzip --dominant 0.65 --min-pixels 262144 --max-pixels 4194304
echo "[chain] CHAIN_CAP_DONE $(date +%H:%M:%S)"
