#!/usr/bin/env bash
# Repair chain: re-run the MME section fully offline (BENCH_DATA_DIR parquet
# layout + offline dataset flags) and then the exp-3 context-scaling section.
# Skips everything already completed in chain_cap.sh.
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export BENCH_DATA_DIR=/root/cv/data/datasets
export PYTHONUNBUFFERED=1
export HF_HOME=/root/cv/data/hf_cache
export VZ_CODE_DIR=/root/cv/VisionZip/code/Qwen2_5_VL
export MODEL_DIR=/root/cv/data/models/Qwen2.5-VL-3B-Instruct
PY=/root/miniconda3/envs/cvtz/bin/python
RES=/root/cv/eval_results/cap_round
LOG=/root/logs_cap
C70_MME=567302; C50_MME=339863
mkdir -p "$RES" "$LOG"
cd /root/cv

run_bench () {
  local task=$1; local name=$2; shift 2
  echo "[repair] START $task $name $(date +%H:%M:%S)"
  $PY scripts/eval_bench.py --task "$task" --model-dir "$MODEL_DIR" "$@" \
    --out "$RES/$name/preds.jsonl" > "$LOG/$name.log" 2>&1 \
    && echo "[repair] OK $task $name" || echo "[repair] FAIL $task $name"
}
run_ocr () {
  local name=$1; shift
  echo "[repair] START ocr $name $(date +%H:%M:%S)"
  $PY scripts/eval_ocrbench.py --model-dir "$MODEL_DIR" "$@" \
    --out "$RES/$name/preds.jsonl" > "$LOG/$name.log" 2>&1 \
    && echo "[repair] OK ocr $name" || echo "[repair] FAIL ocr $name"
}

run_bench mme mme_vanilla_sdpa_full --model vanilla --attn sdpa  --max-pixels 1048576
run_bench mme mme_vanilla_sdpa_c70  --model vanilla --attn sdpa  --max-pixels $C70_MME
run_bench mme mme_vanilla_sdpa_c50  --model vanilla --attn sdpa  --max-pixels $C50_MME
run_bench mme mme_vanilla_eager_full --model vanilla --attn eager --max-pixels 1048576
run_bench mme mme_vz70_full --model visionzip --dominant 0.65 --max-pixels 1048576
echo "[repair] EXP1_MME_DONE $(date +%H:%M:%S)"

run_ocr ocr_vanilla_sdpa_2m --model vanilla --attn sdpa  --min-pixels 262144 --max-pixels 2097152
run_ocr ocr_vanilla_eager_2m --model vanilla --attn eager --min-pixels 262144 --max-pixels 2097152
run_ocr ocr_vz70_2m --model visionzip --dominant 0.65 --min-pixels 262144 --max-pixels 2097152
run_ocr ocr_vz50_2m --model visionzip --dominant 0.45 --min-pixels 262144 --max-pixels 2097152
echo "[repair] EXP3_2M_DONE $(date +%H:%M:%S)"
run_ocr ocr_vanilla_sdpa_4m --model vanilla --attn sdpa --min-pixels 262144 --max-pixels 4194304
run_ocr ocr_vz70_4m --model visionzip --dominant 0.65 --min-pixels 262144 --max-pixels 4194304
echo "[repair] CHAIN_CAP_DONE $(date +%H:%M:%S)"
