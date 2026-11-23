#!/usr/bin/env bash
# One-click lmms-eval launcher for the CV project (vanilla / VisionZip baselines).
# Usage: ./run_eval.sh <tasks> <limit|full> <tag>
#   ./run_eval.sh ocrbench full vanilla          # full OCRBench, vanilla model
#   ./run_eval.sh ocrbench,mmvet 100 debug       # 100 samples each, debug tag
#   MODEL=qwen2_5_vl_visionzip ./run_eval.sh ocrbench full visionzip70
#
# Environment facts baked in (verified 2026-09-18):
# - GPU here is RTX 5070 Ti Laptop 12GB (NOT the 4090 in PROJECT_PLAN.md).
#   max_pixels 1024*1024 + eager attention + expandable_segments fits; if OOM, drop to 768*768.
# - HF downloads need the local Clash proxy AND HF_HUB_DISABLE_XET=1 (XET breaks lmms-eval
#   downloads with LocalTokenNotFoundError).
set -euo pipefail

export https_proxy=http://127.0.0.1:7897
export http_proxy=http://127.0.0.1:7897
export HF_HOME=F:/project/CV/data/hf_cache
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/c/Users/siruiJohn/anaconda3/envs/cvtz/python.exe
MODEL="${MODEL:-qwen2_5_vl}"
MODEL_PATH="${MODEL_PATH:-F:/project/CV/data/models/Qwen2.5-VL-3B-Instruct}"
TASKS="${1:-ocrbench}"
LIMIT="${2:-full}"
TAG="${3:-run}"

LIMIT_ARG=""
if [ "$LIMIT" != "full" ]; then LIMIT_ARG="--limit $LIMIT"; fi

# shellcheck disable=SC2086
"$PY" -m lmms_eval \
  --model "$MODEL" \
  # sdpa + 768*768: the config verified to complete full runs on the 12GB GPU
  --model_args "pretrained=$MODEL_PATH,min_pixels=262144,max_pixels=589824,attn_implementation=sdpa" \
  --tasks "$TASKS" $LIMIT_ARG --batch_size 1 --log_samples \
  --output_path "F:/project/CV/eval_results/${TAG}_${MODEL}_${LIMIT}"
