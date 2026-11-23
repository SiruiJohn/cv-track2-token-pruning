#!/usr/bin/env bash
# A800 (40GB) final-paper baseline chain @ 1024*1024 (plan §9.2 original budget).
# Run AFTER GPU mode is restored. Order: smoke -> vanilla -> VZ70 -> VZ50 -> B2.
set -uo pipefail
export MODEL_DIR=/root/cv/data/models/Qwen2.5-VL-3B-Instruct
export HF_HOME=/root/cv/data/hf_cache
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/miniconda3/envs/cvtz/bin/python
cd /root/cv
mkdir -p eval_results

MP=1048576  # 1024*1024, the 24GB-class budget restored on A800

# 1) smoke: visionzip single image
VZ_CODE_DIR=/root/cv SMOKE_IMG=/root/cv/imgs/titanic.png SMOKE_MAX_PIXELS=$MP \
  $PY scripts/visionzip_smoke_test.py
echo "SMOKE EXIT: $?"

# 2) vanilla (sdpa)
$PY scripts/eval_ocrbench.py --model vanilla --attn sdpa --max-pixels $MP \
  --out eval_results/a800_vanilla_ocrbench/preds.jsonl
echo "VANILLA EXIT: $?"

# 3) VisionZip 70%
VZ_CODE_DIR=/root/cv $PY scripts/eval_ocrbench.py --model visionzip \
  --dominant 0.65 --contextual 0.05 --max-pixels $MP \
  --out eval_results/a800_vz70_ocrbench/preds.jsonl
echo "VZ70 EXIT: $?"

# 4) VisionZip 50%
VZ_CODE_DIR=/root/cv $PY scripts/eval_ocrbench.py --model visionzip \
  --dominant 0.45 --contextual 0.05 --max-pixels $MP \
  --out eval_results/a800_vz50_ocrbench/preds.jsonl
echo "VZ50 EXIT: $?"

# 5) B2 random 70%
VZ_CODE_DIR=/root/cv VZ_MODE=random VZ_SEED=1234 $PY scripts/eval_ocrbench.py \
  --model visionzip --dominant 0.65 --contextual 0.05 --max-pixels $MP \
  --out eval_results/a800_b2rand70_ocrbench/preds.jsonl
echo "B2 EXIT: $?"
echo "CHAIN_DONE"
