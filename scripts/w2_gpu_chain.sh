#!/usr/bin/env bash
# W2 GPU chain: B2 sanity (20) -> VZ 50% full -> B2 random full (OCRBench, harness).
# Requires VZ_MODE/VZ_SEED only for the B2 legs (exported below).
set -uo pipefail
export HF_HOME=F:/project/CV/data/hf_cache
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/siruiJohn/anaconda3/envs/cvtz/python.exe
cd "F:/project/CV"

# 1) B2 random sanity: 20 samples, must complete without error
export VZ_MODE=random VZ_SEED=1234
"$PY" scripts/eval_ocrbench.py --model visionzip --limit 20 \
  --out eval_results/b2random20_sanity/preds.jsonl
echo "B2 SANITY EXIT: $?"

# 2) VisionZip 50% tier full (VZ_MODE unset -> attn)
unset VZ_MODE
"$PY" scripts/eval_ocrbench.py --model visionzip --dominant 0.45 --contextual 0.05 \
  --out eval_results/visionzip50_ocrbench/preds.jsonl
echo "VZ50 EXIT: $?"

# 3) B2 random full: same 70% budget as visionzip70_ocrbench
export VZ_MODE=random VZ_SEED=1234 VZ_DOMINANT=0.65 VZ_CONTEXTUAL=0.05
"$PY" scripts/eval_ocrbench.py --model visionzip \
  --out eval_results/b2random70_ocrbench/preds.jsonl
echo "B2 FULL EXIT: $?"
