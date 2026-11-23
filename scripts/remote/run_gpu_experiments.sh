#!/usr/bin/env bash
# GPU phase for the four priority experiments (run AFTER GPU is assigned).
#  1) P2 re-mine necessity labels (fixed forward) + retrain allocator
#  2) re-eval learned selector at 70% / 50%
#  3) matched random-50% OCRBench control (VZ_MODE=random, seed 1234)
# Each step logs its own file; failures do not abort later steps.
set -uo pipefail
export PATH=/root/miniconda3/envs/cvtz/bin:$PATH
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_OFFLINE=0
cd /root/cv
PY=/root/miniconda3/envs/cvtz/bin/python
MODEL=/root/cv/data/models/Qwen2.5-VL-3B-Instruct
RES=/root/cv/eval_results/a800
mkdir -p "$RES"

echo "== step 0: sanity =="
nvidia-smi -L || { echo NO_GPU; exit 1; }
$PY -c "import torch,transformers;print('torch',torch.__version__,torch.cuda.is_available(),'tf',transformers.__version__)"

echo "== step 1: re-mine necessity labels (fixed forward) =="
if [ ! -f /root/cv/necessity_v2/manifest.json ]; then
  $PY scripts/mine_necessity.py --model-dir "$MODEL" \
     --n-stream 500 --max-keep 250 --out-dir /root/cv/necessity_v2 \
     > /root/log_mine_v2.log 2>&1 || echo MINE_FAIL
  tail -2 /root/log_mine_v2.log
else
  echo "mine skipped (manifest exists)"
fi

echo "== step 2: retrain allocator on fresh labels =="
if [ -f /root/cv/necessity_v2/manifest.json ] && [ ! -f /root/cv/models/allocator_v2.pt ]; then
  $PY scripts/train_allocator.py /root/cv/necessity_v2 /root/cv/models/allocator_v2.pt \
     > /root/log_alloc_v2.log 2>&1 || echo TRAIN_FAIL
  tail -3 /root/log_alloc_v2.log
fi

echo "== step 3: learned selector re-eval @70% and @50% =="
if [ -f /root/cv/models/allocator_v2.pt ]; then
  VZ_MODE=learned VZ_HEAD=/root/cv/models/allocator_v2.pt \
    $PY scripts/eval_ocrbench.py --model visionzip --model-dir "$MODEL" \
       --dominant 0.65 --out "$RES/a800_learned70v2_ocrbench/preds.jsonl" \
    > /root/log_learned70v2.log 2>&1 || echo EVAL70_FAIL
  VZ_MODE=learned VZ_HEAD=/root/cv/models/allocator_v2.pt \
    $PY scripts/eval_ocrbench.py --model visionzip --model-dir "$MODEL" \
       --dominant 0.45 --out "$RES/a800_learned50v2_ocrbench/preds.jsonl" \
    > /root/log_learned50v2.log 2>&1 || echo EVAL50_FAIL
else
  echo "learned eval skipped (no allocator_v2)"
fi

echo "== step 4: matched random-50% OCRBench control =="
VZ_MODE=random VZ_SEED=1234 \
  $PY scripts/eval_ocrbench.py --model visionzip --model-dir "$MODEL" \
     --dominant 0.45 --out "$RES/a800_b2rand50_ocrbench/preds.jsonl" \
  > /root/log_b2rand50.log 2>&1 || echo RAND50_FAIL

echo "== summaries =="
for d in a800_learned70v2_ocrbench a800_learned50v2_ocrbench a800_b2rand50_ocrbench; do
  [ -f "$RES/$d/preds_summary.json" ] && \
    $PY -c "import json;s=json.load(open('$RES/$d/preds_summary.json'));print('$d',s.get('final_score_of_1000',s.get('relaxed_overall_pct',s.get('mme_total'))))"
done
echo "GPU_PHASE_DONE"
