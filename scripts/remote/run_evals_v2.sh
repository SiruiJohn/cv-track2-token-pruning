#!/usr/bin/env bash
# Re-run the failed eval steps with the correct fork import path.
set -uo pipefail
export PATH=/root/miniconda3/envs/cvtz/bin:$PATH
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_OFFLINE=1
export VZ_CODE_DIR=/root/cv/VisionZip/code/Qwen2_5_VL
cd /root/cv
PY=/root/miniconda3/envs/cvtz/bin/python
MODEL=/root/cv/data/models/Qwen2.5-VL-3B-Instruct
RES=/root/cv/eval_results/a800
mkdir -p "$RES"

echo "== learned re-eval @70% =="
if [ ! -f "$RES/a800_learned70v2_ocrbench/preds_summary.json" ]; then
  VZ_MODE=learned VZ_HEAD=/root/cv/models/allocator_v2.pt \
    $PY scripts/eval_ocrbench.py --model visionzip --model-dir "$MODEL" \
       --max-pixels 1048576 --dominant 0.65 --out "$RES/a800_learned70v2_ocrbench/preds.jsonl" \
    > /root/log_learned70v2.log 2>&1 || echo EVAL70_FAIL
else echo "learned70v2 done"; fi

echo "== learned re-eval @50% =="
if [ ! -f "$RES/a800_learned50v2_ocrbench/preds_summary.json" ]; then
  VZ_MODE=learned VZ_HEAD=/root/cv/models/allocator_v2.pt \
    $PY scripts/eval_ocrbench.py --model visionzip --model-dir "$MODEL" \
       --max-pixels 1048576 --dominant 0.45 --out "$RES/a800_learned50v2_ocrbench/preds.jsonl" \
    > /root/log_learned50v2.log 2>&1 || echo EVAL50_FAIL
else echo "learned50v2 done"; fi

echo "== random-50% control =="
if [ ! -f "$RES/a800_b2rand50_ocrbench/preds_summary.json" ]; then
  VZ_MODE=random VZ_SEED=1234 \
    $PY scripts/eval_ocrbench.py --model visionzip --model-dir "$MODEL" \
       --max-pixels 1048576 --dominant 0.45 --out "$RES/a800_b2rand50_ocrbench/preds.jsonl" \
    > /root/log_b2rand50.log 2>&1 || echo RAND50_FAIL
else echo "b2rand50 done"; fi

echo "== summaries =="
for d in a800_learned70v2_ocrbench a800_learned50v2_ocrbench a800_b2rand50_ocrbench; do
  [ -f "$RES/$d/preds_summary.json" ] && \
    $PY -c "import json;s=json.load(open('$RES/$d/preds_summary.json'));print('$d', s.get('final_score_of_1000'))"
done
echo "EVALS_DONE"
