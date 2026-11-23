#!/usr/bin/env bash
# ChartQA-train gain-head data pipeline: download -> select -> 3-tier outcomes
# (dev 1000 + eval 800 rows in one parquet) -> feature extraction.
set -uo pipefail
export PATH=/root/miniconda3/envs/cvtz/bin:$PATH
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_OFFLINE=1
export VZ_CODE_DIR=/root/cv/VisionZip/code/Qwen2_5_VL
export BENCH_DATA_DIR=/root/cv/data/datasets
export MODEL_DIR=/root/cv/data/models/Qwen2.5-VL-3B-Instruct
cd /root/cv
PY=/root/miniconda3/envs/cvtz/bin/python
RES=/root/cv/eval_results/chartqa_dev
mkdir -p "$RES"

echo "== stage 1: download train shards =="
if [ ! -f /root/cv/data/chartqa_train/data/train-00002-of-00003-194c9400785577a2.parquet ]; then
  $PY scripts/remote/chartqa_train_dl.py || echo DL_FAIL
else echo "download done"; fi
ls -la /root/cv/data/chartqa_train/data/ 2>/dev/null | head

echo "== stage 2: seeded selection =="
if [ ! -f /root/cv/data/datasets/ChartQA/data/manifest.json ]; then
  $PY scripts/remote/chartqa_dev_select.py || { echo SELECT_FAIL; exit 1; }
else echo "selection done"; fi

echo "== stage 3: 3-tier outcomes =="
run_tier () {  # name model dominant-args
  local name=$1 model=$2 dom=$3
  if [ ! -f "$RES/$name/preds_summary.json" ]; then
    # eval_bench expects --model <vanilla|visionzip> plus optional dominant args
    if [ "$model" = "vanilla" ]; then
      $PY scripts/eval_bench.py --task chartqa --model vanilla \
        --model-dir "$MODEL_DIR" --min-pixels 3136 --max-pixels 1048576 \
        --out "$RES/$name/preds.jsonl" > "/root/log_cqdev_$name.log" 2>&1 || echo "${name}_FAIL"
    else
      $PY scripts/eval_bench.py --task chartqa --model visionzip $dom \
        --model-dir "$MODEL_DIR" --min-pixels 3136 --max-pixels 1048576 \
        --out "$RES/$name/preds.jsonl" > "/root/log_cqdev_$name.log" 2>&1 || echo "${name}_FAIL"
    fi
  else echo "$name done"; fi
}
run_tier vanilla vanilla ""
run_tier vz70 visionzip "--dominant 0.65 --contextual 0.05"
run_tier vz50 visionzip "--dominant 0.45 --contextual 0.05"

echo "== stage 4: feature extraction =="
if [ ! -f /root/cv/features/chartqa_dev.jsonl ]; then
  $PY scripts/extract_features.py --dataset chartqa \
    --out /root/cv/features/chartqa_dev > /root/log_cqdev_feat.log 2>&1 || echo FEAT_FAIL
else echo "features done"; fi

echo "== summaries =="
for d in vanilla vz70 vz50; do
  [ -f "$RES/$d/preds_summary.json" ] && \
    $PY -c "import json;s=json.load(open('$RES/$d/preds_summary.json'));print('$d', s.get('relaxed_overall_pct'), 'n=', s.get('n'))"
done
ls -la /root/cv/features/chartqa_dev.* 2>/dev/null
echo "CQDEV_DONE"
