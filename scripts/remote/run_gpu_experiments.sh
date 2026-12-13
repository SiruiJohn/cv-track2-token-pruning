#!/usr/bin/env bash
# Deployment-state fixed-threshold P1. No training.
# Frozen cutoffs: -0.725853 and 1.212287. Each sample computes routing
# features, then the loop switches VZ_DOMINANT (tier 100 sets VZ_PASSTHROUGH=1).
#
# Do not launch until `nvidia-smi -L` works AND the model shards are in place.
# This script exits immediately otherwise. It does not wait for a GPU.
#
#   cd /root/cv && setsid nohup bash scripts/remote/run_gpu_experiments.sh \
#     > /root/log_p1_deploy.log 2>&1 < /dev/null &
#
# Optional, only if the core suite has finished and time remains:
#   P1_EXTRA_SEED=1 bash scripts/remote/run_gpu_experiments.sh
# That adds OCRBench random-50 and random-70 with VZ_SEED=2026.
set -uo pipefail
export PATH=/root/miniconda3/envs/cvtz/bin:$PATH
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export VZ_CODE_DIR=/root/cv/third_party/VisionZip
export VZ_MODE=attn
unset VZ_PASSTHROUGH
cd /root/cv
PY=/root/miniconda3/envs/cvtz/bin/python
MODEL=/root/cv/data/models/Qwen2.5-VL-3B-Instruct
HEAD=/root/cv/models/budget_head.pt
RES=/root/cv/eval_results/p1_deploy
MP=1048576
mkdir -p "$RES"

echo "== step 0: gpu and assets =="
nvidia-smi -L || { echo NO_GPU; exit 1; }
for f in config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  [ -s "$MODEL/$f" ] || { echo "MODEL_INCOMPLETE $f"; exit 1; }
done
[ -s "$HEAD" ] || { echo HEAD_MISSING; exit 1; }
[ -f "$VZ_CODE_DIR/qwen2_5vl_visionzip.py" ] || { echo VZ_CODE_MISSING; exit 1; }
if [ -d /root/cv/data/datasets/OCRBench/data ] \
   && [ -d /root/cv/data/datasets/MME/data ] \
   && [ -d /root/cv/data/datasets/ChartQA/data ]; then
  export BENCH_DATA_DIR=/root/cv/data/datasets
  echo "datasets: $BENCH_DATA_DIR"
else
  unset BENCH_DATA_DIR
  echo "datasets: HF cache (HF_DATASETS_OFFLINE=$HF_DATASETS_OFFLINE)"
fi
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
$PY scripts/eval_bench.py --check-routes || echo "ROUTE_CHECK_FAIL"

run() {
  local name="$1"
  shift
  local out="$RES/$name/preds.jsonl"
  if [ -f "${out%.jsonl}_summary.json" ]; then
    echo "skip $name (summary exists)"
    return 0
  fi
  mkdir -p "$RES/$name"
  echo "== $name =="
  # shellcheck disable=SC2068
  $PY scripts/eval_bench.py "$@" --max-pixels "$MP" --model-dir "$MODEL" --head "$HEAD" --out "$out" \
    > "/root/log_p1_${name}.log" 2>&1 || echo "${name}_FAIL"
  tail -n 3 "/root/log_p1_${name}.log" || true
}

# Generation pixel floor matches the logs the offline replay was built from.
# OCRBench harness: 262144. ChartQA and MME harness: 3136.
# Routing features stay at 262144 inside --route p1, regardless of this floor.
echo "== routed P1 =="
run ocrbench_p1 --task ocrbench --model visionzip --route p1 --min-pixels 262144
run chartqa_p1  --task chartqa  --model visionzip --route p1 --min-pixels 3136
run mme_p1      --task mme      --model visionzip --route p1 --min-pixels 3136

echo "== fixed VisionZip-70, same pixel cap =="
run ocrbench_vz70 --task ocrbench --model visionzip --dominant 0.65 --contextual 0.05 --min-pixels 262144
run chartqa_vz70  --task chartqa  --model visionzip --dominant 0.65 --contextual 0.05 --min-pixels 3136
run mme_vz70      --task mme      --model visionzip --dominant 0.65 --contextual 0.05 --min-pixels 3136

echo "== Resize-70, same pixel cap =="
run ocrbench_resize70 --task ocrbench --model vanilla --resize-ratio 0.7 --min-pixels 262144
run chartqa_resize70  --task chartqa  --model vanilla --resize-ratio 0.7 --min-pixels 3136
run mme_resize70      --task mme      --model vanilla --resize-ratio 0.7 --min-pixels 3136

echo "== OCRBench fixed VisionZip-50 =="
run ocrbench_vz50 --task ocrbench --model visionzip --dominant 0.45 --contextual 0.05 --min-pixels 262144

if [ "${P1_EXTRA_SEED:-0}" = "1" ]; then
  echo "== optional OCRBench random seed 2026 (50 and 70) =="
  export VZ_MODE=random VZ_SEED=2026
  run ocrbench_rand70_seed2026 --task ocrbench --model visionzip --dominant 0.65 --contextual 0.05 --min-pixels 262144
  run ocrbench_rand50_seed2026 --task ocrbench --model visionzip --dominant 0.45 --contextual 0.05 --min-pixels 262144
  unset VZ_MODE VZ_SEED
fi

echo "== table =="
$PY - << 'PY'
import json, os
res = "/root/cv/eval_results/p1_deploy"
rows = [
    "ocrbench_p1", "chartqa_p1", "mme_p1",
    "ocrbench_vz70", "chartqa_vz70", "mme_vz70",
    "ocrbench_resize70", "chartqa_resize70", "mme_resize70",
    "ocrbench_vz50",
]
if os.environ.get("P1_EXTRA_SEED") == "1":
    rows += ["ocrbench_rand70_seed2026", "ocrbench_rand50_seed2026"]
for name in rows:
    path = os.path.join(res, name, "preds_summary.json")
    if not os.path.isfile(path):
        print(f"{name}\tMISSING")
        continue
    s = json.load(open(path, encoding="utf-8"))
    score = s.get("final_score_of_1000", s.get("relaxed_overall_pct", s.get("correct_items", s.get("mme_total"))))
    print(f"{name}\tscore={score}\ttiers={s.get('tier_counts')}\ttokens={s.get('estimated_total_tokens')}"
          f"\tlat={s.get('latency_s', {}).get('mean')}\tpeak={s.get('peak_gib')}"
          f"\troute_frac={s.get('route_latency_fraction')}")
PY
echo "P1_DEPLOY_DONE"
