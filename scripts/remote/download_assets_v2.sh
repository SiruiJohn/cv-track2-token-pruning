#!/usr/bin/env bash
# Resilient downloads: retry loops with resume (hub resumes .incomplete files).
set -uo pipefail
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=30
PY=/root/miniconda3/envs/cvtz/bin/python
while [ ! -x "$PY" ]; do sleep 20; done

model_dl() {
  for attempt in $(seq 1 40); do
    echo "== model attempt $attempt =="
    $PY - <<'EOF' && { echo MODEL DONE; return 0; }
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct",
                  local_dir="/root/cv/data/models/Qwen2.5-VL-3B-Instruct",
                  max_workers=2)
EOF
    echo "retry in 30s"; sleep 30
  done
  return 1
}

warm_dl() {
  for attempt in $(seq 1 40); do
    echo "== warm attempt $attempt =="
    $PY - <<'EOF' && { echo WARM CACHE DONE; return 0; }
from datasets import load_dataset
for repo in ("echo840/OCRBench", "lmms-lab-encoder/MME", "lmms-lab-encoder/ChartQA"):
    ds = load_dataset(repo, split="test")
    print(repo, len(ds))
EOF
    echo "retry in 30s"; sleep 30
  done
  return 1
}

model_dl && warm_dl && echo "DOWNLOADS DONE" || echo "DOWNLOADS FAILED"
