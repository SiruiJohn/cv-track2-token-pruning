#!/usr/bin/env bash
# Wait for cvtz env, then pull model + benchmark datasets from hf.co directly.
set -euxo pipefail
export HF_HUB_DISABLE_XET=1
PY=/root/miniconda3/envs/cvtz/bin/python
while [ ! -x "$PY" ]; do sleep 20; done
while ! $PY -c "import huggingface_hub" 2>/dev/null; do sleep 20; done

$PY - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct",
                  local_dir="/root/cv/data/models/Qwen2.5-VL-3B-Instruct")
print("MODEL DONE")
EOF

$PY - <<'EOF'
from datasets import load_dataset
for repo in ("echo840/OCRBench", "lmms-lab-encoder/MME", "lmms-lab-encoder/ChartQA"):
    ds = load_dataset(repo, split="test")
    print(repo, len(ds))
print("WARM CACHE DONE")
EOF
echo "DOWNLOADS DONE"
