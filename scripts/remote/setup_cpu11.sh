#!/usr/bin/env bash
# Rebootstrap on a fresh rented VM (CPU mode): miniconda + cvtz env.
# Prefer CN mirrors (Tsinghua PyPI). torch 2.6.0 cu124 wheel from that index
# works with driver 595 once a GPU is attached later.
set -euxo pipefail
cd /root

PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if [ ! -d /root/miniconda3 ]; then
  bash /root/Miniconda3-latest-Linux-x86_64.sh -b -p /root/miniconda3
fi
export PATH=/root/miniconda3/bin:$PATH
conda init bash >/dev/null 2>&1 || true
# Fresh Miniconda installs require accepting Anaconda channel ToS before create.
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true

if ! conda env list | grep -q "^cvtz "; then
  conda create -y -n cvtz python=3.11
fi
PY=/root/miniconda3/envs/cvtz/bin/python
$PY -m pip install -q -U pip -i "$PIP_INDEX"
printf 'torch==2.6.0\ntorchvision==0.21.0\ntransformers==4.49.0\n' > /root/constraints.txt
$PY -m pip install -q torch==2.6.0 torchvision==0.21.0 -i "$PIP_INDEX"
$PY -m pip install -q -c /root/constraints.txt transformers==4.49.0 accelerate \
  "huggingface_hub[cli]" datasets pyarrow pandas pillow sentencepiece \
  qwen-vl-utils decord matplotlib scipy -i "$PIP_INDEX"
# lmms-eval last, with constraints so it cannot upgrade the pinned stack
$PY -m pip install -q -c /root/constraints.txt lmms-eval -i "$PIP_INDEX" || echo "LMMS_INSTALL_NONZERO"
$PY - <<'EOF'
import torch, transformers, datasets
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
print("transformers", transformers.__version__, "datasets", datasets.__version__)
EOF
mkdir -p /root/cv/data/models /root/cv/data/datasets
echo "SETUP DONE"
