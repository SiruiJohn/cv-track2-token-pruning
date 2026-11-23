#!/usr/bin/env bash
# Rebootstrap on a fresh rented VM (CPU mode): miniconda + cvtz env.
# torch 2.6.0 from PyPI (cu124 build; works with driver 595 when GPU assigned).
set -euxo pipefail
cd /root

if [ ! -d /root/miniconda3 ]; then
  bash /root/Miniconda3-latest-Linux-x86_64.sh -b -p /root/miniconda3
fi
export PATH=/root/miniconda3/bin:$PATH
conda init bash >/dev/null 2>&1 || true

if ! conda env list | grep -q "^cvtz "; then
  conda create -y -n cvtz python=3.11
fi
PY=/root/miniconda3/envs/cvtz/bin/python
$PY -m pip install -q -U pip
printf 'torch==2.6.0\ntorchvision==0.21.0\ntransformers==4.49.0\n' > /root/constraints.txt
$PY -m pip install -q torch==2.6.0 torchvision==0.21.0
$PY -m pip install -q -c /root/constraints.txt transformers==4.49.0 accelerate \
  "huggingface_hub[cli]" datasets pyarrow pandas pillow sentencepiece \
  qwen-vl-utils decord matplotlib scipy
# lmms-eval last, with constraints so it cannot upgrade the pinned stack
$PY -m pip install -q -c /root/constraints.txt lmms-eval || echo "LMMS_INSTALL_NONZERO"
$PY - <<'EOF'
import torch, transformers, datasets
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
print("transformers", transformers.__version__, "datasets", datasets.__version__)
EOF
mkdir -p /root/cv/data/models /root/cv/data/datasets
echo "SETUP DONE"
