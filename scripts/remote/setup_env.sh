#!/usr/bin/env bash
# A800 environment setup: miniconda + cvtz env + torch cu124 + deps.
# Driver 550.127 -> CUDA 12.4 runtime max, so cu124 wheels (not cu128).
set -euxo pipefail
cd /root

if [ ! -d /root/miniconda3 ]; then
  bash /root/Miniconda3-py312_24.9.2-0-Linux-x86_64.sh -b -p /root/miniconda3
fi
export PATH=/root/miniconda3/bin:$PATH
conda init bash >/dev/null 2>&1 || true

if ! conda env list | grep -q "^cvtz "; then
  conda create -y -n cvtz python=3.11
fi
PY=/root/miniconda3/envs/cvtz/bin/python
$PY -m pip install -q -U pip
$PY -m pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$PY -m pip install -q transformers==4.49.0 accelerate "huggingface_hub[cli]" hf_transfer
$PY -m pip install -q qwen-vl-utils decord sentencepiece
# lmms-eval pulls many deps; keep the same stack as local for reproducibility
$PY -m pip install -q lmms-eval || echo "LMMS_INSTALL_NONZERO"
$PY - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))
print("transformers", transformers.__version__)
EOF
echo "SETUP DONE"
