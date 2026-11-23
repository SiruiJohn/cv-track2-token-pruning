#!/usr/bin/env bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1
/root/cvtz/bin/hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir /root/cv/data/models/Qwen2.5-VL-3B-Instruct && echo MODEL_OK
echo DL2_DONE
