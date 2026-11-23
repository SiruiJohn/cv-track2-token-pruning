#!/usr/bin/env bash
set -uo pipefail
export HF_ENDPOINT=https://hf-mirror.com  # Smart-Train streaming at runtime
cd /root/cv
PY=/root/cvtz/bin/python
mkdir -p eval_results/r1_probe
$PY scripts/r1_probe.py --max-keep 5 --n-stream 10 --out eval_results/r1_probe/sanity.jsonl && echo SANITY_OK
$PY scripts/r1_probe.py --max-keep 30 --n-stream 60 --out eval_results/r1_probe/probe30.jsonl && echo PROBE30_OK
echo R1RUN_DONE
