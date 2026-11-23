#!/usr/bin/env bash
set -uo pipefail
cd /root/cv
PY=/root/cvtz/bin/python
mkdir -p eval_results/r1_e2e
mkdir -p /root/cv/data/datasets/OCRBench/data
VZ_RECOVERY=null $PY scripts/r1_ocr_null.py --dominant 0.45 --budget-log eval_results/r1_e2e/bud50.log --out eval_results/r1_e2e/null50_ocrbench/preds.jsonl && echo NULL50_OK
VZ_RECOVERY=null $PY scripts/r1_ocr_null.py --dominant 0.65 --budget-log eval_results/r1_e2e/bud70.log --out eval_results/r1_e2e/null70_ocrbench/preds.jsonl && echo NULL70_OK
echo R1E2E_DONE
