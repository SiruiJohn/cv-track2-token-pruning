#!/usr/bin/env bash
set -uo pipefail
cd /root/cv
PY=/root/cvtz/bin/python
export VZ_R1B=1 VZ_RECOVERY=null VZ_R1B_LAYERS=0.5 VZ_R1B_SCALE=1.0
mkdir -p eval_results/r1_e2e
$PY scripts/r1_ocr_null.py --dominant 0.45 --budget-log eval_results/r1_e2e/bud50_r1b.log --out eval_results/r1_e2e/r1b50_ocrbench/preds.jsonl && echo R1B50_OK
VZ_R1B_LAYERS=0.25 $PY scripts/r1_ocr_null.py --dominant 0.45 --budget-log eval_results/r1_e2e/bud50_r1b25.log --out eval_results/r1_e2e/r1b25_ocrbench/preds.jsonl && echo R1B25_OK
VZ_R1B_LAYERS=0.5 $PY scripts/r1_ocr_null.py --dominant 0.65 --budget-log eval_results/r1_e2e/bud70_r1b.log --out eval_results/r1_e2e/r1b70_ocrbench/preds.jsonl && echo R1B70_OK
echo R1B_DONE
