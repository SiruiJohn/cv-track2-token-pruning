#!/usr/bin/env bash
# Method A sweep: fused alpha in {0.5,1,2} + pure-relevance, 300 stratified
# samples each; then full 1000 run of the best config (winning criterion:
# highest subset score; ties -> smaller alpha, i.e. closer to attention prior).
set -uo pipefail
export HF_HOME=F:/project/CV/data/hf_cache
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/siruiJohn/anaconda3/envs/cvtz/python.exe
cd "F:/project/CV"

run_one () {  # tag mode alpha
  VZ_MODE="$2" VZ_ALPHA="$3" "$PY" scripts/eval_ocrbench.py --model visionzip \
    --dominant 0.65 --contextual 0.05 --subsample 300 \
    --out "eval_results/methodA_$1/preds.jsonl" > "/f/project/CV/data/logs/methodA_$1.log" 2>&1
  echo "$1 EXIT: $?"
}

run_one a05 fused 0.5
run_one a10 fused 1.0
run_one a20 fused 2.0
run_one rel  rel   1.0

BEST=$("$PY" - <<'EOF'
import json
cands = {"a05": 0.5, "a10": 1.0, "a20": 2.0, "rel": 99.0}
best_tag, best_score = None, -1
for tag, alpha in cands.items():
    try:
        s = json.load(open(rf"eval_results/methodA_{tag}/preds_summary.json", encoding="utf-8"))
        print(f"# {tag} alpha={alpha} score={s['final_score_of_1000']}")
        if s["final_score_of_1000"] > best_score or (s["final_score_of_1000"] == best_score and alpha < cands[best_tag]):
            best_tag, best_score = tag, s["final_score_of_1000"]
    except FileNotFoundError:
        print(f"# {tag} MISSING")
print(best_tag)
EOF
)
echo "BEST SUBSET CONFIG: $BEST"

case "$BEST" in
  a05) MODE=fused; ALPHA=0.5 ;;
  a10) MODE=fused; ALPHA=1.0 ;;
  a20) MODE=fused; ALPHA=2.0 ;;
  rel) MODE=rel;   ALPHA=1.0 ;;
  *)   echo "no valid config; skipping full run"; exit 0 ;;
esac
VZ_MODE="$MODE" VZ_ALPHA="$ALPHA" "$PY" scripts/eval_ocrbench.py --model visionzip \
  --dominant 0.65 --contextual 0.05 \
  --out "eval_results/methodA_${BEST}_full/preds.jsonl"
echo "FULL EXIT: $?"
