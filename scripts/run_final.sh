#!/usr/bin/env bash
# Last steps of run_remaining.sh without PhoBERT (which hit repeated CUDA/cuBLAS errors on this machine):
# MAGE, hybrid fusion (+ ablation), result tables, quality. Each step retries on transient CUDA errors.
# Usage (from FinalSubmission/, env lm25):  bash scripts/run_final.sh
cd "$(dirname "$0")/.."
GEN=${GEN:-Qwen/Qwen2.5-0.5B-Instruct}
PY=${PY:-python}
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TQDM_DISABLE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

step() {
  for i in 1 2 3; do
    echo "=== $* (try $i)"
    "$PY" "$@" && return 0
    sleep 30
  done
  echo "=== GAVE UP: $*"
}

step -m src.detectors.supervised --gen_model "$GEN" --kind mage --lang en --eval_defenses none normguard
for DEF in none normguard; do
  step -m src.detectors.fusion --gen_model "$GEN" --defense $DEF
  step -m src.detectors.fusion --gen_model "$GEN" --defense $DEF --no_wm --name fusion_nowm
done
step -m src.evaluation.evaluate --gen_model "$GEN"
step -m src.evaluation.quality --gen_model "$GEN"
echo FINAL_DONE
