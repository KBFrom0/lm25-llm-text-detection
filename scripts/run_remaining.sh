#!/usr/bin/env bash
# Everything still to run after the 2026-12-15 stop (generation, paraphrase, pools, NormGuard texts,
# zero-shot [none], KGW/EWD [none] and TF-IDF are done). Every step resumes from cached scores,
# so this script can be interrupted and re-run at any time.
#
# Usage (from FinalSubmission/, env lm25 active):  bash scripts/run_remaining.sh
set -euo pipefail
GEN=${GEN:-Qwen/Qwen2.5-0.5B-Instruct}
PY=${PY:-python}
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TQDM_DISABLE=1

# 1) remaining watermark / zero-shot scores (SWEET + Unbiased, then everything under NormGuard, then OOD)
HF_HUB_OFFLINE=1 bash scripts/run_scoring.sh

# 2) supervised transformers (need a download the first time, so not offline)
for LANG in vi en; do
  for MODE in clean aug; do
    $PY -m src.detectors.supervised --gen_model "$GEN" --kind transformer --model xlm-roberta-base \
        --lang $LANG --train_mode $MODE --eval_defenses none normguard
  done
done
for MODE in clean aug; do
  $PY -m src.detectors.supervised --gen_model "$GEN" --kind transformer --model vinai/phobert-base-v2 \
      --lang vi --train_mode $MODE --eval_defenses none normguard
done
$PY -m src.detectors.supervised --gen_model "$GEN" --kind mage --lang en --eval_defenses none normguard

# 3) proposed hybrid detector + ablation (no watermark feature)
for DEF in none normguard; do
  $PY -m src.detectors.fusion --gen_model "$GEN" --defense $DEF
  $PY -m src.detectors.fusion --gen_model "$GEN" --defense $DEF --no_wm --name fusion_nowm
done

# 4) tables
$PY -m src.evaluation.evaluate --gen_model "$GEN"
$PY -m src.evaluation.quality --gen_model "$GEN"
echo ALL_DONE
