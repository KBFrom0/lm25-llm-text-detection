#!/usr/bin/env bash
# Resumable scoring chain (zero-shot + watermark detectors, without and with NormGuard).
set -euo pipefail
GEN=${GEN:-Qwen/Qwen2.5-0.5B-Instruct}
PY=${PY:-python}
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TQDM_DISABLE=1 HF_HUB_OFFLINE=1
for DEF in none normguard; do
  $PY -m src.detectors.zeroshot --gen_model "$GEN" --defense $DEF
  for A in KGW EWD SWEET Unbiased; do
    $PY -m src.detectors.watermark_scores --gen_model "$GEN" --algos $A --defense $DEF
  done
done
$PY -m src.detectors.zeroshot --gen_model "$GEN" --ood
$PY -m src.detectors.zeroshot --gen_model "$GEN" --ood --defense normguard
echo SCORING_DONE
