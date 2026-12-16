#!/usr/bin/env bash
# Full experiment pipeline for one generator model. Every step caches its outputs and can be resumed.
# Usage: bash scripts/run_pipeline.sh Qwen/Qwen2.5-0.5B-Instruct
set -euo pipefail
GEN=${1:-Qwen/Qwen2.5-0.5B-Instruct}
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TQDM_DISABLE=1
PY=${PY:-python}

# Phase 1-2: data + generation
$PY -m src.data.prepare_data
$PY -m src.generation.generate --model "$GEN" --batch_size 48

# Phase 3: attacks (paraphrase needs a GPU LLM; rule-based ones are instant)
$PY -m src.attacks.paraphrase --gen_model "$GEN" --paraphraser Qwen/Qwen2.5-1.5B-Instruct
$PY -m src.attacks.pool --gen_model "$GEN"

# Phase 5 (defense): NormGuard-normalised copies of every text
$PY -m src.defenses.apply --gen_model "$GEN"

# Phase 4: detectors, with and without NormGuard
for DEF in none normguard; do
  $PY -m src.detectors.watermark_scores --gen_model "$GEN" --defense $DEF
  $PY -m src.detectors.zeroshot --gen_model "$GEN" --defense $DEF
done
$PY -m src.detectors.zeroshot --gen_model "$GEN" --ood
for LANG in vi en; do
  for MODE in clean aug; do
    $PY -m src.detectors.supervised --gen_model "$GEN" --kind tfidf --lang $LANG --train_mode $MODE --eval_defenses none normguard
    $PY -m src.detectors.supervised --gen_model "$GEN" --kind transformer --model xlm-roberta-base --lang $LANG --train_mode $MODE --eval_defenses none normguard
  done
done
for MODE in clean aug; do
  $PY -m src.detectors.supervised --gen_model "$GEN" --kind transformer --model vinai/phobert-base-v2 --lang vi --train_mode $MODE --eval_defenses none normguard
done
$PY -m src.detectors.supervised --gen_model "$GEN" --kind mage --lang en --eval_defenses none normguard

# Proposed hybrid detector (+ ablations)
for DEF in none normguard; do
  $PY -m src.detectors.fusion --gen_model "$GEN" --defense $DEF
  $PY -m src.detectors.fusion --gen_model "$GEN" --defense $DEF --no_wm --name fusion_nowm
done

# Phase 6: evaluation + quality (RQ1)
$PY -m src.evaluation.evaluate --gen_model "$GEN"
$PY -m src.evaluation.quality --gen_model "$GEN"
