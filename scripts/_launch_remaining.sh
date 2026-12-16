#!/usr/bin/env bash
cd /c/NLP/FinalProject/FinalSubmission
export PY=/c/Users/KhoaBlue/miniconda3/envs/lm25/python.exe
export PATH=/c/Users/KhoaBlue/miniconda3/envs/lm25:/c/Users/KhoaBlue/miniconda3/envs/lm25/Library/bin:/c/Users/KhoaBlue/miniconda3/envs/lm25/Scripts:$PATH
for i in 1 2 3 4 5; do
  bash scripts/run_remaining.sh && break
  echo "=== attempt $i failed, retrying in 30s ==="; sleep 30
done
