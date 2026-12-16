# Progress log (updated 2026-12-15, evening session)

## Session 3 (2026-12-16 ~05:00-06:00) — ALL EXPERIMENTS DONE, REPORT COMPILED
- RQ1 quality: `outputs/tables/quality_<gen>.csv` (quality.py now resumable per dataset in
  `outputs/tables/quality_parts/`; perplexity batch 8 -> 2, fp32 logits over 152k vocab spilled VRAM and hung en_long).
- PhoBERT clean + aug done (bf16 works again after reboot; `--fp32` flag added to supervised.py as fallback).
  Finding: PhoBERT keeps AUROC .97-1.00 under diacritic removal (XLM-R .69-.86), but recall at clean threshold .54-.56.
- evaluate / examples / make_tables / figures re-run; make_tables now also writes quality.tex (formatted) and
  fusion_coefs.tex; Log-lik. dropped from clean/OOD main tables (kept in appendix), fusion_nowm dropped from OOD.
- Report: results.tex, quality_text.tex, conclusion.tex, abstract.tex, appendix_results.tex, qualitative.tex written.
  Main body = exactly 4 pages (sections 1-9), 9 pages total. data table moved to appendix; heatmap -> appendix.
- ONLY TODO: Google Drive link in report/sections/body.tex section 9 (`	bd{Google Drive link}`), then recompile:
  `cd report; pdflatex main; bibtex main; pdflatex main; pdflatex main`.

## Session 2b (2026-12-16 ~04:00) — STATUS BEFORE REBOOT
Done: all scores (zero-shot/KGW/EWD/SWEET with and without NormGuard; Unbiased without), XLM-R vi/en clean+aug,
MAGE, fusion + fusion_nowm (also scored on OOD via the vi_long model), results_<gen>.csv, results_ood_<gen>.csv,
figures (outputs/figures), qualitative_<gen>.md, LaTeX tables (report/sections/tables/).
GPU driver started failing ("CUDA error: unknown error" / CUBLAS_STATUS_INTERNAL_ERROR) after many hours -> reboot.
TODO after reboot (env lm25, from FinalSubmission/, HF_HUB_OFFLINE=1):
  1. python -m src.evaluation.quality --gen_model Qwen/Qwen2.5-0.5B-Instruct      (RQ1; failed 3x on CUDA error)
  2. PhoBERT (failed 2x with cuBLAS error in bf16 matmul; inputs verified OK on CPU) -> try again; if it fails,
     retry with autocast disabled (fp32) in supervised.run_transformer:
       python -m src.detectors.supervised --kind transformer --model vinai/phobert-base-v2 --lang vi --train_mode clean --eval_defenses none normguard
       (then --train_mode aug)
  3. python -m src.evaluation.evaluate; python -m src.evaluation.make_tables; python -m src.evaluation.figures
  4. Write report/sections/results.tex, conclusion.tex, abstract.tex; Drive link (user) in body.tex section 9.
Key findings: supervised best in-domain (~.98-1.00 AUROC under attack w/ aug), but drops OOD (XLM-R .73 Sailor);
Binoculars best OOD (.92-.97); fusion in between (OOD .83-.96). Diacritic removal: Binoculars vi_short .29 -> .70 with
NormGuard, KGW .62 -> .92, XLM-R(clean) .69 -> .98. NormGuard restoration word acc. 0.94 on human vi_short.

## Session 2 (2026-12-15 evening) — what changed
- `scripts/run_remaining.sh` relaunched detached via `scripts/_launch_remaining.sh` (log: `outputs/logs/remaining.log`,
  auto-retries 5x). Check `ls -t outputs/scores/*/` to see where it is.
- Unbiased is skipped under NormGuard (`watermark_scores.py`): ~1 s/text, KGW/EWD/SWEET cover NormGuard's effect.
- New: `src/evaluation/figures.py` (heatmap, length, diacritic-score figure), `src/evaluation/examples.py`
  (qualitative + error analysis -> `outputs/tables/qualitative_<gen>.md`), `src/evaluation/make_tables.py`
  (LaTeX tables -> `report/sections/tables/`).
- Report: `report/main.tex` (ACL style, T5 fontenc for Vietnamese), `sections/body.tex` written up to Setup;
  `results.tex`, `conclusion.tex`, `abstract.tex` still stubs -> fill after pipeline finishes. Drive link TODO.
- After ALL_DONE: `python -m src.evaluation.figures; python -m src.evaluation.examples; python -m src.evaluation.make_tables`,
  copy figures to `report/figures/`, write results, compile (`pdflatex main; bibtex main; pdflatex x2`).


## How to resume
```bash
conda activate lm25
cd C:\NLP\FinalProject\FinalSubmission
bash scripts/run_remaining.sh        # ~4 h on RTX 4050; resumable, safe to Ctrl+C and re-run
```
Run it in your own terminal (not as a Claude Code background task), so it is not stopped when RAM is low.
If HuggingFace drops connections (`ConnectionResetError 10054`), just re-run; scoring steps run offline.

## Done
| Phase | Output | Notes |
|---|---|---|
| 0 env | conda env `lm25`, torch 2.11+cu128 | `scripts/check_env.py` |
| 1 data | `data/processed/*.jsonl` | vi_short/vi_long 1000, en_short/en_long 500, OOD sailor 2000 / gemma 1999 / iccies 1000 |
| 2 generation | `data/generated/Qwen2.5-0.5B-Instruct/` | 15,000 texts (plain + KGW, Unbiased, EWD, SWEET) |
| 3 attacks | `data/attacked/Qwen2.5-0.5B-Instruct/<ds>.jsonl` | homoglyph, zero-width, misspelling, diacritic removal (vi), paraphrase (Qwen2.5-1.5B; test + 10% train) — ~84k texts |
| 5 NormGuard texts | `data/attacked/.../<ds>__normguard.jsonl`, `data/processed/ood_*__normguard.jsonl` | |
| 4 scores (no defense) | `outputs/scores/Qwen2.5-0.5B-Instruct/` | zero-shot (5 metrics) ✅, KGW ✅, EWD ✅, SWEET ~all (en_long partial) |
| 4 TF-IDF + LR | clean & attack-aware, vi & en, with/without NormGuard, + OOD | ✅ |

## Remaining (all in `scripts/run_remaining.sh`)
1. SWEET (rest) + Unbiased scores; all detectors again under NormGuard; zero-shot on OOD sets
2. XLM-R (vi, en) and PhoBERT (vi), clean vs attack-aware; MAGE (en, zero-shot)
3. Hybrid fusion detector (+ ablation without watermark feature)
4. `results_<gen>.csv`, `results_ood_<gen>.csv`, `quality_<gen>.csv`
5. Phase 7: figures, qualitative error analysis, ACL short paper (4 pages, English)
6. Optional: repeat with Qwen2.5-1.5B-Instruct (model-size axis) via `run_pipeline.sh`

## Findings so far (test split, Qwen2.5-0.5B-Instruct)
- Binoculars AUROC: 0.99 (long) vs ~0.85 (short); Fast-DetectGPT similar. Matches the paper's length effect.
- **Vietnamese diacritic removal inverts zero-shot detectors**: Binoculars AUROC drops to 0.29–0.35 (below chance).
- KGW detects 97.7% of watermarked vi_long but only 41% of vi_short; 0% after diacritic removal or paraphrase (vi_short).
- TF-IDF (vi_short): diacritic removal drops machine recall 0.86 → 0.11; attack-aware training restores 0.83.
- NormGuard recovers 100% of homoglyph / zero-width words and ~97% of words after diacritic removal.
- Watermarking raises failed / code-switched (Chinese) generations: vi_short 1.6% (plain) → 2.7–4.1% (watermarked).

## Problems found & fixed (worth mentioning in the report)
- MarkLLM Unbiased draws its secret key from global `random` at load → generator and detector never match
  (0% detection). Fixed in `src/utils.py::load_watermark` (key derived from config).
- vietnews is word-segmented ("Khởi_tố") with spaces before punctuation → would leak the label; detokenised.
- Cleaning rule deleted whole "Tiêu đề: …" lines that were the model's entire summary → fixed (`--reclean`).
- Qwen-0.5B code-switches into Chinese (2–10%) → filtered from the detection pool, rate reported for RQ1.
- Intermittent CUDA "illegal memory access" during long generation (transient) → resumable scripts.
- Zero-shot scoring OOM on attacked texts (homoglyphs explode token counts) → chunked computation, batch 2.
- Unbiased detection ~0.8 s/text → scored on test only; fusion uses KGW (same key as EWD/SWEET).
