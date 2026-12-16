# LM25 — Methods for Detecting Generated Text from Large Language Models

Final project, NLP course. Members: Nguyễn Đăng Khoa (23125084), Nguyễn Hữu Quốc Thắng (22125091).
Main reference: Uchendu (2026), *Synthetic Text Detection in the Age of LLMs: Watermark vs. Automatic Detection*, ACL Industry Track.

Report: `report/main.pdf`. The git repo leaves out the large regenerable artifacts `data/attacked/` and
`outputs/scores/` (and `third_party/`); they are shared via Google Drive or rebuilt with the pipeline below.

## Folder structure

```
FinalSubmission/
├── configs/              experiment configs
├── data/
│   ├── raw/              original human-written data (Vietnamese + English subsets)
│   ├── processed/        cleaned prompts + human texts with train/dev/test split
│   ├── generated/        LLM outputs (plain + watermarked), jsonl
│   └── attacked/         obfuscated versions (homoglyph, misspelling, paraphrase, diacritic removal)
├── src/
│   ├── utils.py          paths, seeding, jsonl I/O, MarkLLM loader
│   ├── data/             data collection & preprocessing
│   ├── generation/       text generation with/without watermark
│   ├── attacks/          obfuscation attacks
│   ├── detectors/        watermark z-test, Binoculars, TF-IDF+LR, PhoBERT classifier
│   └── evaluation/       metrics (Acc, F1, AUROC, TPR@1%FPR, BERTScore, PPL)
├── scripts/              runnable entry points (check_env.py, ...)
├── notebooks/            analysis & figures
├── outputs/              figures/, tables/, logs/, checkpoints/
├── report/               ACL short paper (LaTeX + PDF)
├── slides/               seminar slides
└── third_party/MarkLLM   watermark toolkit (git clone, not modified)
```

## Setup

```bash
conda create -n lm25 python=3.11 -y
conda activate lm25
pip install -r requirements.txt
git clone --depth 1 https://github.com/THU-BPM/MarkLLM.git third_party/MarkLLM
python scripts/check_env.py          # versions, GPU, KGW/Unbiased watermark round-trip
```

Tested on Windows 11, RTX 4050 Laptop (6 GB), CUDA 12.8 wheels, Python 3.11.

Notes:
- `transformers` is pinned below 5.x for MarkLLM compatibility.
- MarkLLM's UPV needs trained generator/detector networks (`watermark/upv/model/*.pt`), which are not shipped with the repo.

## Phase 1 — data

```bash
python -m src.data.prepare_data      # writes data/processed/*.jsonl and outputs/tables/data_stats.csv
```

| File | Rows | Content |
|---|---|---|
| vi_short / vi_long | 1000 / 1000 | vietnews prompts (from title) + human abstract (~34 words) / article (~200 words) |
| en_short / en_long | 500 / 500 | motivational quotes (~19 words) / stories (~208 words) |
| ood_sailor / ood_gemma / ood_iccies | 2000 / 1999 / 1000 | external Vietnamese human vs Sailor2-8B / Gemma-3-12B / unknown-LLM texts (test only) |

Splits are 70/15/15 by source article, so the short and long prompts of one article share a split.

## Full pipeline (phases 2–6)

```bash
bash scripts/run_pipeline.sh Qwen/Qwen2.5-0.5B-Instruct     # every step caches and resumes
```

| Step | Module | Output |
|---|---|---|
| Generation (plain + KGW/Unbiased/EWD/SWEET), batched | `src.generation.generate` | `data/generated/<gen>/<ds>.jsonl` |
| Paraphrase attack (LLM) | `src.attacks.paraphrase` | `data/attacked/<gen>/paraphrase_<ds>.jsonl` |
| Rule attacks (homoglyph, zero-width, misspelling, diacritic removal) + unified pool | `src.attacks.pool` | `data/attacked/<gen>/<ds>.jsonl` |
| NormGuard defense | `src.defenses.apply` | `data/attacked/<gen>/<ds>__normguard.jsonl` |
| Watermark detectors | `src.detectors.watermark_scores` | `outputs/scores/<gen>/<ds>__wm_<ALGO>__<defense>.jsonl` |
| Zero-shot (log-lik, log-rank, entropy, Fast-DetectGPT, Binoculars) | `src.detectors.zeroshot` | `..__zs_<metric>_<observer>__..` |
| Supervised (TF-IDF+LR, XLM-R, PhoBERT; clean vs attack-aware) + MAGE | `src.detectors.supervised` | `..__sup_<model>_<mode>__..` |
| Hybrid fusion detector | `src.detectors.fusion` | `..__fusion__..` |
| Metrics (Acc per class, F1, AUROC, TPR@1%FPR) | `src.evaluation.evaluate` | `outputs/tables/results_<gen>.csv` |
| Text quality (RQ1) | `src.evaluation.quality` | `outputs/tables/quality_<gen>.csv` |

Implementation notes:
- MarkLLM's Unbiased watermark draws its secret key from Python's global `random` state on every load, so a
  separately loaded detector never matches the generator. `src/utils.py::load_watermark` derives the key from
  the config's `key` field instead.
- KGW, EWD and SWEET share the same hash key and green lists (EWD differs only at detection; SWEET only
  watermarks high-entropy steps).

## v2 run on Colab (Dec 2026)

`notebooks/lm25_v2_colab.ipynb` + `scripts/run_v2.sh <generator>` rerun the pipeline with:

| Change | Why | Where |
|---|---|---|
| Generators Qwen2.5-0.5B/1.5B/3B/7B-Instruct | model-size axis as in the paper (1.5B to 72B) | notebook, `src/evaluation/size_axis.py` |
| Long texts ~500 words (cap 600; human texts >= 400 words) | the paper's long texts are > 450 words; v1 was ~200 | `configs/generation.json`, `prepare_data.py` |
| Zero-shot pair Gemma-2-2B / -it (primary), Qwen2.5-0.5B pair kept as same-family reference | v1 scored with the generator itself (white-box) | `src/utils.py::ZS_PAIRS`, `zeroshot.py --pair` |
| `fusion_loao`: fusion trained without the attack it is tested on, with the clean-trained XLM-R feature | v1 fusion saw every test attack in its dev training | `fusion.py --holdout_attack` |
| OOD scores per generator (`outputs/scores/ood_<gen>/`) | v1 shared one folder, so a 2nd generator reused the 1st one's OOD scores | `utils.ood_tag` |
| NormGuard restores diacritics in 128-word windows | the tagger stops at 512 sub-words, so the end of a long text stayed unaccented | `normguard.py` |
| Paraphraser Qwen2.5-7B-Instruct, no 220-word / 512-token cap; zero-shot and perplexity read 1024 tokens | long texts were cut | `paraphrase.py`, `zeroshot.py`, `quality.py` |

`LM25_DATA` / `LM25_OUTPUTS` move data and outputs (the notebook puts them on Google Drive). The v1 results
(0.5B, ~200-word long texts) stay as committed; v2 regenerates everything into the new folders.
Known caveats: the OOD sets stay ~200 words, so OOD thresholds/fusion transferred from the ~500-word vi_long
are length-shifted (report AUROC); the primary zero-shot pair is a Gemma model and `ood_gemma` was written by
Gemma-3-12B, so Binoculars has a family advantage on that one set.
