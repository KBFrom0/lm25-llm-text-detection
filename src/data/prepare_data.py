"""Phase 1: download HuggingFace datasets, clean them, build prompts and train/dev/test splits.

Outputs (data/processed/):
  vi_short.jsonl, vi_long.jsonl, en_short.jsonl, en_long.jsonl
      one row per prompt: {id, lang, task, source, prompt, human_text, split}
  ood_sailor.jsonl, ood_gemma.jsonl, ood_iccies.jsonl
      external test sets: {id, lang, source, text, label, generator}
and outputs/tables/data_stats.csv

Usage:  python -m src.data.prepare_data [--n_vi 1000] [--n_en 500] [--n_ood 1000]
"""

import argparse
import random
import re
import unicodedata

import pandas as pd
from datasets import load_dataset

from src.utils import CONFIG, DATA, OUTPUTS, set_seed, write_jsonl

SEED = 42
SPLITS = (("train", 0.70), ("dev", 0.15), ("test", 0.15))

VI_SHORT_PROMPT = (
    "Hãy viết một đoạn tóm tắt ngắn (1-2 câu) cho bài báo tiếng Việt có tiêu đề sau.\n"
    "Tiêu đề: {title}"
)
VI_LONG_PROMPT = (
    "Hãy viết một bài báo tiếng Việt khoảng {words} từ với tiêu đề sau. "
    "Chỉ viết nội dung bài báo.\nTiêu đề: {title}"
)
# long texts follow Uchendu (2026): > 450 words (configs/generation.json)
LONG_TARGET = CONFIG["long_text"]["target_words"]
LONG_MIN = CONFIG["long_text"]["min_human_words"]
LONG_MAX = CONFIG["max_words"]
EN_LONG_SUFFIX = " Write the story in about {words} words."
OOD_MAX = CONFIG[
    "ood_max_words"
]  # external sets are ~200-word news; kept at their natural length


# ---------------------------------------------------------------- cleaning
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200b", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def detokenize_vietnews(text: str) -> str:
    """vietnews is word-segmented ("Khởi_tố") and has spaces before punctuation."""
    text = text.replace("_", " ")
    text = re.sub(r"\s+([,.;:!?%)\]}”])", r"\1", text)
    text = re.sub(r"([(\[{“])\s+", r"\1", text)
    return clean_text(text)


def truncate_words(text: str, max_words: int) -> str:
    """Cut at the last sentence end within max_words (fallback: hard cut)."""
    words = text.split()
    if len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > len(cut) // 2 else cut


def strip_quotes(text: str) -> str:
    return text.strip().strip('“”"').strip()


def n_words(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------- splitting
def assign_splits(rows, seed=SEED):
    rng = random.Random(seed)
    rng.shuffle(rows)
    n = len(rows)
    bounds, acc = [], 0.0
    for name, frac in SPLITS:
        acc += frac
        bounds.append((name, round(acc * n)))
    start = 0
    for name, end in bounds:
        for r in rows[start:end]:
            r["split"] = name
        start = end
    return rows


# ---------------------------------------------------------------- builders
def build_vietnews(n):
    ds = load_dataset("harouzie/vietnews", split="test")
    ds = ds.shuffle(seed=SEED)
    short_rows, long_rows = [], []
    for ex in ds:
        title = detokenize_vietnews(ex["title"])
        abstract = detokenize_vietnews(ex["abstract"])
        article = detokenize_vietnews(ex["article"])
        # keep articles long enough for the long task, abstracts of normal length
        if not (
            15 <= n_words(abstract) <= 80
            and n_words(article) >= LONG_MIN
            and 4 <= n_words(title) <= 30
        ):
            continue
        gid = f"vinews-{ex['guid']}"
        short_rows.append(
            dict(
                id=f"{gid}-s",
                group=gid,
                lang="vi",
                task="short",
                source="harouzie/vietnews",
                title=title,
                prompt=VI_SHORT_PROMPT.format(title=title),
                human_text=abstract,
            )
        )
        long_rows.append(
            dict(
                id=f"{gid}-l",
                group=gid,
                lang="vi",
                task="long",
                source="harouzie/vietnews",
                title=title,
                prompt=VI_LONG_PROMPT.format(title=title, words=LONG_TARGET),
                human_text=truncate_words(article, LONG_MAX),
            )
        )
        if len(short_rows) >= n:
            break
    # split by article so short/long of the same article stay in the same split
    assign_group_splits(short_rows + long_rows)
    return short_rows, long_rows


def assign_group_splits(rows):
    groups = [{"group": g} for g in sorted({r["group"] for r in rows})]
    split_of = {g["group"]: g["split"] for g in assign_splits(groups)}
    for r in rows:
        r["split"] = split_of[r["group"]]
    return rows


def build_quotes(n):
    ds = load_dataset(
        "asuender/motivational-quotes", "quotes_extended", split="train"
    ).shuffle(seed=SEED)
    rows, seen = [], set()
    for i, ex in enumerate(ds):
        quote = clean_text(strip_quotes(ex["quote"]))
        prompt = clean_text(ex["prompt"]).rstrip(":")
        if not (5 <= n_words(quote) <= 100) or quote in seen:
            continue
        seen.add(quote)
        rows.append(
            dict(
                id=f"quote-{i}",
                group=f"quote-{i}",
                lang="en",
                task="short",
                source="asuender/motivational-quotes",
                prompt=prompt,
                human_text=quote,
            )
        )
        if len(rows) >= n:
            break
    return assign_group_splits(rows)


def build_stories(n):
    ds = load_dataset(
        "Dans-DiscountModels/RUCAIBox-Story-Generation-Alpaca", split="train"
    ).shuffle(seed=SEED)
    rows = []
    for i, ex in enumerate(ds):
        story = clean_text(ex["output"])
        if n_words(story) < LONG_MIN:
            continue
        prompt = clean_text(
            ex["instruction"] + (" " + ex["input"] if ex["input"] else "")
        )
        # The dataset's instructions give no length; without one, Qwen stops at ~250-330 words while the human
        # stories are 400-600, so length alone would separate the classes. Ask for the same target as vi_long.
        prompt += EN_LONG_SUFFIX.format(words=LONG_TARGET)
        rows.append(
            dict(
                id=f"story-{i}",
                group=f"story-{i}",
                lang="en",
                task="long",
                source="RUCAIBox-Story-Generation-Alpaca",
                prompt=prompt,
                human_text=truncate_words(story, LONG_MAX),
            )
        )
        if len(rows) >= n:
            break
    return assign_group_splits(rows)


TRIEUNH = "trieunh/vietnamese.human.ai.news.sets"
# each parquet split of this repo was generated by a different LLM (and has a different column name)
TRIEUNH_FILES = {
    "sailor": (
        "validation.parquet",
        "sail-Sailor2-8B-Chat-generated_text",
        "Sailor2-8B-Chat",
    ),
    "gemma": ("test.parquet", "google-gemma-3-12b-it-generated_text", "gemma-3-12b-it"),
}


def build_ood_trieunh(which, n):
    fname, col, gen_name = TRIEUNH_FILES[which]
    ds = load_dataset(TRIEUNH, data_files={"x": fname}, split="x").shuffle(seed=SEED)
    rows = []
    for ex in ds.select(range(min(n, len(ds)))):
        human = clean_text(ex["text"])
        gen = clean_text(ex[col])
        # the human text starts with the prompt; drop the shared prefix so both sides are continuations
        prefix = clean_text(ex["user_prompt"])
        if human.startswith(prefix):
            human = human[len(prefix) :].strip()
        for text, label, g in ((human, "human", "human"), (gen, "machine", gen_name)):
            if n_words(text) >= 10:
                rows.append(
                    dict(
                        id=f"{which}-{ex['id']}-{label}",
                        lang="vi",
                        source=TRIEUNH,
                        text=truncate_words(text, OOD_MAX),
                        label=label,
                        generator=g,
                        split="test",
                    )
                )
    return rows


def build_ood_iccies(n):
    ds = load_dataset(
        "ICCIES-2025-DetectAI/vietnamese_news_human_ai", split="train"
    ).shuffle(seed=SEED)
    rows, per_label = [], {"human": 0, "machine": 0}
    for i, ex in enumerate(ds):
        label = "machine" if str(ex["Label"]) == "1" else "human"
        text = clean_text(ex["Text"])
        if per_label[label] >= n // 2 or n_words(text) < 10:
            continue
        per_label[label] += 1
        rows.append(
            dict(
                id=f"iccies-{i}",
                lang="vi",
                source="ICCIES-2025-DetectAI/vietnamese_news_human_ai",
                text=truncate_words(text, OOD_MAX),
                label=label,
                generator="unknown-LLM" if label == "machine" else "human",
                split="test",
            )
        )
        if sum(per_label.values()) >= n:
            break
    return rows


# ---------------------------------------------------------------- main
def stats(name, rows, text_key):
    df = pd.DataFrame(rows)
    df["words"] = df[text_key].map(n_words)
    out = []
    for keys, g in df.groupby(["split"] + (["label"] if "label" in df else [])):
        keys = keys if isinstance(keys, tuple) else (keys,)
        out.append(
            dict(
                dataset=name,
                split=keys[0],
                label=keys[1] if len(keys) > 1 else "human",
                n=len(g),
                words_mean=round(g.words.mean(), 1),
                words_median=g.words.median(),
                words_min=g.words.min(),
                words_max=g.words.max(),
            )
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_vi", type=int, default=1000)
    ap.add_argument("--n_en", type=int, default=500)
    ap.add_argument("--n_ood", type=int, default=1000)
    args = ap.parse_args()
    set_seed(SEED)
    out_dir = DATA / "processed"

    vi_short, vi_long = build_vietnews(args.n_vi)
    sets = {
        "vi_short": (vi_short, "human_text"),
        "vi_long": (vi_long, "human_text"),
        "en_short": (build_quotes(args.n_en), "human_text"),
        "en_long": (build_stories(args.n_en), "human_text"),
        "ood_sailor": (build_ood_trieunh("sailor", args.n_ood), "text"),
        "ood_gemma": (build_ood_trieunh("gemma", args.n_ood), "text"),
        "ood_iccies": (build_ood_iccies(args.n_ood), "text"),
    }
    all_stats = []
    for name, (rows, key) in sets.items():
        write_jsonl(rows, out_dir / f"{name}.jsonl")
        all_stats += stats(name, rows, key)
        print(f"{name:<11} {len(rows):>5} rows -> {out_dir / (name + '.jsonl')}")
        wanted = {
            "vi_short": args.n_vi,
            "vi_long": args.n_vi,
            "en_short": args.n_en,
            "en_long": args.n_en,
        }.get(name)
        if wanted and len(rows) < wanted:
            print(
                f"WARNING: {name} has only {len(rows)} of {wanted} rows (length filter min {LONG_MIN} words)"
            )
    df = pd.DataFrame(all_stats)
    (OUTPUTS / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUTS / "tables" / "data_stats.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
