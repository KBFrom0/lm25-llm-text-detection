"""Phase 2: batched generation of plain + watermarked texts with a HF causal LM.

MarkLLM's own generate_watermarked_text() handles one prompt at a time; its logits processors
already support batches, so we call model.generate() directly with left padding.

Output: data/generated/<model_tag>/<dataset>.jsonl, one row per (prompt, watermark):
  {id, group, lang, task, split, prompt, text, raw_text, label, generator, watermark, n_new_tokens, finished}
The script appends and skips (id, watermark) pairs already on disk, so it can be resumed.

Usage:
  python -m src.generation.generate --model Qwen/Qwen2.5-0.5B-Instruct --batch_size 32
  python -m src.generation.generate --model Qwen/Qwen2.5-1.5B-Instruct --datasets vi_long --limit 50
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src.data.prepare_data import truncate_words
from src.utils import (
    CONFIG,
    DATA,
    get_device,
    load_watermark,
    read_jsonl,
    repair_jsonl_tail,
    set_seed,
)

DATASETS = ["vi_short", "vi_long", "en_short", "en_long"]

# a "Title: ..." line is dropped entirely; a "Summary: <content>" label is dropped but its content kept
_TITLE_LINE = re.compile(r"^\s*[#*]*\s*(tiêu đề|title)\s*[:：].*?(\n|$)", re.IGNORECASE)
_LABEL = re.compile(
    r"^\s*[#*]*\s*(tóm tắt|summary|bài báo|nội dung|quote)\s*[:：]\s*[*]*", re.IGNORECASE
)


def model_tag(name: str) -> str:
    return name.split("/")[-1]


def clean_generation(text: str, max_words: int) -> str:
    """Light normalisation applied to every generation (human texts get the same whitespace treatment)."""
    body = _TITLE_LINE.sub("", text.strip(), count=1)
    # a lone "Tiêu đề: ..." line is the model's whole answer (common for short summaries): keep its content
    text = (
        body
        if len(body.split()) >= 5
        else re.sub(
            r"^\s*[#*]*\s*(tiêu đề|title)\s*[:：]\s*", "", text.strip(), flags=re.IGNORECASE
        )
    )
    text = _LABEL.sub("", text.strip(), count=1)
    text = re.sub(r"[*#`]+", "", text)  # markdown emphasis / headings
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip().strip('"“”')
    return truncate_words(text, max_words)


def build_inputs(tok, prompts):
    chats = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
    return tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)


def load_done(path: Path):
    repair_jsonl_tail(path)
    if not path.exists():
        return set()
    return {(r["id"], r["watermark"]) for r in read_jsonl(path)}


@torch.no_grad()
def generate_variant(
    model, tok, rows, watermark, processor, task, batch_size, seed, out_f, tag
):
    max_new = CONFIG["max_new_tokens"][task]
    rows = sorted(
        rows, key=lambda r: len(r["prompt"])
    )  # similar lengths per batch -> less padding
    for b, start in enumerate(
        tqdm(
            range(0, len(rows), batch_size),
            desc=f"{tag}/{task}/{watermark}",
            leave=False,
        )
    ):
        batch = rows[start : start + batch_size]
        set_seed(seed + b)
        enc = build_inputs(tok, [r["prompt"] for r in batch]).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            pad_token_id=tok.pad_token_id,
            logits_processor=LogitsProcessorList([processor]) if processor else None,
            **CONFIG["sampling"],
        )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        for r, toks in zip(batch, new_tokens):
            n_new = int((toks != tok.pad_token_id).sum())
            raw = tok.decode(toks, skip_special_tokens=True)
            out_f.write(
                json.dumps(
                    dict(
                        id=r["id"],
                        group=r["group"],
                        lang=r["lang"],
                        task=r["task"],
                        split=r["split"],
                        prompt=r["prompt"],
                        text=clean_generation(raw, CONFIG["max_words"]),
                        raw_text=raw,
                        label="machine",
                        generator=tag,
                        watermark=watermark,
                        n_new_tokens=n_new,
                        finished=n_new < max_new,
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
        out_f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--watermarks", nargs="+", default=CONFIG["watermarks"])
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="max prompts per dataset (for quick tests)",
    )
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument(
        "--reclean",
        action="store_true",
        help="only recompute `text` from `raw_text` on disk",
    )
    args = ap.parse_args()

    tag = model_tag(args.model)
    if args.reclean:
        from src.utils import write_jsonl

        for ds in args.datasets:
            path = DATA / "generated" / tag / f"{ds}.jsonl"
            if path.exists():
                rows = [
                    dict(r, text=clean_generation(r["raw_text"], CONFIG["max_words"]))
                    for r in read_jsonl(path)
                ]
                write_jsonl(rows, path)
                print(
                    f"{ds}: re-cleaned {len(rows)} rows, {sum(len(r['text'].split()) < 5 for r in rows)} still < 5 words"
                )
        return
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    kwargs = dict(dtype=torch.bfloat16)
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs = dict(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
            ),
            device_map="auto",
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if not args.load_in_4bit:
        model = model.to(get_device())
    model.eval()

    processors = {"none": None}
    for wm in args.watermarks:
        if wm != "none":
            processors[wm] = load_watermark(wm, model, tok).logits_processor

    out_dir = DATA / "generated" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        rows = [
            r
            for r in read_jsonl(DATA / "processed" / f"{ds}.jsonl")
            if r["split"] in args.splits
        ]
        rows = rows[: args.limit] if args.limit else rows
        path = out_dir / f"{ds}.jsonl"
        done = load_done(path)
        with open(path, "a", encoding="utf-8") as f:
            for wm in args.watermarks:
                todo = [r for r in rows if (r["id"], wm) not in done]
                if not todo:
                    continue
                t = time.time()
                generate_variant(
                    model,
                    tok,
                    todo,
                    wm,
                    processors[wm],
                    rows[0]["task"],
                    args.batch_size,
                    CONFIG["seed"],
                    f,
                    tag,
                )
                print(
                    f"[{tag}] {ds:<9} {wm:<9} {len(todo):>5} texts in {time.time() - t:6.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
