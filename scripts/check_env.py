"""Phase 0 smoke test: library versions, GPU, and a KGW watermark round-trip.

Usage:  python scripts/check_env.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--algos KGW Unbiased]
"""

import argparse
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import get_device, load_watermark, set_seed

LIBS = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "evaluate",
    "bert_score",
    "sklearn",
    "pandas",
    "underthesea",
]

PROMPT = "Viết một đoạn văn ngắn về tầm quan trọng của việc đọc sách đối với sinh viên."


def check_libs():
    print("== Libraries ==")
    for name in LIBS:
        try:
            mod = importlib.import_module(name)
            print(f"  {name:<14} {getattr(mod, '__version__', 'ok')}")
        except Exception as e:  # report and keep going
            print(f"  {name:<14} MISSING ({e.__class__.__name__}: {e})")


def check_gpu():
    print("== GPU ==")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  {props.name}, {props.total_memory / 2**30:.1f} GiB")


def check_watermark(model_name, algos):
    print(f"== Watermark round-trip ({model_name}) ==")
    device = get_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16
    ).to(device)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for algo in algos:
        set_seed(42)
        wm = load_watermark(algo, model, tok, max_new_tokens=150, do_sample=True)
        t = time.time()
        wm_text = wm.generate_watermarked_text(prompt)
        plain_text = wm.generate_unwatermarked_text(prompt)
        # MarkLLM returns prompt + continuation; keep only the continuation.
        wm_text, plain_text = (
            s.split("assistant\n")[-1].strip() for s in (wm_text, plain_text)
        )
        print(f"\n  [{algo}] generated in {time.time() - t:.1f}s")
        print(f"  watermarked  : {wm_text[:160]!r}")
        print(f"  -> detect    : {wm.detect_watermark(wm_text)}")
        print(f"  unwatermarked: {plain_text[:160]!r}")
        print(f"  -> detect    : {wm.detect_watermark(plain_text)}")
    if torch.cuda.is_available():
        print(
            f"\n  peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--algos", nargs="+", default=["KGW", "Unbiased"])
    args = ap.parse_args()
    check_libs()
    check_gpu()
    check_watermark(args.model, args.algos)
