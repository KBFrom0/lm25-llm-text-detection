"""Watermark detection scores (MarkLLM) for human, plain and own-watermark texts.

Score: z-score for KGW / EWD / SWEET, -log(p) for Unbiased (higher => watermarked).
The detector is binary "watermarked with algorithm A" vs not, as in Uchendu (2026), so for algorithm A
we score: human texts, plain (unwatermarked) machine texts, and texts watermarked with A.

Usage: python -m src.detectors.watermark_scores --gen_model Qwen/Qwen2.5-0.5B-Instruct [--defense normguard]
"""

import argparse
import math

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.detectors.common import ScoreWriter, load_rows
from src.utils import get_device, load_watermark

ALGOS = ["KGW", "Unbiased", "EWD", "SWEET"]


def to_score(algo, raw):
    if algo == "Unbiased":
        return -math.log(max(raw, 1e-300))
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"]
    )
    ap.add_argument("--algos", nargs="+", default=ALGOS)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--defense", default="none")
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]

    tok = AutoTokenizer.from_pretrained(args.gen_model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.gen_model, dtype=torch.bfloat16)
        .to(get_device())
        .eval()
    )
    for algo in args.algos:
        if algo == "Unbiased" and args.defense != "none":
            # Unbiased costs ~1 s/text on a 6 GB GPU (grid search over the full vocabulary per token);
            # NormGuard's effect on watermarks is measured with KGW / EWD / SWEET instead.
            print("skipping Unbiased under defense", args.defense)
            continue
        wm = load_watermark(algo, model, tok)
        for ds in args.datasets:
            # KGW (same key/green lists as EWD & SWEET) scores every row: it is the watermark feature of the
            # hybrid detector. The others only need their own evaluation rows; Unbiased detection is ~10x
            # slower (per-token vocabulary shuffles), so it is scored on the test split only.
            where = (
                None
                if algo == "KGW"
                else (lambda r, a=algo: r["watermark"] in ("none", a))
            )
            splits = ("test",) if algo == "Unbiased" else args.splits
            rows = load_rows(gen_tag, ds, splits, args.defense, where=where)
            writer = ScoreWriter(gen_tag, ds, f"wm_{algo}", args.defense)
            for r in tqdm(writer.todo(rows), desc=f"{algo}/{ds}/{args.defense}"):
                try:
                    raw = wm.detect_watermark(r["text"])["score"]
                    score = to_score(algo, raw)
                except Exception:  # text too short to score after tokenisation
                    score = 0.0
                writer.write(r["uid"], score)
            writer.close()


if __name__ == "__main__":
    main()
