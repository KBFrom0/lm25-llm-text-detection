"""Sanity-check generated data: counts, finish rate, lengths, and watermark detection rates.

Usage: python scripts/check_generation.py --model Qwen/Qwen2.5-0.5B-Instruct [--n 16] [--show 1]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import DATA, get_device, load_watermark, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--n",
        type=int,
        default=16,
        help="texts per (dataset, watermark) to run detection on",
    )
    ap.add_argument("--show", type=int, default=1, help="examples to print per dataset")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    rows = [
        r
        for p in sorted((DATA / "generated" / tag).glob("*.jsonl"))
        for r in read_jsonl(p)
    ]
    df = pd.DataFrame(rows)
    df["ds"] = df.lang + "_" + df.task
    df["words"] = df.text.str.split().str.len()
    print(
        df.groupby(["ds", "watermark"])
        .agg(
            n=("id", "size"),
            finished=("finished", "mean"),
            words=("words", "mean"),
            tokens=("n_new_tokens", "mean"),
        )
        .round(2)
    )
    for ds, g in df.groupby("ds"):
        for _, r in g[g.watermark == "none"].head(args.show).iterrows():
            print(f"\n--- {ds} | {r.prompt[:90]!r}\n{r.text[:300]}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(
        get_device()
    )
    res = []
    for wm in [w for w in df.watermark.unique() if w != "none"]:
        detector = load_watermark(wm, model, tok)
        for ds, g in df.groupby("ds"):
            for src in (wm, "none"):
                texts = g[(g.watermark == src) & (g.words >= 5)].text.head(args.n)
                flags = [detector.detect_watermark(t)["is_watermarked"] for t in texts]
                res.append(
                    dict(
                        detector=wm,
                        ds=ds,
                        on=("watermarked" if src == wm else "plain"),
                        flagged=sum(flags) / max(len(flags), 1),
                    )
                )
    print("\nFraction flagged as watermarked (want ~1 on watermarked, ~0 on plain):")
    print(
        pd.DataFrame(res)
        .pivot_table(index=["detector", "on"], columns="ds", values="flagged")
        .round(2)
    )


if __name__ == "__main__":
    main()
