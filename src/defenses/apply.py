"""Apply NormGuard (or an ablated variant) to pool rows and OOD sets; cached as {uid, text}.

Usage: python -m src.defenses.apply --gen_model Qwen/Qwen2.5-0.5B-Instruct [--steps unicode homoglyph diacritic]
  writes data/attacked/<gen_tag>/<ds>__<name>.jsonl  and  data/processed/ood_*__<name>.jsonl
"""

import argparse

from tqdm import tqdm

from src.defenses.normguard import NormGuard
from src.utils import DATA, read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"]
    )
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--steps", nargs="+", default=["unicode", "homoglyph", "diacritic"])
    ap.add_argument("--name", default="normguard")
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    guard = NormGuard(steps=args.steps)

    def run(rows, out_path, key):
        out = []
        for s in tqdm(range(0, len(rows), args.chunk), desc=out_path.name):
            batch = rows[s : s + args.chunk]
            texts = guard([r["text"] for r in batch], [r["lang"] for r in batch])
            out += [{"uid": r[key], "text": t} for r, t in zip(batch, texts)]
        write_jsonl(out, out_path)

    for ds in args.datasets:
        rows = [
            r
            for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")
            if r["split"] in args.splits
        ]
        run(rows, DATA / "attacked" / gen_tag / f"{ds}__{args.name}.jsonl", "uid")
    for name in ("ood_sailor", "ood_gemma", "ood_iccies"):
        path = DATA / "processed" / f"{name}__{args.name}.jsonl"
        if not path.exists():
            run(read_jsonl(DATA / "processed" / f"{name}.jsonl"), path, "id")


if __name__ == "__main__":
    main()
