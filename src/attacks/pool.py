"""Build the unified text pool: human + generated texts, each clean and under every attack.

Row schema (data/attacked/<gen_tag>/<dataset>.jsonl):
  {uid, id, group, lang, task, split, label, generator, watermark, attack, text}
  uid = "<id>|<generator>|<watermark>|<attack>"; attack "none" = original text.

Usage:  python -m src.attacks.pool --gen_model Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse
import random
import re

from src.attacks.attacks import ATTACKS
from src.utils import DATA, read_jsonl, write_jsonl

KEYS = ("id", "group", "lang", "task", "split")
# Qwen sometimes code-switches into Chinese/Japanese/Korean: treated as failed generations (rate reported in RQ1)
CJK = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def make_uid(r, attack="none"):
    return f"{r['id']}|{r['generator']}|{r['watermark']}|{attack}"


def base_rows(gen_tag, ds):
    """Human rows from data/processed + machine rows from data/generated/<gen_tag>, attack='none'."""
    rows = []
    for r in read_jsonl(DATA / "processed" / f"{ds}.jsonl"):
        rows.append(
            dict(
                **{k: r[k] for k in KEYS},
                label="human",
                generator="human",
                watermark="none",
                attack="none",
                text=r["human_text"],
            )
        )
    for r in read_jsonl(DATA / "generated" / gen_tag / f"{ds}.jsonl"):
        if len(r["text"].split()) < 5 or CJK.search(
            r["text"]
        ):  # empty / degenerate / code-switched
            continue
        rows.append(
            dict(
                **{k: r[k] for k in KEYS},
                label="machine",
                generator=r["generator"],
                watermark=r["watermark"],
                attack="none",
                text=r["text"],
            )
        )
    for r in rows:
        r["uid"] = make_uid(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"]
    )
    ap.add_argument(
        "--rate",
        type=float,
        default=0.15,
        help="per-character/word rate for rule-based attacks",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]

    for ds in args.datasets:
        base = base_rows(gen_tag, ds)
        pool = list(base)
        for name, fn in ATTACKS.items():
            if name == "diacritic_removal" and base[0]["lang"] != "vi":
                continue
            kwargs = {} if name == "diacritic_removal" else {"rate": args.rate}
            for r in base:
                rng = random.Random(f"{args.seed}|{r['uid']}|{name}")
                pool.append(
                    dict(
                        r,
                        attack=name,
                        uid=make_uid(r, name),
                        text=fn(r["text"], rng, r["lang"], **kwargs),
                    )
                )
        para_path = DATA / "attacked" / gen_tag / f"paraphrase_{ds}.jsonl"
        if para_path.exists():
            by_uid = {r["uid"]: r for r in base}
            for p in read_jsonl(para_path):
                if p["uid"] in by_uid and len(p["text"].split()) >= 5:
                    r = by_uid[p["uid"]]
                    pool.append(
                        dict(
                            r,
                            attack="paraphrase",
                            uid=make_uid(r, "paraphrase"),
                            text=p["text"],
                        )
                    )
        out = DATA / "attacked" / gen_tag / f"{ds}.jsonl"
        write_jsonl(pool, out)
        counts = {}
        for r in pool:
            counts[r["attack"]] = counts.get(r["attack"], 0) + 1
        print(f"{ds}: {len(pool)} rows -> {out}  {counts}")


if __name__ == "__main__":
    main()
