"""Qualitative analysis: concrete examples and error breakdowns for the report (test split).

Writes outputs/tables/qualitative_<gen_tag>.md with
  1. one machine text clean / without diacritics / after NormGuard, with Binoculars + KGW scores
  2. short watermarked texts that KGW misses (z <= 4) - length vs z-score
  3. errors of the final detector (default: fusion) at its dev threshold: counts by attack / label / length,
     plus the most confident false positives and false negatives
  4. NormGuard diacritic-restoration mistakes (word level) on human texts

Usage: python -m src.evaluation.examples --gen_model Qwen/Qwen2.5-0.5B-Instruct [--detector fusion]
"""

import argparse

import numpy as np
import pandas as pd

from src.detectors.common import load_scores
from src.evaluation.metrics import youden_threshold
from src.utils import DATA, OUTPUTS, read_jsonl

from src.evaluation.figures import zs_name

BINO = zs_name("binoculars")


def short(t, n=60):
    w = t.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def texts(gen_tag, ds, defense="none"):
    rows = {
        r["uid"]: r for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")
    }
    if (
        defense != "none"
    ):  # defended files hold only {uid, text}; keep the metadata of the original row
        for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}__{defense}.jsonl"):
            if r["uid"] in rows:
                rows[r["uid"]] = dict(rows[r["uid"]], text=r["text"])
    return rows


def section_diacritic(gen_tag, md, ds="vi_short"):
    rows, ng = texts(gen_tag, ds), texts(gen_tag, ds, "normguard")
    b, b_ng = (
        load_scores(gen_tag, ds, BINO, "none"),
        load_scores(gen_tag, ds, BINO, "normguard"),
    )
    k, k_ng = (
        load_scores(gen_tag, ds, "wm_KGW", "none"),
        load_scores(gen_tag, ds, "wm_KGW", "normguard"),
    )
    md.append(f"## 1. Diacritic removal on {ds} (KGW-watermarked machine text)\n")
    cands = [
        u
        for u, r in rows.items()
        if r["split"] == "test" and r["watermark"] == "KGW" and r["attack"] == "none"
    ]
    shown = 0
    for u in sorted(cands, key=lambda u: -k.get(u, 0)):
        base = u.rsplit("|", 1)[0]
        ua = f"{base}|diacritic_removal"
        if ua not in rows or ua not in b:
            continue
        md.append("| version | Binoculars | KGW z | text |\n|---|---|---|---|")
        for name, uid, txt, bs, kz in (
            ("clean", u, rows[u]["text"], b.get(u), k.get(u)),
            ("no diacritics", ua, rows[ua]["text"], b.get(ua), k.get(ua)),
            (
                "NormGuard",
                ua,
                ng.get(ua, {}).get("text", ""),
                b_ng.get(ua),
                k_ng.get(ua),
            ),
        ):
            md.append(f"| {name} | {fmt(bs)} | {fmt(kz)} | {short(txt, 40)} |")
        md.append("")
        shown += 1
        if shown == 2:
            break


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def section_kgw_length(gen_tag, md):
    md.append("## 2. KGW on clean watermarked text: detection vs length\n")
    md.append(
        "| dataset | words (detected) | words (missed) | TPR | example missed text (z) |\n|---|---|---|---|---|"
    )
    for ds in ("vi_short", "en_short", "vi_long", "en_long"):
        rows, k = texts(gen_tag, ds), load_scores(gen_tag, ds, "wm_KGW")
        pos = [
            (r, k[u])
            for u, r in rows.items()
            if r["split"] == "test"
            and r["watermark"] == "KGW"
            and r["attack"] == "none"
            and u in k
        ]
        if not pos:
            continue
        det = [len(r["text"].split()) for r, z in pos if z > 4]
        miss = [(r, z) for r, z in pos if z <= 4]
        ex = min(miss, key=lambda p: len(p[0]["text"].split())) if miss else None
        md.append(
            f"| {ds} | {np.mean(det) if det else 0:.0f} | {np.mean([len(r['text'].split()) for r, _ in miss]) if miss else 0:.0f}"
            f" | {len(det) / len(pos):.2f} | {short(ex[0]['text'], 25) + f' ({ex[1]:.1f})' if ex else '-'} |"
        )
    md.append("")


def section_errors(gen_tag, md, detector, defense):
    md.append(
        f"## 3. Errors of `{detector}` [{defense}] (threshold: Youden on clean dev)\n"
    )
    allerr = []
    for ds in ("vi_short", "vi_long", "en_short", "en_long"):
        s = load_scores(gen_tag, ds, detector, defense)
        if not s:
            continue
        rows = texts(gen_tag, ds, defense)
        df = pd.DataFrame(
            [
                dict(
                    uid=u,
                    split=r["split"],
                    label=r["label"],
                    attack=r["attack"],
                    wm=r["watermark"],
                    words=len(r["text"].split()),
                    text=r["text"],
                    s=s[u],
                )
                for u, r in rows.items()
                if u in s
            ]
        )
        dev = df[(df.split == "dev") & (df.attack == "none")]
        thr = youden_threshold((dev.label == "machine").astype(int), dev.s)
        test = df[df.split == "test"].copy()
        test["pred"] = np.where(test.s >= thr, "machine", "human")
        test["err"] = test.pred != test.label
        test["dataset"] = ds
        allerr.append(test)
    if not allerr:
        md.append("(no scores)\n")
        return
    t = pd.concat(allerr)
    tab = (
        t.groupby(["dataset", "label", "attack"]).err.mean().unstack("attack").round(2)
    )
    md.append("Error rate by dataset / true label / attack:\n")
    md.append(tab.to_markdown())
    md.append("")
    t["len_bin"] = pd.cut(
        t.words, [0, 25, 50, 100, 1000], labels=["<=25", "26-50", "51-100", ">100"]
    )
    md.append("Error rate by length (all datasets, all attacks):\n")
    md.append(
        t.groupby(["len_bin", "label"], observed=True)
        .err.mean()
        .unstack()
        .round(3)
        .to_markdown()
    )
    md.append("")
    for name, q in (
        ("False positives (human -> machine)", (t.label == "human") & t.err),
        ("False negatives (machine -> human)", (t.label == "machine") & t.err),
    ):
        e = t[q].copy()
        e["conf"] = (e.s - 0.5).abs()
        md.append(
            f"**{name}**: {len(e)} of {int((t.label == ('human' if 'positives' in name else 'machine')).sum())}\n"
        )
        md.append("| dataset | attack | wm | score | text |\n|---|---|---|---|---|")
        for _, r in e.sort_values("conf", ascending=False).head(6).iterrows():
            md.append(
                f"| {r.dataset} | {r.attack} | {r.wm} | {r.s:.2f} | {short(r.text, 35)} |"
            )
        md.append("")


def section_restoration(gen_tag, md, ds="vi_short", n=6):
    rows, ng = texts(gen_tag, ds), texts(gen_tag, ds, "normguard")
    md.append(f"## 4. NormGuard diacritic restoration mistakes ({ds}, human texts)\n")
    tot = wrong = 0
    examples = []
    for u, r in rows.items():
        if (
            r["split"] != "test"
            or r["label"] != "human"
            or r["attack"] != "diacritic_removal"
        ):
            continue
        orig = rows.get(u.rsplit("|", 1)[0] + "|none")
        rest = ng.get(u)
        if orig is None or rest is None:
            continue
        a, b = orig["text"].split(), rest["text"].split()
        if len(a) != len(b):
            continue
        for x, y in zip(a, b):
            tot += 1
            if x != y:
                wrong += 1
                if len(examples) < 40:
                    examples.append((x, y))
    md.append(
        f"Word accuracy of restoration: {1 - wrong / max(tot, 1):.3f} ({wrong} wrong of {tot})\n"
    )
    md.append("| original | restored |\n|---|---|")
    for x, y in examples[: n * 2 : 2]:
        md.append(f"| {x} | {y} |")
    md.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--detector", default="fusion")
    ap.add_argument("--defense", default="normguard")
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    md = [f"# Qualitative analysis — {gen_tag}\n"]
    section_diacritic(gen_tag, md)
    section_kgw_length(gen_tag, md)
    section_errors(gen_tag, md, args.detector, args.defense)
    section_restoration(gen_tag, md)
    out = OUTPUTS / "tables" / f"qualitative_{gen_tag}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
