"""RQ1: does watermarking hurt text quality?  (test split, clean texts)

Reference-based (paired with the plain, unwatermarked generation of the same prompt):
  BERTScore-F1, word-level Levenshtein distance
Reference-free:
  perplexity under a larger oracle LM, distinct-2, mean length, and BERTScore-F1 to the human text
  (topical faithfulness to the real article / quote)

Usage: python -m src.evaluation.quality --gen_model Qwen/Qwen2.5-0.5B-Instruct --oracle Qwen/Qwen2.5-7B
"""

import argparse

import numpy as np
import pandas as pd
import torch
from bert_score import score as bertscore
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.attacks.pool import CJK
from src.utils import CONFIG, DATA, OUTPUTS, get_device, read_jsonl

DATASETS = ["vi_short", "vi_long", "en_short", "en_long"]


def levenshtein_words(a, b):
    a, b = a.split(), b.split()
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def distinct2(text):
    w = text.split()
    grams = list(zip(w, w[1:]))
    return len(set(grams)) / max(len(grams), 1)


@torch.no_grad()
def perplexities(
    texts, tok, model, batch_size=2
):  # small batch: fp32 logits over a 152k vocab
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tok(
            texts[s : s + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=CONFIG["detection"]["zs_max_len"],
        ).to(model.device)
        logits = model(**enc).logits[:, :-1].float()
        tgt, mask = enc["input_ids"][:, 1:], enc["attention_mask"][:, 1:].float()
        nll = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), tgt, reduction="none"
        )
        out += ((nll * mask).sum(1) / mask.sum(1).clamp(min=1)).exp().tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--oracle",
        default="Qwen/Qwen2.5-7B",
        help="oracle LM for perplexity; at least as large as the generator",
    )
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    device = get_device()
    tok = AutoTokenizer.from_pretrained(args.oracle)
    tok.pad_token = tok.pad_token or tok.eos_token
    oracle = (
        AutoModelForCausalLM.from_pretrained(args.oracle, dtype=torch.bfloat16)
        .to(device)
        .eval()
    )

    parts = OUTPUTS / "tables" / "quality_parts" / gen_tag
    parts.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        if (parts / f"{ds}.csv").exists():  # resumable: one cached part per dataset
            print(f"{ds}: cached, skipping")
            continue
        rows = []
        lang = ds[:2]
        human = {
            r["id"]: r["human_text"]
            for r in read_jsonl(DATA / "processed" / f"{ds}.jsonl")
            if r["split"] == "test"
        }
        gen = pd.DataFrame(
            [
                r
                for r in read_jsonl(DATA / "generated" / gen_tag / f"{ds}.jsonl")
                if r["id"] in human
            ]
        )
        failed = (
            gen.assign(
                f=gen.text.map(lambda t: len(t.split()) < 5 or bool(CJK.search(t)))
            )
            .groupby("watermark")
            .f.mean()
        )
        gen = gen[gen.text.str.split().str.len() >= 5]
        plain = gen[gen.watermark == "none"].set_index("id").text
        gen["ppl"] = perplexities(gen.text.tolist(), tok, oracle)
        hum_ppl = perplexities(list(human.values()), tok, oracle)
        rows.append(
            dict(
                dataset=ds,
                watermark="HUMAN",
                n=len(human),
                ppl_median=np.median(hum_ppl),
                distinct2=np.mean([distinct2(t) for t in human.values()]),
                words=np.mean([len(t.split()) for t in human.values()]),
            )
        )
        for wm, g in gen.groupby("watermark"):
            g = g[g.id.isin(plain.index)]
            refs_plain = plain.loc[g.id].tolist()
            refs_human = [human[i] for i in g.id]
            r = dict(
                dataset=ds,
                watermark=wm,
                n=len(g),
                ppl_median=float(np.median(g.ppl)),
                distinct2=float(np.mean([distinct2(t) for t in g.text])),
                words=float(g.text.str.split().str.len().mean()),
                failed_rate=float(failed[wm]),
            )
            _, _, f_h = bertscore(
                g.text.tolist(), refs_human, lang=lang, batch_size=32, device=device
            )
            r["bertscore_vs_human"] = float(f_h.mean())
            if wm != "none":
                _, _, f_p = bertscore(
                    g.text.tolist(), refs_plain, lang=lang, batch_size=32, device=device
                )
                r["bertscore_vs_plain"] = float(f_p.mean())
                r["lev_vs_plain"] = float(
                    np.mean(
                        [levenshtein_words(a, b) for a, b in zip(g.text, refs_plain)]
                    )
                )
            rows.append(r)
        pd.DataFrame(rows).to_csv(parts / f"{ds}.csv", index=False)
        print(f"{ds} done", flush=True)
    done = [parts / f"{ds}.csv" for ds in DATASETS if (parts / f"{ds}.csv").exists()]
    if len(done) < len(DATASETS):
        return
    df = pd.concat([pd.read_csv(f) for f in done]).round(4)
    path = OUTPUTS / "tables" / f"quality_{gen_tag}.csv"
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
