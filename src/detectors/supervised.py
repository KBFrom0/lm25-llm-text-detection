"""Supervised detectors: TF-IDF + logistic regression and fine-tuned transformer encoders.

One classifier per language, trained on short + long texts of the train split (human vs any machine text).
--train_mode clean : train on unattacked texts only (standard setting)
--train_mode aug   : attack-aware training (proposed): every train text is replaced by a randomly attacked
                     version (incl. "none"); humans and machines are attacked alike, so the attack itself
                     carries no label information.
Scores (P(machine)) are written for dev+test pool rows of every attack, and for the OOD sets (Vietnamese).

Usage:
  python -m src.detectors.supervised --kind tfidf --lang vi --train_mode clean
  python -m src.detectors.supervised --kind transformer --model vinai/phobert-base-v2 --lang vi --train_mode aug
  python -m src.detectors.supervised --kind mage --lang en          # pretrained MAGE, zero-shot
"""

import argparse
import json
import random

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline, make_union
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.detectors.common import ScoreWriter, load_ood_rows, load_rows
from src.utils import OUTPUTS, get_device, ood_tag, set_seed

DATASETS = {"vi": ["vi_short", "vi_long"], "en": ["en_short", "en_long"]}
OOD = ["ood_sailor", "ood_gemma", "ood_iccies"]


# ------------------------------------------------------------------ data
def train_rows(gen_tag, lang, mode, defense, seed=42):
    rng = random.Random(seed)
    rows = []
    for ds in DATASETS[lang]:
        all_rows = load_rows(gen_tag, ds, ("train",), defense)
        if mode == "clean":
            rows += [r for r in all_rows if r["attack"] == "none"]
        else:
            by_base = {}
            for r in all_rows:
                by_base.setdefault(r["uid"].rsplit("|", 1)[0], []).append(r)
            rows += [rng.choice(v) for v in by_base.values()]
    return rows


def dev_rows(gen_tag, lang, defense):
    return [
        r
        for ds in DATASETS[lang]
        for r in load_rows(gen_tag, ds, ("dev",), defense)
        if r["attack"] == "none"
    ]


def label(r):
    return 1 if r["label"] == "machine" else 0


_segmenter = None


def prepare(texts, model_name):
    """PhoBERT expects word-segmented Vietnamese ("Hà_Nội")."""
    global _segmenter
    if "phobert" not in model_name:
        return texts
    if _segmenter is None:
        from underthesea import word_tokenize

        _segmenter = word_tokenize
    return [_segmenter(t, format="text") for t in texts]


# ------------------------------------------------------------------ TF-IDF
def run_tfidf(train, score_fn):
    clf = make_pipeline(
        make_union(
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                max_features=200000,
            ),
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=2,
                sublinear_tf=True,
                max_features=200000,
            ),
        ),
        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
    )
    clf.fit([r["text"] for r in train], [label(r) for r in train])
    score_fn(lambda texts: clf.predict_proba(texts)[:, 1])


# ------------------------------------------------------------------ transformer fine-tuning
def run_transformer(train, dev, args, score_fn):
    device = get_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2
    ).to(device)
    max_len = min(
        args.max_len,
        tok.model_max_length if tok.model_max_length < 10**6 else args.max_len,
    )

    def encode(rows):
        texts = prepare([r["text"] for r in rows], args.model)
        return [(t, label(r)) for t, r in zip(texts, rows)]

    def collate(batch):
        enc = tok(
            [t for t, _ in batch],
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([y for _, y in batch])
        return enc

    train_data, dev_data = encode(train), encode(dev)
    n_pos = sum(y for _, y in train_data)
    weight = torch.tensor(
        [n_pos / max(len(train_data) - n_pos, 1), 1.0], device=device
    )  # balance human vs machine
    loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    @torch.no_grad()
    def predict(texts):
        model.eval()
        texts = prepare(list(texts), args.model)
        probs = []
        for s in range(0, len(texts), args.batch_size * 2):
            enc = tok(
                texts[s : s + args.batch_size * 2],
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device == "cuda" and not args.fp32
            ):
                logits = model(**enc).logits.float()
            probs += torch.softmax(logits, -1)[:, 1].tolist()
        return np.array(probs)

    best_auc, best_state, log = -1, None, []
    for epoch in range(args.epochs):
        model.train()
        for batch in tqdm(loader, desc=f"epoch {epoch}"):
            batch = batch.to(device)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device == "cuda" and not args.fp32
            ):
                logits = model(
                    **{k: v for k, v in batch.items() if k != "labels"}
                ).logits.float()
            loss = torch.nn.functional.cross_entropy(
                logits, batch["labels"], weight=weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        p = predict([r["text"] for r in dev])
        auc = roc_auc_score([y for _, y in dev_data], p)
        log.append(dict(epoch=epoch, dev_auc=auc))
        print(f"epoch {epoch}: dev AUROC {auc:.4f}")
        if auc > best_auc:
            best_auc, best_state = (
                auc,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            )
    model.load_state_dict(best_state)
    score_fn(predict)
    return log


# ------------------------------------------------------------------ MAGE (pretrained, English, zero-shot)
def run_mage(score_fn, batch_size=8):
    device = get_device()
    tok = AutoTokenizer.from_pretrained("yaful/MAGE")
    model = (
        AutoModelForSequenceClassification.from_pretrained("yaful/MAGE")
        .to(device)
        .eval()
    )

    @torch.no_grad()
    def predict(texts):
        probs = []
        for s in range(0, len(texts), batch_size):
            enc = tok(
                list(texts[s : s + batch_size]),
                truncation=True,
                max_length=1024,
                padding=True,
                return_tensors="pt",
            ).to(device)
            probs += torch.softmax(model(**enc).logits.float(), -1)[
                :, 0
            ].tolist()  # label 0 = machine
        return np.array(probs)

    score_fn(predict)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--kind", choices=["tfidf", "transformer", "mage"], default="tfidf")
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--lang", choices=["vi", "en"], default="vi")
    ap.add_argument("--train_mode", choices=["clean", "aug"], default="clean")
    ap.add_argument(
        "--train_defense", default="none", help="train on NormGuard-ed texts"
    )
    ap.add_argument("--eval_defenses", nargs="+", default=["none"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--fp32",
        action="store_true",
        help="disable bf16 autocast (workaround for cuBLAS errors)",
    )
    args = ap.parse_args()
    set_seed(args.seed)
    gen_tag = args.gen_model.split("/")[-1]

    if args.kind == "tfidf":
        name = f"sup_tfidf_{args.train_mode}"
    elif args.kind == "mage":
        name = "sup_mage"
    else:
        name = f"sup_{args.model.split('/')[-1]}_{args.train_mode}"
    if args.train_defense != "none":
        name += f"_tr-{args.train_defense}"

    def all_jobs():
        for defense in args.eval_defenses:
            jobs = [
                (gen_tag, ds, load_rows(gen_tag, ds, ("dev", "test"), defense))
                for ds in DATASETS[args.lang]
            ]
            if args.lang == "vi":
                jobs += [
                    (ood_tag(gen_tag), ds, load_ood_rows(ds, defense)) for ds in OOD
                ]
            for tag, ds, rows in jobs:
                yield defense, tag, ds, rows

    def pending():
        n = 0
        for defense, tag, ds, rows in all_jobs():
            w = ScoreWriter(tag, ds, name, defense)
            n += len(w.todo(rows))
            w.close()
        return n

    # resumability: a finished run (every row scored) is not retrained when the pipeline is re-run
    if pending() == 0:
        print(f"{name} [{args.lang}]: all rows already scored, skipping")
        return

    def score_fn(predict):
        for defense, tag, ds, rows in all_jobs():
            w = ScoreWriter(tag, ds, name, defense)
            todo = w.todo(rows)
            if todo:
                for r, s in zip(todo, predict([r["text"] for r in todo])):
                    w.write(r["uid"], s)
            w.close()
            print(f"scored {len(todo):>6} rows  {tag}/{ds} [{defense}]")

    train = (
        []
        if args.kind == "mage"
        else train_rows(
            gen_tag, args.lang, args.train_mode, args.train_defense, args.seed
        )
    )
    print(f"{name}: {len(train)} train rows ({sum(map(label, train))} machine)")
    if args.kind == "tfidf":
        run_tfidf(train, score_fn)
    elif args.kind == "mage":
        run_mage(score_fn)
    else:
        log = run_transformer(
            train, dev_rows(gen_tag, args.lang, args.train_defense), args, score_fn
        )
        path = OUTPUTS / "logs" / f"train_{name}_{args.lang}_{gen_tag}.json"
        path.write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
