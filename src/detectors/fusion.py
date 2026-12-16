"""Proposed hybrid detector: logistic-regression fusion of watermark, zero-shot and supervised evidence.

Features per text (all "higher => machine"):
  wm_KGW (z; shares key with EWD/SWEET), zs_binoculars, zs_fastdetectgpt, supervised P(machine), log #words
Trained on the dev split (clean + attacked texts, humans and machines alike), applied to the test split.
A deployer who owns the watermark key gets watermark evidence when present, and falls back to the
model-agnostic detectors when the text is unwatermarked or the watermark was destroyed.

Usage: python -m src.detectors.fusion --gen_model Qwen/Qwen2.5-0.5B-Instruct --sup sup_xlm-roberta-base_aug
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.detectors.common import ScoreWriter, load_ood_rows, load_rows, load_scores
from src.detectors.supervised import OOD
from src.utils import OUTPUTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"])
    ap.add_argument("--zs_suffix", default="Qwen2.5-0.5B")
    ap.add_argument("--sup", default="sup_xlm-roberta-base_aug")
    ap.add_argument("--defense", default="none")
    ap.add_argument("--name", default="fusion")
    ap.add_argument("--no_wm", action="store_true", help="ablation: drop watermark features")
    ap.add_argument("--no_sup", action="store_true", help="ablation: drop supervised feature")
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]

    feats = ["zs_binoculars_" + args.zs_suffix, "zs_fastdetectgpt_" + args.zs_suffix]
    if not args.no_wm:
        feats = ["wm_KGW"] + feats
    if not args.no_sup:
        feats.append(args.sup)

    coefs = []
    for ds in args.datasets:
        rows = load_rows(gen_tag, ds, ("dev", "test"), args.defense)
        df = pd.DataFrame(rows)[["uid", "split", "label", "text"]]
        for f in feats:
            s = load_scores(gen_tag, ds, f, args.defense)
            if not s:
                raise RuntimeError(f"missing score file for {f} on {ds} [{args.defense}]")
            df[f] = df.uid.map(s)
        df["log_words"] = np.log1p(df.text.str.split().str.len())
        cols = feats + ["log_words"]
        df[cols] = df[cols].fillna(0.0)
        dev, test = df[df.split == "dev"], df[df.split == "test"]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(dev[cols], (dev.label == "machine").astype(int))
        w = ScoreWriter(gen_tag, ds, args.name, args.defense)
        # dev scores are in-sample (only used for the evaluation threshold); test scores are out-of-sample
        for part in (dev, test):
            for uid, s in zip(part.uid, clf.predict_proba(part[cols])[:, 1]):
                if uid not in w.done:
                    w.write(uid, s)
        w.close()
        if ds == "vi_long":
            # unseen generators (Vietnamese news, ~200 words): apply the vi_long fusion model as is. The texts
            # carry no watermark, so the key holder's KGW z-score is set to its null mean 0.
            for name in OOD:
                odf = pd.DataFrame(load_ood_rows(name, args.defense))[["uid", "text"]]
                for f in feats:
                    odf[f] = odf.uid.map(load_scores("ood", name, f, args.defense)) if f != "wm_KGW" else 0.0
                odf["log_words"] = np.log1p(odf.text.str.split().str.len())
                odf[cols] = odf[cols].fillna(0.0)
                w = ScoreWriter("ood", name, args.name, args.defense)
                for uid, s in zip(odf.uid, clf.predict_proba(odf[cols])[:, 1]):
                    if uid not in w.done:
                        w.write(uid, s)
                w.close()
        coefs.append(dict(dataset=ds, defense=args.defense,
                          **dict(zip(cols, clf[-1].coef_[0].round(3)))))
        print(f"{ds}: fused {len(cols)} features, dev n={len(dev)}, test n={len(test)}")
    out = OUTPUTS / "tables" / f"fusion_coefs_{args.name}_{gen_tag}_{args.defense}.csv"
    pd.DataFrame(coefs).to_csv(out, index=False)
    print(pd.DataFrame(coefs).to_string(index=False))


if __name__ == "__main__":
    main()
