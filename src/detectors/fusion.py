"""Proposed hybrid detector: logistic-regression fusion of watermark, zero-shot and supervised evidence.

Features per text (all "higher => machine"):
  wm_KGW (z; shares key with EWD/SWEET), zs_binoculars, zs_fastdetectgpt, supervised P(machine), log #words
Trained on the dev split (clean + attacked texts, humans and machines alike), applied to the test split.
A deployer who owns the watermark key gets watermark evidence when present, and falls back to the
model-agnostic detectors when the text is unwatermarked or the watermark was destroyed.

--holdout_attack (leave-one-attack-out, "fusion_loao"): for every attack A, a fusion model is trained on dev
texts that are clean or carry any *other* attack, and scores the clean texts and the texts with attack A
(file "<name>@<A>"). Clean text is always available to a deployer, so it stays in training; attack A is never
seen. evaluate.py keeps, from each "<name>@<A>", the rows of attack A and reports them as "<name>"; threshold and
human texts come from the same model, so the comparison is within one model. Use a supervised feature trained on
clean text only (--sup sup_xlm-roberta-base_clean), otherwise the attack leaks in through the attack-aware
classifier.

Usage: python -m src.detectors.fusion --gen_model Qwen/Qwen2.5-7B-Instruct [--sup sup_xlm-roberta-base_aug]
       python -m src.detectors.fusion --gen_model Qwen/Qwen2.5-7B-Instruct --holdout_attack \
              --sup sup_xlm-roberta-base_clean --name fusion_loao
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.detectors.common import ScoreWriter, load_ood_rows, load_rows, load_scores
from src.detectors.supervised import OOD
from src.utils import OUTPUTS, ZS_PRIMARY, ood_tag


def new_model():
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
    )


def write_scores(writer, part, clf, cols):
    if len(part):
        for uid, s in zip(part.uid, clf.predict_proba(part[cols])[:, 1]):
            if uid not in writer.done:
                writer.write(uid, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"]
    )
    ap.add_argument("--zs_suffix", default=ZS_PRIMARY)
    ap.add_argument("--sup", default="sup_xlm-roberta-base_aug")
    ap.add_argument("--defense", default="none")
    ap.add_argument(
        "--name",
        default=None,
        help="default: fusion (fusion_loao with --holdout_attack)",
    )
    ap.add_argument(
        "--no_wm", action="store_true", help="ablation: drop watermark features"
    )
    ap.add_argument(
        "--no_sup", action="store_true", help="ablation: drop supervised feature"
    )
    ap.add_argument(
        "--holdout_attack",
        action="store_true",
        help="leave-one-attack-out training (see docstring)",
    )
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    name = args.name or ("fusion_loao" if args.holdout_attack else "fusion")

    feats = ["zs_binoculars_" + args.zs_suffix, "zs_fastdetectgpt_" + args.zs_suffix]
    if not args.no_wm:
        feats = ["wm_KGW"] + feats
    if not args.no_sup:
        feats.append(args.sup)

    coefs = []
    for ds in args.datasets:
        rows = load_rows(gen_tag, ds, ("dev", "test"), args.defense)
        df = pd.DataFrame(rows)[["uid", "split", "label", "attack", "text"]]
        for f in feats:
            s = load_scores(gen_tag, ds, f, args.defense)
            if not s:
                raise RuntimeError(
                    f"missing score file for {f} on {ds} [{args.defense}]"
                )
            df[f] = df.uid.map(s)
        df["log_words"] = np.log1p(df.text.str.split().str.len())
        cols = feats + ["log_words"]
        df[cols] = df[cols].fillna(0.0)
        dev, test = df[df.split == "dev"], df[df.split == "test"]
        y = lambda d: (d.label == "machine").astype(int)
        if args.holdout_attack:
            attacks = sorted(a for a in df.attack.unique() if a != "none")
            for attack in attacks:
                train = dev[dev.attack != attack]
                clf = new_model().fit(train[cols], y(train))
                w = ScoreWriter(gen_tag, ds, f"{name}@{attack}", args.defense)
                keep = lambda d: d[d.attack.isin(("none", attack))]
                write_scores(
                    w, keep(dev), clf, cols
                )  # clean dev rows give the threshold
                write_scores(w, keep(test), clf, cols)
                w.close()
                coefs.append(
                    dict(
                        dataset=ds,
                        defense=args.defense,
                        held_out=attack,
                        **dict(zip(cols, clf[-1].coef_[0].round(3))),
                    )
                )
            print(f"{ds}: leave-one-attack-out fusion, {len(attacks)} held-out attacks")
            continue

        w = ScoreWriter(gen_tag, ds, name, args.defense)
        clf = new_model().fit(dev[cols], y(dev))
        # dev scores are in-sample (only used for the evaluation threshold); test scores are out-of-sample
        write_scores(w, dev, clf, cols)
        write_scores(w, test, clf, cols)
        w.close()
        if ds == "vi_long":
            # unseen generators (Vietnamese news): apply the vi_long fusion model as is. The texts carry no
            # watermark, so the key holder's KGW z-score is set to its null mean 0. Note: the external texts are
            # ~200 words, shorter than vi_long since v2, so the log-length feature is out of its training range.
            otag = ood_tag(gen_tag)
            for oname in OOD:
                odf = pd.DataFrame(load_ood_rows(oname, args.defense))[["uid", "text"]]
                for f in feats:
                    odf[f] = (
                        odf.uid.map(load_scores(otag, oname, f, args.defense))
                        if f != "wm_KGW"
                        else 0.0
                    )
                odf["log_words"] = np.log1p(odf.text.str.split().str.len())
                odf[cols] = odf[cols].fillna(0.0)
                ow = ScoreWriter(otag, oname, name, args.defense)
                write_scores(ow, odf, clf, cols)
                ow.close()
        coefs.append(
            dict(
                dataset=ds,
                defense=args.defense,
                **dict(zip(cols, clf[-1].coef_[0].round(3))),
            )
        )
        print(f"{ds}: fused {len(cols)} features, dev n={len(dev)}, test n={len(test)}")
    out = OUTPUTS / "tables" / f"fusion_coefs_{name}_{gen_tag}_{args.defense}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coefs).to_csv(out, index=False)
    print(pd.DataFrame(coefs).to_string(index=False))


if __name__ == "__main__":
    main()
