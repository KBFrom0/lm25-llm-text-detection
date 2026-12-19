"""Paper figures from the results tables (run after src.evaluation.evaluate).

  fig_attack_heatmap.pdf : AUROC of each detector under each attack (adv scenario), no defense vs NormGuard
  fig_length.pdf         : watermark detection rate (TPR @ z>4) short vs long, per attack
  fig_scores_diacritic.pdf: Binoculars score distributions on vi_short — human, machine, machine without
                           diacritics, and the same after NormGuard (the "inversion" finding)

Usage: python -m src.evaluation.figures --gen_model Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.detectors.common import load_scores
from src.utils import DATA, OUTPUTS, ZS_PAIRS, ZS_PRIMARY, read_jsonl

ATTACKS = [
    "none",
    "homoglyph",
    "zero_width",
    "misspelling",
    "diacritic_removal",
    "paraphrase",
]
ATTACK_LABEL = {
    "none": "clean",
    "homoglyph": "homoglyph",
    "zero_width": "zero-width",
    "misspelling": "misspell",
    "diacritic_removal": "no-diacritic",
    "paraphrase": "paraphrase",
}
ZS_METRICS = [
    ("binoculars", "Binoculars"),
    ("fastdetectgpt", "Fast-DetectGPT"),
    ("loglik", "Log-lik."),
    ("logrank", "Log-rank"),
]
PAIR_ORDER = [ZS_PRIMARY] + [t for t in ZS_PAIRS if t != ZS_PRIMARY]


def zs_name(metric, pair=ZS_PRIMARY):
    return f"zs_{metric}_{pair}"


# the primary observer/performer pair (configs/generation.json) gets the plain name; other pairs are tagged
DETECTOR_LABEL = {
    "wm_KGW": "KGW",
    "wm_EWD": "EWD",
    "wm_SWEET": "SWEET",
    "wm_Unbiased": "Unbiased",
}
for _pair in PAIR_ORDER:
    for _m, _lab in ZS_METRICS:
        DETECTOR_LABEL[zs_name(_m, _pair)] = _lab + (
            "" if _pair == ZS_PRIMARY else f" [{ZS_PAIRS[_pair][2]}]"
        )
DETECTOR_LABEL.update(
    {
        "sup_tfidf_clean": "TF-IDF",
        "sup_tfidf_aug": "TF-IDF (aug)",
        "sup_xlm-roberta-base_clean": "XLM-R",
        "sup_xlm-roberta-base_aug": "XLM-R (aug)",
        "sup_phobert-base-v2_clean": "PhoBERT",
        "sup_phobert-base-v2_aug": "PhoBERT (aug)",
        "sup_mage": "MAGE",
        "fusion": "Fusion (ours)",
        "fusion_nowm": "Fusion w/o WM",
        "fusion_loao": "Fusion (held-out attack)",
    }
)


def main_detectors(present, loglik=False, exclude=()):
    """Detectors shown in the main tables/figures, in label order: every non-zero-shot detector, the primary pair's
    zero-shot scores (log-likelihood only on request), and only Binoculars for the other pairs."""
    keep = []
    for d in DETECTOR_LABEL:
        if d not in present or d in exclude:
            continue
        if d.startswith("zs_"):
            if d.startswith("zs_loglik_") and not loglik:
                continue
            if not d.endswith("_" + ZS_PRIMARY) and not d.startswith("zs_binoculars_"):
                continue
        keep.append(d)
    return keep


plt.rcParams.update(
    {"font.size": 8, "font.family": "serif", "axes.titlesize": 8, "pdf.fonttype": 42}
)


def main_rows(res):
    """One AUROC per (dataset, detector, defense, attack): adv scenario; watermark rows use their own algo."""
    r = res[(res.attack == "none") | (res.scenario == "adv")]
    r = r[(r.task == "watermark") | (r.subset == "all_machine")]
    return r[r.detector.isin(DETECTOR_LABEL)]


def fig_attack_heatmap(res, out, datasets=("vi_short", "vi_long")):
    r = main_rows(res)
    r = r[r.dataset.isin(datasets)]
    dets = main_detectors(set(r.detector))
    defenses = [d for d in ("none", "normguard") if d in set(r.defense)]
    fig, axes = plt.subplots(
        len(defenses),
        len(datasets),
        figsize=(7.0, 3.0 * len(defenses)),
        squeeze=False,
        constrained_layout=True,
    )
    for i, dfn in enumerate(defenses):
        for j, ds in enumerate(datasets):
            ax = axes[i][j]
            sub = r[(r.dataset == ds) & (r.defense == dfn)]
            # same rows in every panel (NaN where a detector was not scored), so labels are shared
            mat = sub.pivot_table(
                index="detector", columns="attack", values="auroc"
            ).reindex(index=dets, columns=[a for a in ATTACKS if a in set(sub.attack)])
            im = ax.imshow(mat.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
            for (y, x), v in np.ndenumerate(mat.values):
                if not np.isnan(v):
                    ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=6)
            ax.set_xticks(
                range(mat.shape[1]),
                [ATTACK_LABEL[a] for a in mat.columns]
                if i == len(defenses) - 1
                else [],
                rotation=30,
                ha="right",
            )
            ax.set_yticks(
                range(mat.shape[0]),
                [DETECTOR_LABEL[d] for d in mat.index] if j == 0 else [],
            )
            ax.set_title(f"{ds}  [{'no defense' if dfn == 'none' else 'NormGuard'}]")
    fig.colorbar(im, ax=axes, shrink=0.6, label="AUROC")
    fig.savefig(out / "fig_attack_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_length(res, out):
    r = res[
        (res.task == "watermark")
        & (res.defense == "none")
        & ((res.attack == "none") | (res.scenario == "adv"))
    ]
    if r.empty:
        return
    algos = [a for a in ("KGW", "EWD", "SWEET", "Unbiased") if a in set(r.subset)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    for ax, lang in zip(axes, ("vi", "en")):
        attacks = [
            a for a in ATTACKS if a in set(r[r.dataset.str.startswith(lang)].attack)
        ]
        w = 0.8 / (2 * len(algos))
        for k, algo in enumerate(algos):
            for m, (length, hatch) in enumerate((("short", "//"), ("long", ""))):
                sub = r[
                    (r.dataset == f"{lang}_{length}") & (r.subset == algo)
                ].set_index("attack")
                vals = [sub.acc_pos.get(a, np.nan) for a in attacks]
                ax.bar(
                    np.arange(len(attacks)) + (2 * k + m) * w - 0.4,
                    vals,
                    w,
                    color=f"C{k}",
                    hatch=hatch,
                    label=f"{algo} {length}" if lang == "vi" else None,
                    edgecolor="white",
                    linewidth=0.3,
                )
        ax.set_xticks(
            range(len(attacks)), [ATTACK_LABEL[a] for a in attacks], rotation=20
        )
        ax.set_title({"vi": "Vietnamese", "en": "English"}[lang])
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Watermark TPR (z > 4)")
    fig.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        fontsize=6,
        frameon=False,
    )
    fig.savefig(out / "fig_length.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_scores_diacritic(gen_tag, out, ds="vi_short", det=zs_name("binoculars")):
    meta = {
        r["uid"]: r
        for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")
        if r["split"] == "test"
    }
    s_none, s_ng = (
        load_scores(gen_tag, ds, det, "none"),
        load_scores(gen_tag, ds, det, "normguard"),
    )

    def pick(scores, label, attack):
        return [
            s
            for u, s in scores.items()
            if u in meta and meta[u]["label"] == label and meta[u]["attack"] == attack
        ]

    series = [
        ("human", pick(s_none, "human", "none")),
        ("machine", pick(s_none, "machine", "none")),
        ("machine, no diacritics", pick(s_none, "machine", "diacritic_removal")),
    ]
    if s_ng:
        series.append(("... + NormGuard", pick(s_ng, "machine", "diacritic_removal")))
    fig, ax = plt.subplots(figsize=(2.5, 1.3))
    lo, hi = np.percentile(np.concatenate([s for _, s in series if s]), [1, 99])
    bins = np.linspace(lo, hi, 40)
    for k, (name, s) in enumerate(series):
        ax.hist(
            s,
            bins=bins,
            density=True,
            histtype="step" if k else "stepfilled",
            alpha=1 if k else 0.35,
            color=["grey", "C0", "C3", "C2"][k],
            label=name,
            linewidth=1.1,
        )
    ax.set_xlabel("Binoculars score (higher = more machine-like)")
    ax.set_yticks([])
    ax.legend(
        fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)
    )  # outside: no overlap
    fig.savefig(out / "fig_scores_diacritic.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    out = OUTPUTS / "figures" / gen_tag
    out.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(OUTPUTS / "tables" / f"results_{gen_tag}.csv")
    fig_attack_heatmap(res, out)
    fig_length(res, out)
    fig_scores_diacritic(gen_tag, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
