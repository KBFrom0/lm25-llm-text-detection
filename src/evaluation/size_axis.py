"""Model-size axis (as in Uchendu, 2026): how detection changes with the generator size.

Reads outputs/tables/results_<gen>.csv for every generator given and writes
  outputs/tables/size_axis.csv          long format: generator, size, dataset, detector, clean / attacked metrics
  outputs/tables/size_axis.tex          AUROC (clean) per detector and size, short vs long (mean over vi + en)
  outputs/tables/size_axis_attacked.tex mean AUROC over attacks (adv scenario, no defense), incl. fusion_loao
  outputs/figures/fig_size_axis.pdf     the same as lines, plus watermark TPR

Usage: python -m src.evaluation.size_axis --gen_models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
           Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation.figures import DETECTOR_LABEL, zs_name
from src.utils import OUTPUTS

SHOW = [
    "wm_KGW",
    "wm_Unbiased",
    zs_name("binoculars"),
    zs_name("fastdetectgpt"),
    "zs_binoculars_Qwen2.5-0.5B",
    "sup_xlm-roberta-base_aug",
    "fusion",
]


def size_of(tag):
    m = re.search(r"(\d+(?:\.\d+)?)B", tag)
    return float(m.group(1)) if m else float("nan")


def collect(gen_models):
    rows = []
    for gen in gen_models:
        tag = gen.split("/")[-1]
        p = OUTPUTS / "tables" / f"results_{tag}.csv"
        if not p.exists():
            print(f"skip {tag}: {p} missing")
            continue
        r = pd.read_csv(p)
        r = r[
            (r.defense == "none")
            & ((r.task == "watermark") | (r.subset == "all_machine"))
        ]
        clean = r[r.attack == "none"].set_index(["dataset", "detector"])
        adv = (
            r[(r.attack != "none") & (r.scenario == "adv")]
            .groupby(["dataset", "detector"])
            .auroc.mean()
        )
        for key in sorted(set(clean.index) | set(adv.index)):
            c = clean.loc[key] if key in clean.index else None
            rows.append(
                dict(
                    generator=tag,
                    size=size_of(tag),
                    dataset=key[0],
                    detector=key[1],
                    auroc=None if c is None else c.auroc,
                    tpr=None if c is None else c.acc_pos,
                    auroc_attacked=adv.get(key),
                )
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_models", nargs="+", required=True)
    args = ap.parse_args()
    df = collect(args.gen_models)
    if df.empty:
        return
    df["length"] = df.dataset.str.split("_").str[1]
    (OUTPUTS / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUTS / "tables" / "size_axis.csv", index=False)

    sizes = sorted(df["size"].unique())
    for metric, fname, show in (
        ("auroc", "size_axis.tex", SHOW),
        ("auroc_attacked", "size_axis_attacked.tex", SHOW + ["fusion_loao"]),
    ):
        dets = [d for d in show if d in set(df.detector)]
        tex = size_table(df, dets, sizes, metric)
        (OUTPUTS / "tables" / fname).write_text(tex, encoding="utf-8")
        print(f"--- {fname}\n{tex}")
    dets = [d for d in SHOW if d in set(df.detector)]
    plot(df, dets, sizes)


def size_table(df, dets, sizes, metric):
    g = (
        df[df.detector.isin(dets)]
        .groupby(["detector", "length", "size"])[metric]
        .mean()
    )
    head = (
        " & "
        + " & ".join(
            f"\\multicolumn{{{len(sizes)}}}{{c}}{{{L}}}" for L in ("short", "long")
        )
        + " \\\\"
    )
    sub = " & " + " & ".join([f"{s:g}B" for s in sizes] * 2) + " \\\\"
    lines = [
        "\\begin{tabular}{l" + "c" * 2 * len(sizes) + "}",
        "\\toprule",
        head,
        sub,
        "\\midrule",
    ]
    for d in dets:
        cells = [g.get((d, L, s)) for L in ("short", "long") for s in sizes]
        lines.append(
            DETECTOR_LABEL.get(d, d)
            + " & "
            + " & ".join(
                "--" if c is None or pd.isna(c) else f"{c:.2f}".replace("0.", ".", 1)
                for c in cells
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def plot(df, dets, sizes):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, L in zip(axes, ("short", "long")):
        for k, d in enumerate(dets):
            s = df[(df.detector == d) & (df.length == L)].groupby("size")
            metric = "tpr" if d.startswith("wm_") else "auroc"
            ax.plot(
                s[metric].mean().index,
                s[metric].mean().values,
                marker="o",
                ms=3,
                color=f"C{k}",
                label=DETECTOR_LABEL.get(d, d) + (" (TPR)" if metric == "tpr" else ""),
            )
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{s:g}B" for s in sizes])
        ax.set_title(f"{L} texts (mean of vi + en)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("AUROC / watermark TPR")
    fig.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        fontsize=6,
        frameon=False,
    )
    (OUTPUTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUTS / "figures" / "fig_size_axis.pdf", bbox_inches="tight")
    print(
        "->",
        OUTPUTS / "tables" / "size_axis.csv",
        OUTPUTS / "figures" / "fig_size_axis.pdf",
    )


if __name__ == "__main__":
    main()
