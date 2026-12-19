"""Zero-shot statistical detectors computed from one forward pass of two related LMs.

observer M1 (base LM) and performer M2 (instruct LM), as in Binoculars (Hans et al., 2024).
All stored scores follow "higher => machine":
  loglik        mean log p_M2(x_t)                                   (Gehrmann et al., 2019; Solaiman et al., 2019)
  logrank       -mean log rank_M2(x_t)                               (GLTR-style)
  neg_entropy   -mean entropy of p_M2                                 (Gehrmann et al., 2019)
  fastdetectgpt analytic sampling discrepancy, sampling=M1, scoring=M2 (Bao et al., 2024)
  binoculars    -(log PPL_M2 / X-PPL_{M1,M2})                         (Hans et al., 2024)

Usage: python -m src.detectors.zeroshot --gen_model Qwen/Qwen2.5-7B-Instruct --pair gemma-2-2b [--defense normguard]
       (--pair is a key of src.utils.ZS_PAIRS; --observer/--performer override it)
"""

import argparse

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.detectors.common import ScoreWriter, cross_generator_scores, load_rows
from src.utils import CONFIG, ZS_PAIRS, ZS_PRIMARY, get_device, ood_tag

METRICS = ["loglik", "logrank", "neg_entropy", "fastdetectgpt", "binoculars"]


def _token_stats(lo, lp, target):
    """Per-token statistics for one sequence chunk; lo/lp: [T, V] logits, target: [T]."""
    logq = F.log_softmax(lp.float(), -1)  # scoring / performer log-probs
    p_obs = F.softmax(lo.float(), -1)  # observer / sampling probs
    ll = logq.gather(-1, target[:, None]).squeeze(-1)
    mean_ref = (p_obs * logq).sum(-1)
    return dict(
        ll=ll,
        logrank=((logq > ll[:, None]).sum(-1) + 1).float().log(),
        ent=-(logq.exp() * logq).sum(-1),
        x_ent=-mean_ref,  # cross-entropy observer -> performer
        mean_ref=mean_ref,
        var_ref=(p_obs * logq.pow(2)).sum(-1) - mean_ref.pow(2),
    )


@torch.no_grad()
def score_texts(
    texts,
    tok,
    observer,
    performer,
    max_len=CONFIG["detection"]["zs_max_len"],
    chunk=128,
):
    enc = tok(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len
    ).to(observer.device)
    lo_all = observer(**enc).logits
    lp_all = performer(**enc).logits
    out = {m: [] for m in METRICS}
    for b in range(len(texts)):
        n = int(enc["attention_mask"][b].sum()) - 1  # number of predicted tokens
        if n < 1:
            for m in METRICS:
                out[m].append(0.0)
            continue
        target = enc["input_ids"][b, 1 : n + 1]
        # float32 over a 152k vocabulary is large, so process positions in chunks
        parts = [
            _token_stats(
                lo_all[b, s : min(s + chunk, n)],
                lp_all[b, s : min(s + chunk, n)],
                target[s : min(s + chunk, n)],
            )
            for s in range(0, n, chunk)
        ]
        st = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        out["loglik"].append(st["ll"].mean().item())
        out["logrank"].append(-st["logrank"].mean().item())
        out["neg_entropy"].append(-st["ent"].mean().item())
        out["fastdetectgpt"].append(
            (
                (st["ll"] - st["mean_ref"]).sum()
                / st["var_ref"].sum().clamp(min=1e-6).sqrt()
            ).item()
        )
        out["binoculars"].append(-((-st["ll"].mean()) / st["x_ent"].mean()).item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gen_model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="selects the generated pool",
    )
    ap.add_argument("--pair", default=ZS_PRIMARY, choices=list(ZS_PAIRS))
    ap.add_argument("--observer", default=None)
    ap.add_argument("--performer", default=None)
    ap.add_argument(
        "--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"]
    )
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--defense", default="none")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument(
        "--ood",
        action="store_true",
        help="score data/processed/ood_*.jsonl instead of the pool",
    )
    ap.add_argument(
        "--no_reuse",
        action="store_true",
        help="do not reuse scores of identical texts from other generators",
    )
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    args.observer = args.observer or ZS_PAIRS[args.pair][0]
    args.performer = args.performer or ZS_PAIRS[args.pair][1]
    suffix = args.observer.split("/")[-1]

    tok = AutoTokenizer.from_pretrained(args.performer)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    device = get_device()
    # Gemma-2 soft-caps attention logits, which only the eager attention implementation applies
    extra = (
        dict(attn_implementation="eager") if "gemma-2" in args.observer.lower() else {}
    )
    observer = (
        AutoModelForCausalLM.from_pretrained(
            args.observer, dtype=torch.bfloat16, **extra
        )
        .to(device)
        .eval()
    )
    performer = (
        AutoModelForCausalLM.from_pretrained(
            args.performer, dtype=torch.bfloat16, **extra
        )
        .to(device)
        .eval()
    )

    if args.ood:
        from src.detectors.common import load_ood_rows

        jobs = [
            (name, load_ood_rows(name, args.defense))
            for name in ("ood_sailor", "ood_gemma", "ood_iccies")
        ]
        gen_tag = ood_tag(gen_tag)
    else:
        jobs = [
            (ds, load_rows(gen_tag, ds, args.splits, args.defense))
            for ds in args.datasets
        ]

    for ds, rows in jobs:
        writers = {
            m: ScoreWriter(gen_tag, ds, f"zs_{m}_{suffix}", args.defense)
            for m in METRICS
        }
        # human texts and OOD sets are identical for every generator: reuse their scores (same pair) instead
        # of re-running both models on them (--no_reuse to disable)
        if not args.no_reuse:
            reused = 0
            for m, w in writers.items():
                prev = cross_generator_scores(
                    gen_tag, ds, f"zs_{m}_{suffix}", args.defense
                )
                for r in rows:
                    s = prev.get((r["uid"], r["text"]))
                    if s is not None and r["uid"] not in w.done:
                        w.write(r["uid"], s)
                        reused += 1
                w.f.flush()
            if reused:
                print(
                    f"{ds}: reused {reused // len(METRICS)} texts scored for other generators",
                    flush=True,
                )
        # every writer must see the rows itself, so each metric file gets the reused (unchanged-text) scores
        todo = {r["uid"]: r for w in writers.values() for r in w.todo(rows)}
        todo = sorted(todo.values(), key=lambda r: len(r["text"]))
        for start in tqdm(
            range(0, len(todo), args.batch_size), desc=f"zeroshot/{ds}/{args.defense}"
        ):
            batch = todo[start : start + args.batch_size]
            scores = score_texts([r["text"] for r in batch], tok, observer, performer)
            for m, w in writers.items():
                for r, s in zip(batch, scores[m]):
                    if r["uid"] not in w.done:
                        w.write(r["uid"], s)
        for w in writers.values():
            w.close()


if __name__ == "__main__":
    main()
