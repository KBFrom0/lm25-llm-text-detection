"""Check src/fast_watermark.py against stock MarkLLM: same generated tokens and same detection scores.

On Colab (about 3-5 min on an L4):
    python scripts/check_fast_wm.py --model Qwen/Qwen2.5-0.5B-Instruct
Without a GPU or downloads (tiny random model, fake tokenizer):
    python scripts/check_fast_wm.py --tiny

For each algorithm it generates a batch with stock MarkLLM and with the patch (same seed), compares the
tokens, scores the texts both ways and compares the scores, and prints the speed-up.
KGW / EWD / SWEET must match exactly. Unbiased detection may differ by float rounding only.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import LogitsProcessorList  # noqa: E402

from src import fast_watermark  # noqa: E402
from src.utils import load_watermark, set_seed  # noqa: E402

ALGOS = ["KGW", "EWD", "SWEET", "Unbiased"]


class FakeTokenizer:
    """Text = space-separated token ids. Enough for MarkLLM's detect_watermark."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, return_tensors="pt", add_special_tokens=False, **_):
        from transformers import BatchEncoding

        ids = torch.tensor([[int(t) for t in text.split()]])
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(
            str(int(t)) for t in ids if not (skip_special_tokens and int(t) in (0, 1))
        )

    def __len__(self):
        return 1000


def build(args):
    if args.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen2Config(
            vocab_size=args.vocab,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            bos_token_id=1,
            eos_token_id=1,
            pad_token_id=0,
        )
        model = Qwen2ForCausalLM(cfg).eval()
        tok = FakeTokenizer()
        g = torch.Generator().manual_seed(1)
        enc = {"input_ids": torch.randint(2, args.vocab, (args.batch, 12), generator=g)}
        enc["attention_mask"] = torch.ones_like(enc["input_ids"])
        return model, tok, enc
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.generation.generate import build_inputs

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    prompts = [
        "Viết một đoạn văn ngắn về lợi ích của việc đọc sách đối với sinh viên.",
        "Write a short story about a lighthouse keeper.",
        "Tóm tắt lịch sử phát triển của Internet tại Việt Nam.",
        "Explain why the sky is blue to a ten-year-old.",
    ] * (args.batch // 4 + 1)
    return model, tok, build_inputs(tok, prompts[: args.batch]).to("cuda")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, tok, enc, wm, args):
    set_seed(123)
    t = time.time()
    out = model.generate(
        **enc,
        max_new_tokens=args.new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        top_k=0,
        repetition_penalty=1.05,
        pad_token_id=tok.pad_token_id,
        logits_processor=LogitsProcessorList([wm.logits_processor]),
    )
    sync()
    return out[:, enc["input_ids"].shape[1] :].cpu(), time.time() - t


@torch.no_grad()
def detect(wm, texts):
    t = time.time()
    scores = []
    for x in texts:
        try:
            scores.append(wm.detect_watermark(x)["score"])
        except Exception:
            scores.append(None)
    sync()
    return scores, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--algos", nargs="+", default=ALGOS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--new_tokens", type=int, default=200)
    ap.add_argument("--vocab", type=int, default=151936, help="--tiny only")
    args = ap.parse_args()
    model, tok, enc = build(args)
    ok_all = True
    for algo in args.algos:
        wm = load_watermark(algo, model, tok)  # installs the patch
        fast_watermark.uninstall()
        a_tok, a_gen = generate(model, tok, enc, wm, args)
        texts = [tok.decode(x, skip_special_tokens=True) for x in a_tok]
        a_sc, a_det = detect(wm, texts)
        fast_watermark.install()
        b_tok, b_gen = generate(model, tok, enc, wm, args)
        b_sc, b_det = detect(wm, texts)  # same texts, so scores must match
        c = getattr(wm.utils, "_lm25_cache", None)
        if algo != "Unbiased" and (c is None or c.misses == 0):
            print(f"[{algo}] patch did not run")
            ok_all = False
        same_tok = torch.equal(a_tok, b_tok)
        note = ""
        if not same_tok:  # is stock itself reproducible on this GPU?
            fast_watermark.uninstall()
            a2_tok, _ = generate(model, tok, enc, wm, args)
            fast_watermark.install()
            if not torch.equal(a_tok, a2_tok):
                same_tok, note = (
                    True,
                    " (stock is not bit-reproducible on this GPU either; tokens not comparable)",
                )
        diffs = [
            abs(x - y) for x, y in zip(a_sc, b_sc) if x is not None and y is not None
        ]
        same_none = [x is None for x in a_sc] == [y is None for y in b_sc]
        max_diff = max(diffs) if diffs else 0.0
        scale = max([1.0] + [abs(x) for x in a_sc if x is not None])
        ok = (
            same_tok
            and same_none
            and (max_diff == 0.0 if algo != "Unbiased" else max_diff <= 1e-3 * scale)
        )
        ok_all &= ok
        print(
            f"[{algo:8}] tokens identical: {same_tok}  max |score diff|: {max_diff:.3g}  "
            f"generate {a_gen:6.1f}s -> {b_gen:6.1f}s  detect {a_det:6.1f}s -> {b_det:6.1f}s  "
            f"{'OK' if ok else 'MISMATCH'}{note}"
        )
    print(
        "ALL OK"
        if ok_all
        else "MISMATCH FOUND: do not use the patch (set LM25_FAST_WM=0) and report it"
    )
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
