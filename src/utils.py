"""Shared helpers: project paths, seeding, jsonl I/O, MarkLLM loading."""

import contextlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# LM25_DATA / LM25_OUTPUTS let a run keep its data elsewhere (e.g. Google Drive on Colab)
DATA = Path(os.environ.get("LM25_DATA", ROOT / "data"))
OUTPUTS = Path(os.environ.get("LM25_OUTPUTS", ROOT / "outputs"))
MARKLLM_DIR = Path(os.environ.get("LM25_MARKLLM", ROOT / "third_party" / "MarkLLM"))
CONFIG = json.loads((ROOT / "configs" / "generation.json").read_text(encoding="utf-8"))

# Zero-shot detectors need an observer (base) / performer (instruct) pair sharing a tokenizer.
# tag (= observer basename, used in score file names) -> (observer, performer, short label)
# Gemma-2 and Llama-3.2 are other model families than the Qwen generators, so the detector is blind to the
# generator as in Uchendu (2026), who used Falcon; the Qwen pair is kept as a same-family reference.
ZS_PAIRS = {
    "gemma-2-2b": ("google/gemma-2-2b", "google/gemma-2-2b-it", "Gemma-2"),
    "Llama-3.2-1B": (
        "meta-llama/Llama-3.2-1B",
        "meta-llama/Llama-3.2-1B-Instruct",
        "Llama-3.2",
    ),
    "Qwen2.5-0.5B": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen"),
}
ZS_PRIMARY = os.environ.get("LM25_ZS_PRIMARY", CONFIG["detection"]["zs_primary"])


def ood_tag(gen_tag: str) -> str:
    """Score folder for the external test sets. Supervised/fusion scores depend on the generator the detector
    was trained on, so every generator gets its own folder."""
    return f"ood_{gen_tag}"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def repair_jsonl_tail(path) -> None:
    """Cut a half-written last line (run interrupted mid-write) so appending and reading work again."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        with open(path, "r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def write_jsonl(rows, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@contextlib.contextmanager
def _in_markllm_dir():
    # MarkLLM resolves its configs and model files relative to its repo root.
    prev = os.getcwd()
    os.chdir(MARKLLM_DIR)
    try:
        yield
    finally:
        os.chdir(prev)


def load_watermark(algorithm: str, model, tokenizer, **gen_kwargs):
    """Load a MarkLLM watermark (e.g. 'KGW', 'Unbiased', 'UPV') around a HF model."""
    if str(MARKLLM_DIR) not in sys.path:
        sys.path.insert(0, str(MARKLLM_DIR))
    from utils.transformers_config import TransformersConfig
    from watermark.auto_watermark import AutoWatermark

    config = TransformersConfig(
        model=model,
        tokenizer=tokenizer,
        vocab_size=model.config.vocab_size,
        device=model.device,
        **gen_kwargs,
    )
    from src.fast_watermark import install as _install_fast_wm

    _install_fast_wm()  # batched/cached hot paths; same outputs (LM25_FAST_WM=0 disables)
    with _in_markllm_dir():
        wm = AutoWatermark.load(
            algorithm,
            algorithm_config=f"config/{algorithm}.json",
            transformers_config=config,
        )
    if algorithm == "Unbiased":
        # MarkLLM draws Unbiased's secret key from the global `random` state on every load
        # (and ignores the "key" field of its config), so generator and detector would never share
        # a key. Derive it deterministically from the config key instead.
        key = wm.config.config_dict["key"]
        wm.config.hash_key = random.Random(key).getrandbits(1024).to_bytes(128, "big")
    return wm
