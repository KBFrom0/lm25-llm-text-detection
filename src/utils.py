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
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
MARKLLM_DIR = ROOT / "third_party" / "MarkLLM"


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
