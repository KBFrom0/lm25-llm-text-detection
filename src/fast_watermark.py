"""Faster drop-in replacements for MarkLLM's watermark hot paths (KGW, EWD, SWEET, Unbiased).

Why: stock MarkLLM handles one sequence (and, in detection, one token) at a time. Every decoding step
loops over the batch in Python and, per row, calls .item() (a GPU sync), re-seeds a generator and runs
torch.randperm over the whole vocabulary. Detection repeats that randperm for every token of every text.
That cost does not shrink with the model, which is why Qwen2.5-0.5B took as long as 7B.

What changes, and why the results are the same:
  * KGW / EWD / SWEET (prefix_length tokens -> seed -> randperm): the greenlist depends only on the seed,
    so we keep greenlist masks in an LRU cache keyed by the seed. A cache miss runs exactly the same
    `rng.manual_seed(seed); torch.randperm(V, generator=rng)` call as MarkLLM, on the same device, so every
    mask, every biased logit, every generated token and every z-score is identical to stock MarkLLM.
    Per step there is one GPU->CPU transfer for the whole batch instead of one per row.
  * Detection scores all tokens of a text in one gather instead of one randperm + sync per token.
  * Unbiased: seeds for the whole batch / all positions come from one CPU transfer (identical bytes and
    hashes); the per-position permutations are still drawn one by one with their own generator (they are
    keyed by a 5-token context, so caching would rarely hit), but detection reweights positions in
    chunks instead of one at a time. Reweighting is row-wise, so values match stock up to GPU float
    rounding in batched kernels.

Disable with LM25_FAST_WM=0. Cache size (masks per algorithm, one byte per vocabulary entry, ~150 KB each for Qwen):
LM25_GREEN_CACHE (default 4096, about 0.6 GB of GPU memory per algorithm at most).
Check against stock MarkLLM on a GPU with:  python scripts/check_fast_wm.py

Parts of this file adapt MarkLLM (THU-BPM, Apache-2.0).
"""

import os
from collections import OrderedDict

import numpy as np
import torch

CACHE_SIZE = int(os.environ.get("LM25_GREEN_CACHE", "4096"))
UNBIASED_CHUNK = int(os.environ.get("LM25_UNBIASED_CHUNK", "64"))
_INSTALLED = False


# ----------------------------------------------------------------------------- greenlist cache
class GreenCache:
    """seed -> bool mask over the vocabulary, built with MarkLLM's exact randperm call."""

    def __init__(self, utils, size=CACHE_SIZE):
        self.utils = utils
        self.size = size
        self.vocab = utils.config.vocab_size
        self.green = int(utils.config.vocab_size * utils.config.gamma)
        self.device = utils.config.device
        self.masks = OrderedDict()
        self.hits = self.misses = 0

    def mask(self, seed: int) -> torch.Tensor:
        m = self.masks.get(seed)
        if m is not None:
            self.masks.move_to_end(seed)
            self.hits += 1
            return m
        self.misses += 1
        self.utils.rng.manual_seed(seed)
        perm = torch.randperm(self.vocab, device=self.device, generator=self.utils.rng)
        m = torch.zeros(self.vocab, dtype=torch.bool, device=self.device)
        m[perm[: self.green]] = True
        self.masks[seed] = m
        if len(self.masks) > self.size:
            self.masks.popitem(last=False)
        return m


def _cache(utils) -> GreenCache:
    c = getattr(utils, "_lm25_cache", None)
    if c is None:
        c = utils._lm25_cache = GreenCache(utils)
    return c


# ----------------------------------------------------------------------------- seeds (pure python ints)
def _kgw_seed_fn(utils):
    """Returns seed(prefix_tokens) reproducing KGWUtils._get_greenlist_ids_left, or None if unsupported."""
    cfg = utils.config
    if cfg.window_scheme != "left":
        return None
    prf = utils.prf.tolist()
    V, key, pl = cfg.vocab_size, cfg.hash_key, cfg.prefix_length
    scheme = cfg.f_scheme

    def f(toks):  # toks = the last `pl` tokens, oldest first
        if scheme == "time":
            r = 1
            for t in toks:
                r *= t
            return prf[r % V]
        if scheme == "additive":
            return prf[sum(toks) % V]
        if scheme == "skip":
            return prf[toks[0]]  # input_ids[-prefix_length]
        if scheme == "min":
            return min(prf[t] for t in toks)
        raise ValueError(scheme)

    if scheme not in ("time", "additive", "skip", "min"):
        return None
    return lambda toks: (key * int(f(toks))) % V


def _prev_token_seed_fn(utils):
    """EWDUtils / SWEETUtils._seed_rng: hash_key * (product of last pl tokens % V)."""
    V, key = utils.config.vocab_size, utils.config.hash_key

    def seed(toks):
        r = 1
        for t in toks:
            r *= t
        return key * (r % V)

    return seed


def _seed_fn(utils):
    fn = getattr(utils, "_lm25_seed_fn", "unset")
    if fn == "unset":
        fn = (
            _kgw_seed_fn(utils) if hasattr(utils, "prf") else _prev_token_seed_fn(utils)
        )
        utils._lm25_seed_fn = fn
    return fn


# ----------------------------------------------------------------------------- generation
def _batch_green_mask(utils, input_ids):
    pl = utils.config.prefix_length
    tails = input_ids[:, -pl:].tolist()  # one sync for the whole batch
    seed, cache = _seed_fn(utils), _cache(utils)
    return torch.stack([cache.mask(seed(t)) for t in tails])


def _make_call(original, use_entropy):
    def __call__(self, input_ids, scores):
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores
        if _seed_fn(self.utils) is None or scores.shape[-1] != self.config.vocab_size:
            return original(self, input_ids, scores)
        mask = _batch_green_mask(self.utils, input_ids)
        if use_entropy:  # SWEET: only bias high-entropy steps
            raw_probs = torch.softmax(scores, dim=-1)
            ent = -torch.where(
                raw_probs > 0, raw_probs * raw_probs.log(), raw_probs.new([0.0])
            ).sum(dim=-1)
            mask = mask * (ent > self.config.entropy_threshold).view(-1, 1)
        # same values as MarkLLM's  scores[mask] = scores[mask] + delta
        return torch.where(mask, scores + self.config.delta, scores)

    return __call__


# ----------------------------------------------------------------------------- detection
def _green_flags(utils, input_ids):
    """flags[idx - pl] = (input_ids[idx] in greenlist(input_ids[:idx])) for idx in [pl, len)."""
    pl = utils.config.prefix_length
    ids = input_ids.tolist()
    seed, cache = _seed_fn(utils), _cache(utils)
    seeds = [seed(ids[i - pl : i]) for i in range(pl, len(ids))]
    uniq = {s: k for k, s in enumerate(dict.fromkeys(seeds))}
    masks = torch.stack([cache.mask(s) for s in uniq])  # [U, V]
    rows = torch.tensor([uniq[s] for s in seeds], device=masks.device)
    toks = torch.tensor(ids[pl:], device=masks.device)
    return masks[rows, toks].tolist()


def _too_short():
    return ValueError("Must have at least 1 token to score after ")


def _kgw_score(self, input_ids):
    pl = self.config.prefix_length
    n = len(input_ids) - pl
    if n < 1:
        raise ValueError(
            f"Must have at least 1 token to score after the first min_prefix_len={pl} tokens "
            "required by the seeding scheme."
        )
    flags = _green_flags(self, input_ids)
    z = self._compute_z_score(sum(flags), n)
    return z, [-1] * pl + [int(f) for f in flags]


def _ewd_score(self, input_ids, entropy_list):
    pl = self.config.prefix_length
    if len(input_ids) - pl < 1:
        raise _too_short()
    green_token_flags = [-1] * pl + [int(f) for f in _green_flags(self, input_ids)]
    weights = self._get_weight_from_entropy(entropy_list)
    green_token_count = sum(
        weights[i] for i in range(len(green_token_flags)) if green_token_flags[i] == 1
    )
    z = self._compute_z_score(green_token_count, weights[pl:])
    return z, green_token_flags, weights


def _sweet_score(self, input_ids, entropy_list):
    pl = self.config.prefix_length
    thr = self.config.entropy_threshold
    num_tokens_scored = (
        len(input_ids) - pl - len([e for e in entropy_list[pl:] if e <= thr])
    )
    if num_tokens_scored < 1:
        raise _too_short()
    green_token_flags = [-1] * pl + [int(f) for f in _green_flags(self, input_ids)]
    weights = [-1] * pl + [
        1 if entropy_list[i] > thr else 0 for i in range(pl, len(input_ids))
    ]
    green_token_count = sum(
        1
        for i in range(len(green_token_flags))
        if green_token_flags[i] == 1 and weights[i] == 1
    )
    return (
        self._compute_z_score(green_token_count, num_tokens_scored),
        green_token_flags,
        weights,
    )


def _wrap_score(fast, original):
    def score_sequence(self, *args, **kwargs):
        if _seed_fn(self) is None:
            return original(self, *args, **kwargs)
        return fast(self, *args, **kwargs)

    return score_sequence


# ----------------------------------------------------------------------------- Unbiased
def _context_codes(cfg, rows):
    """rows: int64 numpy [B, T]. Same bytes as UnbiasedUtils._extract_context_code per row."""
    if cfg.prefix_length == 0:
        return [rows[i].tobytes() for i in range(rows.shape[0])]
    return [rows[i, -cfg.prefix_length :].tobytes() for i in range(rows.shape[0])]


def _unb_get_seed_for_cipher(self, input_ids):
    cols = (
        input_ids
        if self.config.prefix_length == 0
        else input_ids[:, -self.config.prefix_length :]
    )
    codes = _context_codes(
        self.config, cols.detach().cpu().numpy()
    )  # one transfer for the batch
    mask, seeds = zip(*[(c in self.cc_history, self._get_rng_seed(c)) for c in codes])
    return mask, seeds


def _unb_score(self, text):
    """UnbiasedUtils.score_sequence with the per-token loop done in chunks of positions."""
    import torch.nn.functional as F  # noqa: F401  (kept for parity with MarkLLM)

    n = self.config.n_grid
    dist = [float(i) / n for i in range(n + 1)]
    batch_query = self._from_grid([0.0], dist)

    inputs = self.config.generation_tokenizer(
        text, return_tensors="pt", add_special_tokens=False
    ).to(self.config.device)
    full_input_ids = inputs["input_ids"]
    dev = self.config.generation_model.device
    input_ids = inputs["input_ids"][..., :-1].to(dev)
    attention_mask = inputs["attention_mask"][..., :-1].to(dev)
    labels = inputs["input_ids"][..., self.config.prefix_length :].to(dev)

    outputs = self.config.generation_model(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    )
    logits = outputs.logits
    old_logits = torch.clone(logits)
    new_logits = torch.clone(logits)

    pl = self.config.prefix_length
    ids_np = input_ids[0].detach().cpu().numpy()
    positions = list(range(pl - 1, logits.size(1) - 1))
    # same context bytes as _extract_context_code(input_ids[:, :i+1][0])
    codes = [
        ids_np[: i + 1].tobytes() if pl == 0 else ids_np[: i + 1][-pl:].tobytes()
        for i in positions
    ]
    hist = [c in self.cc_history for c in codes]
    seeds = [self._get_rng_seed(c) for c in codes]
    V = logits.size(-1)
    for s in range(0, len(positions), UNBIASED_CHUNK):
        pos = positions[s : s + UNBIASED_CHUNK]
        rngs = [
            torch.Generator(device=logits.device).manual_seed(x)
            for x in seeds[s : s + UNBIASED_CHUNK]
        ]
        shuffle = self.strategy.from_random(rngs, V)
        t = logits[0, pos[0] : pos[-1] + 1]
        reweighted = self.strategy.reweight_logits(shuffle, t)
        if self.config.ignore_history_detection:
            new_logits[0, pos[0] : pos[-1] + 1] = reweighted
        else:
            m = torch.tensor(hist[s : s + UNBIASED_CHUNK], device=logits.device)
            new_logits[0, pos[0] : pos[-1] + 1] = torch.where(m[:, None], t, reweighted)

    old_logits = old_logits[:, pl - 1 :]
    new_logits = new_logits[:, pl - 1 :]
    llr, max_llr, min_llr = self._score_llr(old_logits, new_logits, batch_query)

    unclipped_scores = torch.gather(llr, -1, labels.unsqueeze(-1)).squeeze(-1)
    scores = torch.clamp(unclipped_scores.unsqueeze(-1), min_llr, max_llr)
    scores = scores[0].float().cpu().numpy()

    sum_scores = np.sum(scores, axis=0)
    best_index = np.argmax(sum_scores)
    final_score = sum_scores[best_index]
    best_scores = scores[:, best_index]
    highlight_values = [None] * len(full_input_ids[0])
    for i, score in enumerate(best_scores):
        position = i + pl
        if position < len(highlight_values):
            highlight_values[position] = self.value_transformation(score)
    p_val = float(n * np.exp(-final_score))
    return p_val, highlight_values


# ----------------------------------------------------------------------------- install
def install():
    """Patch MarkLLM classes in place (MarkLLM must already be importable). Idempotent."""
    global _INSTALLED
    if _INSTALLED or os.environ.get("LM25_FAST_WM", "1") == "0":
        return
    from watermark.ewd.ewd import EWDLogitsProcessor, EWDUtils
    from watermark.kgw.kgw import KGWLogitsProcessor, KGWUtils
    from watermark.sweet.sweet import SWEETLogitsProcessor, SWEETUtils
    from watermark.unbiased.unbiased import UnbiasedUtils

    for proc, ent in (
        (KGWLogitsProcessor, False),
        (EWDLogitsProcessor, False),
        (SWEETLogitsProcessor, True),
    ):
        proc._lm25_orig_call = proc.__call__
        proc.__call__ = _make_call(proc.__call__, ent)
    for utils, fast in (
        (KGWUtils, _kgw_score),
        (EWDUtils, _ewd_score),
        (SWEETUtils, _sweet_score),
    ):
        utils._lm25_orig_score = utils.score_sequence
        utils.score_sequence = _wrap_score(fast, utils.score_sequence)
    UnbiasedUtils._lm25_orig_seed = UnbiasedUtils.get_seed_for_cipher
    UnbiasedUtils.get_seed_for_cipher = _unb_get_seed_for_cipher
    UnbiasedUtils._lm25_orig_score = UnbiasedUtils.score_sequence
    UnbiasedUtils.score_sequence = _unb_score
    _INSTALLED = True


def uninstall():
    """Restore stock MarkLLM (used by the equivalence check)."""
    global _INSTALLED
    if not _INSTALLED:
        return
    from watermark.ewd.ewd import EWDLogitsProcessor, EWDUtils
    from watermark.kgw.kgw import KGWLogitsProcessor, KGWUtils
    from watermark.sweet.sweet import SWEETLogitsProcessor, SWEETUtils
    from watermark.unbiased.unbiased import UnbiasedUtils

    for proc in (KGWLogitsProcessor, EWDLogitsProcessor, SWEETLogitsProcessor):
        proc.__call__ = proc._lm25_orig_call
    for utils in (KGWUtils, EWDUtils, SWEETUtils, UnbiasedUtils):
        utils.score_sequence = utils._lm25_orig_score
    UnbiasedUtils.get_seed_for_cipher = UnbiasedUtils._lm25_orig_seed
    _INSTALLED = False
