"""NormGuard: a detector-agnostic text normalisation defense against obfuscation attacks.

Steps (each can be switched off for ablations):
  1. unicode   - NFKC normalisation + removal of zero-width / invisible characters
  2. homoglyph - map Cyrillic/Greek look-alikes back to Latin letters
  3. diacritic - if a Vietnamese text has (almost) no diacritics, restore them with
                 peterhung/vietnamese-accent-marker-xlm-roberta (token classification)
Clean text passes through unchanged, so the defense costs nothing on unattacked data.
"""

import re
import unicodedata

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.attacks.attacks import remove_diacritics_word

INVISIBLE = re.compile("[\u200b‌‍⁠﻿­᠎]")

# Cyrillic / Greek confusables -> Latin (superset of the attack's map, as a real defender would not know it)
CONFUSABLES = {
    "а": "a",
    "в": "B",
    "с": "c",
    "е": "e",
    "һ": "h",
    "і": "i",
    "ј": "j",
    "к": "k",
    "м": "M",
    "н": "H",
    "о": "o",
    "р": "p",
    "ѕ": "s",
    "т": "T",
    "у": "y",
    "х": "x",
    "ԁ": "d",
    "ԛ": "q",
    "ԝ": "w",
    "ү": "y",
    "А": "A",
    "В": "B",
    "С": "C",
    "Е": "E",
    "Н": "H",
    "І": "I",
    "Ј": "J",
    "К": "K",
    "М": "M",
    "О": "O",
    "Р": "P",
    "Ѕ": "S",
    "Т": "T",
    "У": "Y",
    "Х": "X",
    "Ү": "Y",
    "α": "a",
    "ε": "e",
    "ι": "i",
    "κ": "k",
    "ν": "v",
    "ο": "o",
    "ρ": "p",
    "τ": "t",
    "υ": "u",
    "χ": "x",
    "Α": "A",
    "Β": "B",
    "Ε": "E",
    "Ζ": "Z",
    "Η": "H",
    "Ι": "I",
    "Κ": "K",
    "Μ": "M",
    "Ν": "N",
    "Ο": "O",
    "Ρ": "P",
    "Τ": "T",
    "Υ": "Y",
    "Χ": "X",
}
_CONF_TABLE = str.maketrans(CONFUSABLES)

VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
)

ACCENT_MODEL = "peterhung/vietnamese-accent-marker-xlm-roberta"


def normalize_unicode(text: str) -> str:
    return INVISIBLE.sub("", unicodedata.normalize("NFKC", text))


def fix_homoglyphs(text: str) -> str:
    return text.translate(_CONF_TABLE)


def diacritic_ratio(text: str) -> float:
    words = [w for w in re.findall(r"\w+", text.lower()) if not w.isdigit()]
    if not words:
        return 1.0
    return sum(any(c in VI_DIACRITIC_CHARS for c in w) for w in words) / len(words)


class AccentRestorer:
    def __init__(self, device=None, batch_size=16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(ACCENT_MODEL, add_prefix_space=True)
        self.model = (
            AutoModelForTokenClassification.from_pretrained(ACCENT_MODEL)
            .to(self.device)
            .eval()
        )
        with open(
            hf_hub_download(ACCENT_MODEL, "selected_tags_names.txt"), encoding="utf-8"
        ) as f:
            self.tags = [line.strip() for line in f if line.strip()]
        self.batch_size = batch_size

    @staticmethod
    def _apply_tag(word: str, tag: str) -> str:
        if tag == "-" or "-" not in tag:
            return word
        src, dst = tag.split("-", 1)
        low = word.lower()
        i = low.find(src)
        if i < 0:
            return word
        repl = "".join(
            d.upper() if (k < len(src) and word[i + k].isupper()) else d
            for k, d in enumerate(dst)
        )
        return word[:i] + repl + word[i + len(src) :]

    # The tagger sees at most 512 sub-word tokens; a ~500-word text is longer than that, and words past the
    # cut-off would silently stay without diacritics. Texts are therefore tagged in windows of WINDOW words.
    WINDOW = 128

    @torch.no_grad()
    def _restore_pieces(self, pieces):
        out = []
        for start in range(0, len(pieces), self.batch_size):
            batch_words = pieces[start : start + self.batch_size]
            enc = self.tok(
                batch_words,
                is_split_into_words=True,
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            preds = self.model(**enc).logits.argmax(-1).cpu()
            for b, words in enumerate(batch_words):
                restored, seen = list(words), set()
                for pos, wid in enumerate(enc.word_ids(b)):
                    if (
                        wid is None or wid in seen
                    ):  # use the first sub-token's tag for each word
                        continue
                    seen.add(wid)
                    restored[wid] = self._apply_tag(
                        words[wid], self.tags[preds[b, pos]]
                    )
                out.append(restored)
        return out

    def restore(self, texts):
        pieces, owner = [], []
        for i, t in enumerate(texts):
            words = remove_diacritics_word(t).split()
            for s in range(0, len(words), self.WINDOW):
                pieces.append(words[s : s + self.WINDOW])
                owner.append(i)
        words_out = [[] for _ in texts]
        for i, piece in zip(owner, self._restore_pieces(pieces) if pieces else []):
            words_out[i].extend(piece)
        return [" ".join(w) for w in words_out]


class NormGuard:
    def __init__(
        self,
        steps=("unicode", "homoglyph", "diacritic"),
        diacritic_threshold=0.3,
        device=None,
    ):
        self.steps = set(steps)
        self.threshold = diacritic_threshold
        self.restorer = AccentRestorer(device) if "diacritic" in self.steps else None

    def __call__(self, texts, langs):
        texts = list(texts)
        if "unicode" in self.steps:
            texts = [normalize_unicode(t) for t in texts]
        if "homoglyph" in self.steps:
            texts = [fix_homoglyphs(t) for t in texts]
        if self.restorer is not None:
            idx = [
                i
                for i, (t, l) in enumerate(zip(texts, langs))
                if l == "vi" and diacritic_ratio(t) < self.threshold
            ]
            if idx:
                for i, t in zip(idx, self.restorer.restore([texts[i] for i in idx])):
                    texts[i] = t
        return texts
