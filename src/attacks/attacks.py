"""Rule-based authorship-obfuscation attacks (character / word level + Vietnamese-specific).

Every attack is a pure function  text, rng, lang -> text  so it is reproducible given a seed.
Paraphrasing (sentence level) needs an LLM and lives in src/attacks/paraphrase.py.
"""

import random
import re
import unicodedata

# ------------------------------------------------------------------ character level
# Latin -> visually identical Cyrillic/Greek code points (Unicode confusables)
HOMOGLYPHS = {
    "a": "а",
    "c": "с",
    "e": "е",
    "i": "і",
    "j": "ј",
    "o": "о",
    "p": "р",
    "s": "ѕ",
    "x": "х",
    "y": "у",
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "I": "І",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
    "Y": "У",
}


def homoglyph(
    text: str, rng: random.Random, lang: str = "en", rate: float = 0.15
) -> str:
    """Replace a fraction of replaceable letters with look-alike Cyrillic letters."""
    return "".join(
        HOMOGLYPHS[ch] if ch in HOMOGLYPHS and rng.random() < rate else ch
        for ch in text
    )


ZERO_WIDTH = ["\u200b", "‌", "‍", "⁠"]


def zero_width(
    text: str, rng: random.Random, lang: str = "en", rate: float = 0.15
) -> str:
    """Insert invisible zero-width characters inside words (changes tokenization, not appearance)."""
    out = []
    for word in text.split(" "):
        if len(word) > 3 and rng.random() < rate:
            k = rng.randrange(1, len(word))
            word = word[:k] + rng.choice(ZERO_WIDTH) + word[k:]
        out.append(word)
    return " ".join(out)


# ------------------------------------------------------------------ word level: misspellings
EN_MISSPELLINGS = {
    "their": "thier",
    "receive": "recieve",
    "believe": "beleive",
    "because": "becuase",
    "definitely": "definately",
    "separate": "seperate",
    "until": "untill",
    "which": "wich",
    "where": "wher",
    "which's": "wich's",
    "friend": "freind",
    "beginning": "begining",
    "different": "diffrent",
    "environment": "enviroment",
    "government": "goverment",
    "necessary": "neccessary",
    "occurred": "occured",
    "really": "realy",
    "tomorrow": "tommorow",
    "together": "togeather",
    "truly": "truely",
    "wierd": "weird",
    "weird": "wierd",
    "achieve": "acheive",
    "across": "accross",
    "address": "adress",
    "already": "allready",
    "always": "allways",
    "another": "anothe",
    "because,": "becuase,",
    "before": "befor",
    "business": "buisness",
    "calendar": "calender",
    "committee": "commitee",
    "completely": "completly",
    "conscious": "concious",
    "difficult": "dificult",
    "disappear": "dissapear",
    "embarrass": "embarass",
    "every": "evry",
    "existence": "existance",
    "experience": "experiance",
    "finally": "finaly",
    "forward": "foward",
    "future": "futur",
    "happened": "happend",
    "important": "importent",
    "interest": "intrest",
    "knowledge": "knowlege",
    "life": "lif",
    "little": "litle",
    "made": "maid",
    "many": "meny",
    "minute": "minut",
    "moment": "momment",
    "never": "nevr",
    "noticed": "noticable",
    "occasion": "ocassion",
    "people": "poeple",
    "perhaps": "perhap",
    "possible": "possable",
    "probably": "probly",
    "remember": "rember",
    "should": "shoud",
    "something": "somthing",
    "success": "sucess",
    "successful": "succesful",
    "surprise": "suprise",
    "the": "teh",
    "though": "tho",
    "thought": "thougth",
    "through": "throught",
    "tried": "tryed",
    "truth": "truthe",
    "usually": "usualy",
    "very": "verry",
    "with": "wiht",
    "would": "woud",
    "writing": "writting",
    "years": "yeras",
    "your": "you're",
    "you're": "your",
    "its": "it's",
    "it's": "its",
    "then": "than",
    "than": "then",
    "lose": "loose",
    "affect": "effect",
    "accept": "except",
}


def _keyboard_typo(word: str, rng: random.Random) -> str:
    """Fallback typo: swap / drop / double one inner character."""
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(("swap", "drop", "double"))
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


# Vietnamese: common real-world misspellings (tone hỏi/ngã confusion, initial-consonant confusions)
_HOI_NGA = str.maketrans(
    "ảẢẻẺỉỈỏỎủỦỷỶẩẨểỂổỔởỞửỬẳẲãÃẽẼĩĨõÕũŨỹỸẫẪễỄỗỖỡỠữỮẵẴ",
    "ãÃẽẼĩĨõÕũŨỹỸẫẪễỄỗỖỡỠữỮẵẴảẢẻẺỉỈỏỎủỦỷỶẩẨểỂổỔởỞửỬẳẲ",
)
_VI_INITIALS = [
    ("tr", "ch"),
    ("ch", "tr"),
    ("gi", "d"),
    ("d", "gi"),
    ("r", "d"),
    ("s", "x"),
    ("x", "s"),
    ("l", "n"),
    ("n", "l"),
]


def _vi_misspell(word: str, rng: random.Random) -> str:
    lower = word.lower()
    options = []
    if lower.translate(_HOI_NGA) != lower:
        options.append(word.translate(_HOI_NGA))
    for a, b in _VI_INITIALS:
        if lower.startswith(a) and not (a == "n" and lower[:2] in ("ng", "nh")):
            options.append(
                (b.capitalize() if word[0].isupper() else b) + word[len(a) :]
            )
            break
    return rng.choice(options) if options else _keyboard_typo(word, rng)


def misspelling(
    text: str, rng: random.Random, lang: str = "en", rate: float = 0.15
) -> str:
    """Replace a fraction of words with realistic misspellings."""
    out = []
    for token in text.split(" "):
        m = re.match(r"^(\W*)(\w+)(\W*)$", token)
        if m and rng.random() < rate:
            pre, word, post = m.groups()
            if lang == "vi":
                word = _vi_misspell(word, rng)
            else:
                low = word.lower()
                word = EN_MISSPELLINGS.get(low, None) or _keyboard_typo(word, rng)
                if m.group(2)[0].isupper():
                    word = word[0].upper() + word[1:]
            token = pre + word + post
        out.append(token)
    return " ".join(out)


# ------------------------------------------------------------------ Vietnamese-specific
def remove_diacritics_word(word: str) -> str:
    word = word.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize(
        "NFC",
        "".join(
            c
            for c in unicodedata.normalize("NFD", word)
            if unicodedata.category(c) != "Mn"
        ),
    )


def diacritic_removal(
    text: str, rng: random.Random, lang: str = "vi", rate: float = 1.0
) -> str:
    """Strip Vietnamese tone marks / vowel diacritics ("tiếng Việt" -> "tieng Viet") from a fraction of words."""
    if rate >= 1.0:
        return remove_diacritics_word(text)
    return " ".join(
        remove_diacritics_word(w) if rng.random() < rate else w for w in text.split(" ")
    )


ATTACKS = {
    "homoglyph": homoglyph,
    "zero_width": zero_width,
    "misspelling": misspelling,
    "diacritic_removal": diacritic_removal,  # Vietnamese only
}
