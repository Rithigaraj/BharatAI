"""Text normalizer (Part 3).

Two jobs, kept separate on purpose:
- normalize_text():          safe cleanup of text that will be shown or sent to the model.
                             Keeps ZWJ/ZWNJ (needed by Malayalam, Devanagari, Tamil).
- normalize_for_detection(): aggressive cleanup used ONLY to decide the language.
                             Removes code, URLs, e-mails, digits and zero-width marks so they
                             cannot push a Tamil sentence towards "English".
"""
from __future__ import annotations

import re
import unicodedata

_CTRL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\ufeff]")
_ZW_ALL = re.compile(r"[\u200b\u200c\u200d\u2060]")
_FENCE = re.compile(r"```.*?```", re.S)
_INLINE = re.compile(r"`[^`\n]*`")
_URL = re.compile(r"(https?://|www\.)\S+", re.I)
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_PATH = re.compile(r"\b[A-Za-z]:\\\S+|(?<!\w)/[\w./-]{3,}")
_WS = re.compile(r"[ \t\u00a0\u2009\u202f]+")

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})

# Indic digits -> ASCII (Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam)
_DIGIT_STARTS = [0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66]
_DIGITS = {s + i: str(i) for s in _DIGIT_STARTS for i in range(10)}


def normalize_text(text: str) -> str:
    """NFC, remove control chars and BOM, tidy spaces. Keeps ZWJ/ZWNJ and line breaks."""
    t = unicodedata.normalize("NFC", text or "")
    t = _CTRL.sub("", t)
    t = "\n".join(_WS.sub(" ", line).strip() for line in t.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def normalize_for_detection(text: str) -> str:
    t = normalize_text(text)
    t = _FENCE.sub(" ", t)
    t = _INLINE.sub(" ", t)
    t = _URL.sub(" ", t)
    t = _EMAIL.sub(" ", t)
    t = _PATH.sub(" ", t)
    t = _ZW_ALL.sub("", t)
    t = t.translate(_QUOTES)
    t = "".join(_DIGITS.get(ord(c), c) for c in t)
    return _WS.sub(" ", t).strip()


def collapse_repeats(token: str, max_run: int = 2) -> str:
    """'rombaaaa' -> 'rombaa'. Chat spelling stretches letters."""
    return re.sub(r"(.)\1{%d,}" % max_run, lambda m: m.group(1) * max_run, token)


_LOOSE_MAP = [("zh", "l"), ("dh", "d"), ("th", "t"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("aa", "a"),
              ("ee", "i"), ("oo", "u"), ("ii", "i"), ("uu", "u"), ("w", "v")]


def loose_key(token: str) -> str:
    """Spelling-variant key: 'naalaikku' and 'nalaiku' both become 'nalaiku'."""
    t = collapse_repeats(token.lower(), 1)
    for a, b in _LOOSE_MAP:
        t = t.replace(a, b)
    return collapse_repeats(t, 1)
