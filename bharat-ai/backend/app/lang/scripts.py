"""Step 1 of the cascade: Unicode script ranges (Phase 3)."""
from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

SCRIPT_RANGES = {
    "Devanagari": (0x0900, 0x097F), "Bengali": (0x0980, 0x09FF), "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF), "Odia": (0x0B00, 0x0B7F), "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F), "Kannada": (0x0C80, 0x0CFF), "Malayalam": (0x0D00, 0x0D7F),
}
# script -> language code, for scripts used by exactly one of our 12 languages
UNIQUE_SCRIPT_LANG = {"Tamil": "ta", "Telugu": "te", "Kannada": "kn", "Malayalam": "ml",
                      "Gujarati": "gu", "Gurmukhi": "pa", "Odia": "or"}
# scripts shared by two of our languages -> (first, second); resolved in shared_script.py
SHARED_SCRIPT = {"Devanagari": ("hi", "mr"), "Bengali": ("bn", "as")}

LANG_NAME = {"en": "English", "ta": "Tamil", "hi": "Hindi", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
             "bn": "Bengali", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "or": "Odia", "as": "Assamese"}
SCRIPT_OF_LANG = {"ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam", "gu": "Gujarati",
                  "pa": "Gurmukhi", "or": "Odia", "hi": "Devanagari", "mr": "Devanagari",
                  "bn": "Bengali", "as": "Bengali", "en": "Latin"}


def script_of_char(ch: str) -> str | None:
    cp = ord(ch)
    for name, (a, b) in SCRIPT_RANGES.items():
        if a <= cp <= b:
            return name
    if ch.isascii() and ch.isalpha() or 0x00C0 <= cp <= 0x024F:
        return "Latin"
    return None


def script_counts(text: str) -> Counter:
    """Letters and combining marks per script. Digits, punctuation, danda, emoji are ignored."""
    c: Counter = Counter()
    for ch in text:
        if unicodedata.category(ch)[0] not in "LM":
            continue
        s = script_of_char(ch)
        if s:
            c[s] += 1
    return c


@dataclass
class ScriptResult:
    script: str | None        # dominant script, None if there are no letters
    share: float              # dominant script's share of all letters (0..1)
    native_share: float       # share of non-Latin Indic letters
    latin_share: float
    second: str | None        # runner-up script, if any
    second_share: float
    counts: dict


def analyse(text: str) -> ScriptResult:
    c = script_counts(text)
    total = sum(c.values())
    if not total:
        return ScriptResult(None, 0.0, 0.0, 0.0, None, 0.0, {})
    ranked = c.most_common()
    top, second = ranked[0], (ranked[1] if len(ranked) > 1 else (None, 0))
    latin = c.get("Latin", 0)
    return ScriptResult(top[0], top[1] / total, (total - latin) / total, latin / total,
                        second[0], second[1] / total, dict(c))
