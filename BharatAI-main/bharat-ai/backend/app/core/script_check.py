"""Automatic response checks: script correctness and response language.

This is a Part 2 stand-in. It uses Unicode script ranges plus a few marker words
to separate Hindi/Marathi (Devanagari) and Bengali/Assamese (Bengali block).
Part 3 replaces the marker heuristic with fastText. Automatic checks support
human rating; they never replace it.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

SCRIPT_RANGES = {
    "Devanagari": (0x0900, 0x097F), "Bengali": (0x0980, 0x09FF), "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF), "Odia": (0x0B00, 0x0B7F), "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F), "Kannada": (0x0C80, 0x0CFF), "Malayalam": (0x0D00, 0x0D7F),
}

# label -> (expected script, confusable partner or None)
LANGS = {
    "Tamil": ("Tamil", None), "Hindi": ("Devanagari", "Marathi"), "Marathi": ("Devanagari", "Hindi"),
    "Telugu": ("Telugu", None), "Kannada": ("Kannada", None), "Malayalam": ("Malayalam", None),
    "Bengali": ("Bengali", "Assamese"), "Assamese": ("Bengali", "Bengali"),
    "Gujarati": ("Gujarati", None), "Punjabi": ("Gurmukhi", None), "Odia": ("Odia", None),
    "English": ("Latin", None), "Thanglish": ("Latin", None), "Hinglish": ("Latin", None),
}
LANGS["Assamese"] = ("Bengali", "Bengali")
SHARED = {"Hindi", "Marathi", "Bengali", "Assamese"}
ROMANIZED = {"Thanglish", "Hinglish"}

HINDI_WORDS = {"है", "हैं", "नहीं", "और", "में", "लिए", "करें", "यह", "आप", "कि", "थी", "था", "थे", "होता", "होती", "सकते"}
MARATHI_WORDS = {"आहे", "आहेत", "नाही", "आणि", "म्हणजे", "तुम्ही", "आपण", "होते", "होता", "होती", "करा", "किंवा", "तर", "येथे"}
MARATHI_SUFFIX = ("मध्ये", "साठी")
BENGALI_WORDS = {"এবং", "না", "করুন", "করে", "করা", "কী", "জন্য", "আমার", "হয়", "যে", "থেকে"}
ASSAMESE_WORDS = {"আৰু", "নহয়", "কৰক", "কৰা", "বাবে", "মোৰ", "বুলি", "কৰি", "হয়"}

ENGLISH_STOP = set("the is a an of and to in it that you for on with as are be this can your or by at from not have use "
                   "if when what how will they we i my me its has was one more also".split())


def _script_of(ch: str) -> str | None:
    cp = ord(ch)
    for name, (a, b) in SCRIPT_RANGES.items():
        if a <= cp <= b:
            return name
    if (ch.isascii() and ch.isalpha()) or 0x00C0 <= cp <= 0x024F:
        return "Latin"
    return None


def script_counts(text: str) -> Counter:
    """Counts letters and combining marks per script (digits, punctuation, danda ignored)."""
    c: Counter = Counter()
    for ch in text:
        if unicodedata.category(ch)[0] not in "LM":
            continue
        s = _script_of(ch)
        if s:
            c[s] += 1
    return c


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[\s,.;:!?()\[\]\"'“”‘’।॥\-–—/*#]+", text) if t]


def disambiguate(text: str, a: str, b: str) -> str | None:
    """Chooses between two languages sharing a script. None = inconclusive."""
    pair = {a, b}
    toks = _tokens(text)
    if pair == {"Hindi", "Marathi"}:
        h = sum(t in HINDI_WORDS for t in toks)
        m = sum(t in MARATHI_WORDS or t.endswith(MARATHI_SUFFIX) for t in toks)
        if h == m:
            return None
        return "Hindi" if h > m else "Marathi"
    if pair == {"Bengali", "Assamese"}:
        asm_ch = text.count("ৰ") + text.count("ৱ")
        ben_ch = text.count("র")
        if asm_ch != ben_ch and (asm_ch == 0 or ben_ch == 0 or abs(asm_ch - ben_ch) >= 2):
            return "Assamese" if asm_ch > ben_ch else "Bengali"
        bw = sum(t in BENGALI_WORDS for t in toks)
        aw = sum(t in ASSAMESE_WORDS for t in toks)
        if bw == aw:
            return None
        return "Assamese" if aw > bw else "Bengali"
    return None


def english_score(text: str) -> float:
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", text)]
    return sum(w in ENGLISH_STOP for w in words) / len(words) if words else 0.0


def check_response(lang: str, text: str) -> dict:
    """Returns script_ok, disamb_ok, lang_ok (None = cannot be judged yet) plus ratios and a note."""
    script, partner = LANGS[lang]
    out = {"script_ok": False, "disamb_ok": None, "lang_ok": None,
           "native_ratio": 0.0, "wrong_script_ratio": 0.0, "note": ""}
    c = script_counts(text or "")
    total = sum(c.values())
    if total == 0:
        out["note"] = "empty or no letters"
        out["lang_ok"] = False if lang not in ROMANIZED else None
        return out

    if script == "Latin":
        indic = total - c["Latin"]
        out["native_ratio"] = round(c["Latin"] / total, 3)
        out["wrong_script_ratio"] = round(indic / total, 3)
        out["script_ok"] = indic / total <= 0.05 and c["Latin"] > 0
        if not out["script_ok"]:
            out["note"] = "reply is not in Roman letters"
        if lang == "English":
            out["lang_ok"] = out["script_ok"] and english_score(text) >= 0.25
            if out["script_ok"] and not out["lang_ok"]:
                out["note"] = "Roman letters but does not look like English"
        else:
            out["note"] = out["note"] or "romanized style: language check arrives in Part 3 (rate by hand)"
        return out

    native, latin = c[script], c["Latin"]
    other = total - native - latin
    out["native_ratio"] = round(native / total, 3)
    out["wrong_script_ratio"] = round(other / total, 3)
    out["script_ok"] = native / total >= 0.80 and other / total <= 0.02
    if not out["script_ok"]:
        if other / total > 0.02:
            wrong = [k for k, v in c.items() if k not in (script, "Latin") and v]
            out["note"] = f"wrong script mixed in: {', '.join(wrong)}"
        else:
            out["note"] = f"mostly Roman letters ({latin / total:.0%})"
    if lang in SHARED:
        pick = disambiguate(text, lang, partner)
        out["disamb_ok"] = pick == lang
        if pick != lang:
            out["note"] = (out["note"] + "; " if out["note"] else "") + (
                f"looks like {pick}" if pick else "language inconclusive (no marker words)")
    out["lang_ok"] = out["script_ok"] and (out["disamb_ok"] is not False)
    return out
