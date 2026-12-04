"""Step 2 of the cascade: separate languages that share a script.

Devanagari: Hindi vs Marathi.   Bengali script: Bengali vs Assamese.

Evidence, strongest first:
1. Decisive letters. Assamese uses ৰ (U+09F0) and ৱ (U+09F1); Bengali uses র. Marathi uses ळ far more than Hindi.
2. Marker words (very common function words that differ).
3. fastText lid.176 (optional). Used only if backend/models/lid.176.ftz exists AND the `fasttext` package imports.
   Only the two candidate languages are compared; the other 174 are ignored.

If nothing is conclusive the result is flagged low_confidence and the first language (Hindi / Bengali) is returned.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

HINDI_WORDS = {"है", "हैं", "नहीं", "और", "में", "के", "की", "का", "को", "से", "पर", "यह", "वह", "था", "थी", "थे",
               "हो", "करें", "करना", "क्या", "लिए", "सकते", "सकता", "रहा", "रही", "कि", "तो", "भी", "आप", "मैं", "हम",
               "इस", "उस", "जो", "कैसे", "कौन", "मुझे", "अपने", "होता", "होती", "चाहिए", "कर", "बताइए", "समझाइए"}
MARATHI_WORDS = {"आहे", "आहेत", "नाही", "आणि", "म्हणजे", "काय", "तुम्ही", "आपण", "होते", "होता", "होती", "करा",
                 "किंवा", "तर", "येथे", "मी", "तू", "ते", "हे", "ती", "सांगा", "कसे", "मला", "तुला", "आहात", "झाले",
                 "होईल", "असे", "असा", "आता", "पण", "म्हणून", "समजावून", "लागते", "करायचे", "शकता", "शकते", "का", "कोणती", "कोणता", "कोणते",
                 "द्या", "सांगू", "बद्दल", "वर", "काही", "सगळे", "आम्ही", "शकतो", "खूप", "छान", "माझा", "माझी", "माझे",
                 "तुमचा", "कसा", "कशी", "जाऊया", "फिरायला", "आपले", "आपली"}
MARATHI_SUFFIX = ("मध्ये", "साठी", "ाचा", "ाची", "ाचे", "ांना", "ाला", "ाने")
NUKTA = "\u093c"  # nukta letters (ज़ फ़ ड़ ...) are common in Hindi, rare in Marathi

BENGALI_WORDS = {"এবং", "না", "করুন", "করে", "করা", "কী", "জন্য", "আমার", "হয়", "যে", "থেকে", "আপনি", "আছে",
                 "তাহলে", "এই", "একটি", "কিছু", "বলুন", "বুঝিয়ে", "হবে", "করতে", "কেন"}
ASSAMESE_WORDS = {"আৰু", "নহয়", "কৰক", "কৰা", "বাবে", "মোৰ", "বুলি", "কৰি", "কি", "আপুনি", "আছে", "তেন্তে", "এই",
                  "এটা", "কিবা", "কওক", "বুজাই", "হ'ব", "কৰিবলৈ", "কিয়"}

_SPLIT = re.compile(r"[\s,.;:!?()\[\]\"'“”‘’।॥\-–—/*#]+")


def _tokens(text: str) -> list[str]:
    return [t for t in _SPLIT.split(text) if t]


@dataclass
class SharedResult:
    language: str
    confidence: float
    method: str
    low_confidence: bool = False
    evidence: dict = field(default_factory=dict)


# ---------- optional fastText ----------
_FT = {"tried": False, "model": None}


def fasttext_model_path() -> Path:
    env = os.environ.get("BHARAT_FASTTEXT_MODEL")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "models" / "lid.176.ftz"


def _load_fasttext():
    if _FT["tried"]:
        return _FT["model"]
    _FT["tried"] = True
    p = fasttext_model_path()
    if not p.exists():
        return None
    try:
        import fasttext  # type: ignore
        try:
            fasttext.FastText.eprint = lambda *a, **k: None  # silence the load warning
        except Exception:
            pass
        _FT["model"] = fasttext.load_model(str(p))
    except Exception:
        _FT["model"] = None
    return _FT["model"]


def fasttext_available() -> bool:
    return _load_fasttext() is not None


def _ft_probs(text: str) -> dict[str, float] | None:
    m = _load_fasttext()
    if m is None:
        return None
    line = text.replace("\n", " ")
    try:
        labels, probs = m.predict(line, k=176)
        pairs = list(zip(labels, probs))
    except ValueError:  # fasttext + numpy 2 "copy=False" bug: call the C++ layer directly
        raw = m.f.predict(line + "\n", 176, 0.0, "strict")
        pairs = [(lab, p) for p, lab in raw]
    return {lab.replace("__label__", ""): float(p) for lab, p in pairs}


def fasttext_pair(text: str, a: str, b: str) -> tuple[float, float] | None:
    probs = _ft_probs(text)
    if not probs:
        return None
    pa, pb = probs.get(a, 0.0), probs.get(b, 0.0)
    return (pa, pb) if (pa + pb) > 0 else None


# ---------- marker evidence ----------
def _marker_logit(text: str, a: str, b: str) -> tuple[float, dict]:
    """Positive favours `a`, negative favours `b`. Decisive letters count heavily."""
    toks = _tokens(text)
    ev: dict = {}
    if (a, b) == ("hi", "mr"):
        h = sum(t in HINDI_WORDS for t in toks) + 0.5 * text.count(NUKTA)
        m = sum(t in MARATHI_WORDS or t.endswith(MARATHI_SUFFIX) for t in toks) + 2.0 * text.count("ळ")
        ev = {"hindi_markers": h, "marathi_markers": m}
        return h - m, ev
    if (a, b) == ("bn", "as"):
        asm = 3.0 * (text.count("ৰ") + text.count("ৱ")) + sum(t in ASSAMESE_WORDS for t in toks)
        ben = 1.0 * sum(t in BENGALI_WORDS for t in toks) + 0.3 * text.count("র")
        ev = {"bengali_markers": ben, "assamese_markers": asm}
        return ben - asm, ev
    return 0.0, ev


def disambiguate(text: str, a: str, b: str) -> SharedResult:
    marker, ev = _marker_logit(text, a, b)
    ft = fasttext_pair(text, a, b)
    ft_logit = 0.0
    if ft:
        pa, pb = max(ft[0], 1e-4), max(ft[1], 1e-4)
        ft_logit = max(-4.0, min(4.0, math.log(pa / pb)))
        ev["fasttext"] = {a: round(ft[0], 3), b: round(ft[1], 3)}
    total = 1.5 * marker + ft_logit
    method = "markers+fasttext" if ft else "markers"
    if abs(total) < 0.25:  # no usable evidence
        return SharedResult(a, 0.5, method, True, ev)
    p_a = 1 / (1 + math.exp(-total))
    lang = a if p_a >= 0.5 else b
    conf = round(max(p_a, 1 - p_a), 3)
    return SharedResult(lang, conf, method, conf < 0.7, ev)
