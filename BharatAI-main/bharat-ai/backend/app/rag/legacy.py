"""Legacy-font detection (Phase 7).

Many older Tamil/Hindi PDFs use non-Unicode 'legacy' fonts (Bamini, TSCII, Kruti Dev, Shree-Lipi, DV-TTYogesh ...).
The page LOOKS fine on screen, but the text layer underneath is garbage such as 'ï¾¢õ ¸¢ì'. Indexing that
garbage would make retrieval silently wrong, so such pages are detected here and sent to OCR instead.
Three independent signals: font names, the shape of the extracted text, and '(cid:N)' leftovers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..lang.scripts import script_counts
from .textproc import STOP_EN

# Lower-case fragments of well-known legacy Indic font names. Heuristic list: extend it when you meet new ones.
LEGACY_FONT_HINTS = (
    "bamini", "tscii", "tab-", "tam-", "tamilweb", "kavipriya", "amudham", "mylai", "elango", "vanavil",
    "shree-dev", "shreedev", "shree-tam", "shree-lipi", "shreelipi", "kruti", "krutidev", "chanakya", "dvb-",
    "dv-tt", "dvyogesh", "dvbw", "akruti", "walkman-chanakya", "agra-", "preeti", "kokila-legacy", "sulekha",
    "ap-dev", "apple-dev", "devlys", "xdvng", "ism-", "isfoc", "lipikar", "indica-",
)
_CID = re.compile(r"\(cid:\d+\)")


@dataclass
class LegacyResult:
    is_legacy: bool
    reason: str = ""
    score: float = 0.0


def legacy_font_names(font_names: list[str]) -> list[str]:
    hits = []
    for n in font_names:
        low = (n or "").lower().lstrip("/")
        if "+" in low[:8]:
            low = low.split("+", 1)[1]
        if any(h in low for h in LEGACY_FONT_HINTS):
            hits.append(n)
    return hits


def looks_like_legacy_text(text: str) -> tuple[bool, str, float]:
    """Shape test on extracted text. Needs a minimum amount of text to judge."""
    t = text or ""
    non_space = [c for c in t if not c.isspace()]
    n = len(non_space)
    if n < 25:
        return False, "", 0.0
    cid = len(_CID.findall(t))
    if cid >= 3 and cid * 7 > n * 0.25:
        return True, f"{cid} '(cid:N)' glyph references (font has no Unicode map)", 1.0
    pua = sum(1 for c in non_space if 0xE000 <= ord(c) <= 0xF8FF)
    if pua / n > 0.05:
        return True, f"{pua / n:.0%} private-use characters", min(1.0, pua / n * 4)
    repl = sum(1 for c in non_space if c == "\ufffd")
    if repl / n > 0.02:
        return True, f"{repl / n:.0%} replacement characters", min(1.0, repl / n * 10)
    # Latin-1 'accent soup': legacy Tamil/Hindi text extracts as lots of characters in U+0080..U+00FF
    high = sum(1 for c in non_space if 0x80 <= ord(c) <= 0xFF)
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", t)]
    en = sum(w in STOP_EN for w in words) / max(1, len(words))
    c = script_counts(t)
    indic = sum(v for k, v in c.items() if k != "Latin")
    if high / n > 0.20 and en < 0.10 and indic / max(1, sum(c.values())) < 0.2:
        return True, f"{high / n:.0%} accented/symbol characters and almost no English words", min(1.0, high / n * 2.5)
    return False, "", 0.0


def detect_legacy(font_names: list[str], text: str) -> LegacyResult:
    fonts = legacy_font_names(font_names)
    shape, why, score = looks_like_legacy_text(text)
    if fonts and (shape or len((text or "").strip()) < 25):
        return LegacyResult(True, f"legacy font {fonts[0]}" + (f"; {why}" if why else ""), max(score, 0.9))
    if fonts:
        # font name matches but the text looks readable: possibly a Unicode font with a similar name. Do not flag.
        return LegacyResult(False, f"font name {fonts[0]} looks legacy but text is readable", 0.2)
    if shape:
        return LegacyResult(True, why, score)
    return LegacyResult(False)


def page_quality(text: str) -> float:
    """0..1: how much of the text looks like real language (letters in known scripts, digits, spaces, punctuation)."""
    t = text or ""
    if not t.strip():
        return 0.0
    total = len(t)
    good = 0
    for ch in t:
        o = ord(ch)
        if ch.isspace() or ch.isalnum() or ch in ".,;:!?()[]{}'\"-–—/%&@#*+=_₹$€।॥" or 0x0900 <= o <= 0x0DFF:
            good += 1
    q = good / total
    leg, _, _ = looks_like_legacy_text(t)
    return round(q * (0.2 if leg else 1.0), 3)
