"""Cheap token estimate (no tokenizer needed, so it works offline and fast).

It deliberately OVER-estimates Indic text: small models split Tamil/Hindi/etc. into many tokens
(roughly one token per 1 to 2 characters), and running over the context window silently cuts the prompt.
"""
from __future__ import annotations

import unicodedata


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    latin = indic = other = 0
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x0DFF:
            indic += 1
        elif cp < 0x250 or ch.isspace():
            latin += 1
        elif unicodedata.category(ch)[0] in "LMN":
            other += 1
    return int(latin * 0.30 + indic * 0.85 + other * 0.6) + 1


def trim_to_tokens(text: str, max_tokens: int) -> str:
    """Cuts text at a word boundary so that estimate_tokens(result) <= max_tokens."""
    if estimate_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    cut = text[:lo]
    sp = max(cut.rfind(" "), cut.rfind("\n"))
    return (cut[:sp] if sp > len(cut) * 0.6 else cut).rstrip() + " ..."
