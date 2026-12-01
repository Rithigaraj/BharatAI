"""Response formatter: cleans model output before it is saved or checked (Phase 6)."""
from __future__ import annotations

import re

from ..lang.normalizer import normalize_text

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_OPEN_THINK = re.compile(r"<think>.*\Z", re.S | re.I)
_SPECIAL = re.compile(r"<\|[^|>]{1,30}\|>")
_ROLE_ECHO = re.compile(r"^\s*(assistant|bharat ai)\s*:\s*", re.I)


def clean_reply(text: str) -> str:
    """Removes reasoning tags, special tokens and a leading 'Assistant:' echo; tidies whitespace."""
    t = _THINK.sub("", text or "")
    t = _OPEN_THINK.sub("", t)
    t = _SPECIAL.sub("", t)
    t = _ROLE_ECHO.sub("", t)
    return normalize_text(t)


def make_title(text: str, limit: int = 48) -> str:
    t = re.sub(r"\s+", " ", normalize_text(text)).strip()
    if len(t) <= limit:
        return t or "New chat"
    cut = t[:limit]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > limit * 0.5 else cut).rstrip(" ,.;:-") + "..."
