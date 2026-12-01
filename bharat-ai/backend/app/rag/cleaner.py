"""Page text cleaner: repeated headers/footers, page numbers, hyphenation, stray whitespace (Phase 7)."""
from __future__ import annotations

import re
from collections import Counter

from ..lang.normalizer import normalize_text

_PAGE_NO = re.compile(r"^\s*(?:page|pg\.?|पृष्ठ|பக்கம்)?\s*[-–—]?\s*\d{1,4}\s*(?:(?:of|/)\s*\d{1,4})?\s*[-–—]?\s*$", re.I)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_DIGITS = re.compile(r"\d+")


def _key(line: str) -> str:
    return _DIGITS.sub("#", re.sub(r"\s+", " ", line.strip().lower()))


def find_repeated_edges(pages: list[str], edge_lines: int = 2, min_share: float = 0.4) -> set[str]:
    """Lines (digits masked) that appear in the first/last `edge_lines` lines of at least `min_share` of the pages."""
    if len(pages) < 3:
        return set()
    counts: Counter = Counter()
    for text in pages:
        lines = [ln for ln in text.split("\n") if ln.strip()]
        edge = lines[:edge_lines] + lines[-edge_lines:] if len(lines) > edge_lines * 2 else lines
        counts.update({_key(ln) for ln in edge if len(ln.strip()) <= 120})
    need = max(3, int(len(pages) * min_share + 0.999))
    return {k for k, v in counts.items() if v >= need and k not in ("", "#")}


def clean_page(text: str, repeated: set[str] | None = None) -> str:
    t = normalize_text(text)
    t = _HYPHEN_BREAK.sub(r"\1\2", t)  # 'inter-\nnational' -> 'international'
    lines = t.split("\n")
    nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
    edge = set(nonblank[:2] + nonblank[-2:])
    kept = []
    for i, ln in enumerate(lines):
        if i in edge:
            if _PAGE_NO.match(ln):
                continue
            if repeated and _key(ln) in repeated:
                continue
        kept.append(ln)
    t = "\n".join(kept)
    # single newlines inside a paragraph become spaces; blank lines stay as paragraph breaks
    t = re.sub(r"(?<![.!?।॥:;\n])\n(?!\n|[-•*●▪]\s|\d{1,2}[.)]\s)", " ", t)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", t)).strip()


def clean_document(pages: list[str]) -> list[str]:
    rep = find_repeated_edges(pages)
    return [clean_page(p, rep) for p in pages]
