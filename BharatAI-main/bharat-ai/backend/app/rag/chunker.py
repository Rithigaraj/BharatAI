"""Sentence-aware chunker: 250 to 350 token chunks with about 15 percent overlap (Phase 7).

Chunks never cut a sentence in half (except a single sentence longer than the limit). Each chunk remembers the first
and last page it touches, so citations can say 'page 12'.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..core.tokens import estimate_tokens
from .textproc import split_long, split_sentences

TARGET = 300
MAX_TOKENS = 350
MIN_TOKENS = 250
OVERLAP = 0.15


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    tokens: int
    kind: str = "text"


def _sentences(pages: list[tuple[int, str]], max_tokens: int) -> list[tuple[str, int, int]]:
    out = []
    for page_no, text in pages:
        for s in split_sentences(text):
            tk = estimate_tokens(s)
            if tk <= max_tokens:
                out.append((s, page_no, tk))
            else:
                max_chars = max(80, int(len(s) * max_tokens / tk * 0.95))
                for piece in split_long(s, max_chars):
                    out.append((piece, page_no, estimate_tokens(piece)))
    return out


def chunk_pages(pages: list[tuple[int, str]], *, target: int = TARGET, max_tokens: int = MAX_TOKENS,
                min_tokens: int = MIN_TOKENS, overlap: float = OVERLAP) -> list[Chunk]:
    """pages = [(page_no, cleaned_text), ...] in order."""
    sents = _sentences(pages, max_tokens)
    chunks: list[Chunk] = []
    cur: list[tuple[str, int, int]] = []
    cur_tokens = 0
    carried = 0  # sentences at the start of `cur` that were copied from the previous chunk

    def emit():
        nonlocal cur, cur_tokens, carried
        text = " ".join(s for s, _, _ in cur).strip()
        if text:
            chunks.append(Chunk(text, cur[0][1], cur[-1][1], estimate_tokens(text)))
        want = int(cur_tokens * overlap)
        tail, tk = [], 0
        for s in reversed(cur):
            if tk >= want:
                break
            tail.insert(0, s)
            tk += s[2]
        cur, cur_tokens, carried = tail, tk, len(tail)

    for s in sents:
        if cur and cur_tokens + s[2] > max_tokens:
            emit()
            while cur and cur_tokens + s[2] > max_tokens:  # overlap itself too big for this sentence
                cur_tokens -= cur[0][2]
                cur.pop(0)
                carried = max(0, carried - 1)
        cur.append(s)
        cur_tokens += s[2]
        if cur_tokens >= target and len(cur) > carried:
            emit()
    if len(cur) > carried:  # leftover with new content
        text = " ".join(x for x, _, _ in cur).strip()
        tk = estimate_tokens(text)
        if chunks and tk < min_tokens // 2 and chunks[-1].tokens + (tk - sum(x[2] for x in cur[:carried])) <= max_tokens + 50:
            new_part = " ".join(x for x, _, _ in cur[carried:]).strip()
            last = chunks[-1]
            last.text += " " + new_part
            last.page_end = cur[-1][1]
            last.tokens = estimate_tokens(last.text)
        else:
            chunks.append(Chunk(text, cur[0][1], cur[-1][1], tk))
    return chunks
