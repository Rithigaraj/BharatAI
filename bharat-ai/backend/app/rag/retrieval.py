"""Hybrid retrieval (Phase 8): keyword search (SQLite FTS5 / BM25) + dense search (embeddings) fused with
Reciprocal Rank Fusion.   RRF score = sum over retrievers of 1 / (k + rank).   k = 60 is the usual default.

Also returns the raw signals (best cosine, keyword hit count) that the answer stage uses to decide 'not found'.
"""
from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, field

import numpy as np

from ..core.settings import Settings
from ..memory.db import get_db
from . import embeddings
from .textproc import fts_query

RRF_K = 60


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    doc_name: str
    page_start: int
    page_end: int
    text: str
    kind: str
    score: float                       # fused RRF score
    bm25_rank: int | None = None
    dense_rank: int | None = None
    cosine: float | None = None
    bm25: float | None = None

    def to_dict(self, with_text: bool = True) -> dict:
        d = asdict(self)
        if not with_text:
            d.pop("text")
        return d


@dataclass
class Retrieved:
    hits: list
    model: str | None                  # embedding model used, None = keyword only
    n_keyword: int = 0                 # number of keyword matches found
    best_cosine: float | None = None
    notes: list = field(default_factory=list)

    def to_dict(self, with_text: bool = True) -> dict:
        return {"hits": [h.to_dict(with_text) for h in self.hits], "model": self.model, "n_keyword": self.n_keyword,
                "best_cosine": self.best_cosine, "notes": self.notes}


def keyword_search(query: str, limit: int, doc_ids: list[int] | None = None) -> list[tuple[int, float]]:
    """[(chunk_id, bm25_score)] best first. bm25() is negative in SQLite (lower = better); returned as positive."""
    q = fts_query(query)
    if not q:
        return []
    con = get_db()
    sql = ("SELECT chunks_fts.rowid AS id, bm25(chunks_fts) AS s FROM chunks_fts "
           "JOIN chunks c ON c.id = chunks_fts.rowid WHERE chunks_fts MATCH ?")
    args: list = [q]
    if doc_ids is not None:
        if not doc_ids:
            return []
        sql += f" AND c.document_id IN ({','.join('?' * len(doc_ids))})"
        args += list(doc_ids)
    sql += " ORDER BY s LIMIT ?"
    args.append(limit)
    try:
        return [(r["id"], -float(r["s"])) for r in con.execute(sql, args)]
    except sqlite3.OperationalError:
        return []


def dense_search(s: Settings, model: str, query: str, limit: int, doc_ids: list[int] | None = None
                 ) -> list[tuple[int, float]]:
    qv = embeddings.embed_query(s, model, query)
    # Phase 2: FAISS primary vector index (Option A), numpy/SQLite fallback.
    try:
        faiss_hits = embeddings.faiss_search(model, qv, limit, doc_ids)
    except Exception:
        faiss_hits = []
    if faiss_hits:
        return faiss_hits
    ids, mat, _ = embeddings.load_matrix(model, doc_ids)
    if not len(ids):
        return []
    if qv.shape[0] != mat.shape[1]:
        return []
    sims = mat @ qv
    top = np.argsort(-sims)[:limit]
    return [(int(ids[i]), float(sims[i])) for i in top]


def _missing_vectors(model: str, doc_ids: list[int] | None) -> int:
    con = get_db()
    q = ("SELECT COUNT(*) FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM chunk_vectors v WHERE v.chunk_id=c.id "
         "AND v.model=?)")
    args: list = [model]
    if doc_ids:
        q += f" AND c.document_id IN ({','.join('?' * len(doc_ids))})"
        args += list(doc_ids)
    return con.execute(q, args).fetchone()[0]


def _usable_model(s: Settings, model: str, doc_ids: list[int] | None, notes: list[str]) -> str | None:
    """A document that was added before an embedding model was installed has no vectors for it. Fill the gap now
    (small documents) or fall back to the built-in embedder, so search never silently degrades to keywords only."""
    try:
        missing = _missing_vectors(model, doc_ids)
        if missing == 0:
            return model
        if missing <= 300:
            embeddings.embed_missing(s, model)
            return model
        notes.append(f"{missing} passages have no '{model}' vectors yet; using built-in matching meanwhile")
    except embeddings.EmbeddingError as e:
        notes.append(f"embedding model unavailable: {e}")
    if model != embeddings.HASH_MODEL:
        try:
            if _missing_vectors(embeddings.HASH_MODEL, doc_ids):
                embeddings.embed_missing(s, embeddings.HASH_MODEL)
            return embeddings.HASH_MODEL
        except Exception:
            return None
    return None


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def _fetch(ids: list[int]) -> dict[int, sqlite3.Row]:
    if not ids:
        return {}
    rows = get_db().execute(
        f"SELECT c.id, c.document_id, c.page_start, c.page_end, c.text, c.kind, d.name FROM chunks c "
        f"JOIN documents d ON d.id=c.document_id WHERE c.id IN ({','.join('?' * len(ids))})", ids).fetchall()
    return {r["id"]: r for r in rows}


def search(s: Settings, queries: list[str] | str, *, top_k: int | None = None, doc_ids: list[int] | None = None,
           mode: str = "hybrid") -> Retrieved:
    """mode: hybrid | keyword | dense.  `queries` may hold several phrasings (original + rewrite): every phrasing
    contributes its own rankings and all of them are fused together."""
    qs = [q for q in ([queries] if isinstance(queries, str) else queries) if q and q.strip()]
    top_k = top_k or s.rag_top_k
    cand = s.rag_candidates
    model = embeddings.resolve_model(s) if mode in ("hybrid", "dense") else None
    notes: list[str] = []
    if model is not None:
        model = _usable_model(s, model, doc_ids, notes)
    if model is not None and getattr(embeddings, "faiss", None) is not None:
        notes.append("vector index: faiss")
    rankings: list[list[int]] = []
    bm25_best: dict[int, tuple[int, float]] = {}
    dense_best: dict[int, tuple[int, float]] = {}
    n_keyword, best_cos = 0, None

    for q in qs:
        if mode in ("hybrid", "keyword"):
            kw = keyword_search(q, cand, doc_ids)
            n_keyword = max(n_keyword, len(kw))
            rankings.append([c for c, _ in kw])
            for r, (c, sc) in enumerate(kw, 1):
                if c not in bm25_best or r < bm25_best[c][0]:
                    bm25_best[c] = (r, sc)
        if model is not None:
            try:
                dn = dense_search(s, model, q, cand, doc_ids)
            except embeddings.EmbeddingError as e:
                notes.append(f"dense search unavailable: {e}")
                dn, model = [], None if mode == "hybrid" else model
            if dn:
                rankings.append([c for c, _ in dn])
                best_cos = max(best_cos or -1.0, dn[0][1])
                for r, (c, sc) in enumerate(dn, 1):
                    if c not in dense_best or r < dense_best[c][0]:
                        dense_best[c] = (r, sc)
    fused = rrf_fuse([r for r in rankings if r])
    order = sorted(fused, key=lambda c: -fused[c])[:top_k]
    rows = _fetch(order)
    hits = []
    for cid in order:
        r = rows.get(cid)
        if r is None:
            continue
        h = Hit(cid, r["document_id"], r["name"], r["page_start"], r["page_end"], r["text"], r["kind"], fused[cid])
        if cid in bm25_best:
            h.bm25_rank, h.bm25 = bm25_best[cid]
        if cid in dense_best:
            h.dense_rank, h.cosine = dense_best[cid]
        hits.append(h)
    return Retrieved(hits, model, n_keyword, best_cos, notes)
