"""Embeddings (Phase 8). Two backends behind one interface:

  - Ollama embedding model (bge-m3, embeddinggemma, qwen3-embedding:0.6b, nomic-embed-text ...) via POST /api/embed
  - 'hash-ngram': a built-in character n-gram hashing embedder. Needs no model download, works offline from minute
    one, and is surprisingly decent for Indic scripts (it matches word pieces, so suffixes matter less).
    It is lexical-fuzzy rather than semantic, so a real embedding model should beat it: measure with retrieval_eval.

settings.embed_model: "auto" (first installed of PREFERRED, else hash-ngram) | "none" | any Ollama model name |
"hash-ngram". Vectors are stored per model name, so switching models never mixes vector spaces: after a switch run
embed_missing() (or POST /rag/reindex) to fill in the new model's vectors.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import requests

from ..core.settings import Settings
from ..memory.db import get_db, tx
from .textproc import normalize_token_text

HASH_MODEL = "hash-ngram"
HASH_DIM = 1024
PREFERRED = ["bge-m3", "embeddinggemma", "qwen3-embedding:0.6b", "nomic-embed-text"]
BATCH = 16

_installed_cache: dict = {"t": 0.0, "names": set()}
_resolved_cache: dict = {"key": None, "model": None, "t": 0.0}


class EmbeddingError(Exception):
    pass


# ---------------------------------------------------------------- hash-ngram embedder
def hash_embed(text: str, dim: int = HASH_DIM) -> np.ndarray:
    t = " " + " ".join(normalize_token_text(text).lower().split()) + " "
    v = np.zeros(dim, dtype=np.float32)
    for n, w in ((2, 0.5), (3, 1.0), (4, 1.0), (5, 0.7)):
        for i in range(max(0, len(t) - n + 1)):
            g = t[i:i + n]
            if g.isspace():
                continue
            h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
            v[h % dim] += w if (h >> 40) & 1 else -w
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


# ---------------------------------------------------------------- Ollama backend
def installed_models(s: Settings, max_age: float = 20.0) -> set[str]:
    now = time.time()
    if now - _installed_cache["t"] < max_age:
        return _installed_cache["names"]
    try:
        r = requests.get(s.ollama_host.rstrip("/") + "/api/tags", timeout=3)
        r.raise_for_status()
        names = set()
        for m in r.json().get("models", []):
            for key in ("name", "model"):
                if m.get(key):
                    names.add(m[key])
                    names.add(m[key].split(":latest")[0])
    except Exception:
        names = set()
    _installed_cache.update(t=now, names=names)
    return names


def resolve_model(s: Settings) -> str | None:
    """Name of the embedding model to use now, or None for 'keyword search only'."""
    choice = (s.embed_model or "auto").strip()
    if choice.lower() == "none":
        return None
    if choice == HASH_MODEL:
        return HASH_MODEL
    if choice.lower() != "auto":
        return choice
    names = installed_models(s)
    for m in PREFERRED:
        if m in names or f"{m}:latest" in names:
            return m
    return HASH_MODEL


def ollama_embed(s: Settings, model: str, texts: list[str]) -> list[np.ndarray]:
    url = s.ollama_host.rstrip("/") + "/api/embed"
    try:
        r = requests.post(url, json={"model": model, "input": texts, "keep_alive": s.keep_alive,
                                     "truncate": True}, timeout=(5, s.request_timeout_s))
    except requests.ConnectionError as e:
        raise EmbeddingError(f"Cannot reach Ollama at {s.ollama_host}") from e
    if r.status_code != 200:
        msg = r.text[:200]
        if r.status_code == 404 or "not found" in msg.lower():
            raise EmbeddingError(f"Embedding model '{model}' is not installed. Run:  ollama pull {model}")
        raise EmbeddingError(f"Ollama embed error {r.status_code}: {msg}")
    embs = r.json().get("embeddings") or []
    if len(embs) != len(texts):
        raise EmbeddingError("Ollama returned a different number of embeddings than requested.")
    out = []
    for e in embs:
        v = np.asarray(e, dtype=np.float32)
        n = float(np.linalg.norm(v))
        out.append(v / n if n else v)
    return out


def embed_texts(s: Settings, model: str, texts: list[str]) -> list[np.ndarray]:
    if model == HASH_MODEL:
        return [hash_embed(t) for t in texts]
    out: list[np.ndarray] = []
    for i in range(0, len(texts), BATCH):
        out += ollama_embed(s, model, texts[i:i + BATCH])
    return out


def embed_query(s: Settings, model: str, text: str) -> np.ndarray:
    return embed_texts(s, model, [text])[0]


# ---------------------------------------------------------------- storing vectors
def _store(model: str, rows: list[tuple[int, np.ndarray]]) -> None:
    with tx() as con:
        con.executemany("INSERT OR REPLACE INTO chunk_vectors (chunk_id, model, dim, vec) VALUES (?,?,?,?)",
                        [(cid, model, int(v.shape[0]), v.astype(np.float32).tobytes()) for cid, v in rows])
    invalidate_cache()


def embed_missing(s: Settings, model: str | None = None, doc_id: int | None = None, progress=None) -> dict:
    """Embeds every chunk (optionally of one document) that has no vector for `model` yet."""
    model = model or resolve_model(s)
    if model is None:
        return {"model": None, "embedded": 0, "note": "embedding disabled (embed_model = none)"}
    q = ("SELECT c.id, c.text FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM chunk_vectors v "
         "WHERE v.chunk_id=c.id AND v.model=?)")
    args: list = [model]
    if doc_id is not None:
        q += " AND c.document_id=?"
        args.append(doc_id)
    rows = get_db().execute(q + " ORDER BY c.id", args).fetchall()
    done, t0 = 0, time.time()
    for i in range(0, len(rows), 64):
        part = rows[i:i + 64]
        vecs = embed_texts(s, model, [r["text"] for r in part])
        _store(model, [(r["id"], v) for r, v in zip(part, vecs)])
        done += len(part)
        if progress:
            progress("embed", done, len(rows))
    return {"model": model, "embedded": done, "seconds": round(time.time() - t0, 1)}


def embed_document(doc_id: int, s: Settings, progress=None) -> dict:
    return embed_missing(s, None, doc_id, progress)


# ---------------------------------------------------------------- in-memory matrix for dense search
_matrix_cache: dict = {"model": None, "ids": None, "mat": None, "n": -1}


def invalidate_cache() -> None:
    _matrix_cache.update(model=None, ids=None, mat=None, n=-1)


def load_matrix(model: str, doc_ids: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (chunk_ids, matrix, document_ids) for all chunks that have a vector for `model`."""
    con = get_db()
    n = con.execute("SELECT COUNT(*) FROM chunk_vectors WHERE model=?", (model,)).fetchone()[0]
    if _matrix_cache["model"] != model or _matrix_cache["n"] != n:
        rows = con.execute("SELECT v.chunk_id, v.vec, v.dim, c.document_id FROM chunk_vectors v JOIN chunks c "
                           "ON c.id=v.chunk_id WHERE v.model=? ORDER BY v.chunk_id", (model,)).fetchall()
        if rows:
            dim = rows[0]["dim"]
            rows = [r for r in rows if r["dim"] == dim]
            mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])
            ids = np.array([r["chunk_id"] for r in rows], dtype=np.int64)
            docs = np.array([r["document_id"] for r in rows], dtype=np.int64)
        else:
            mat, ids, docs = np.zeros((0, 1), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)
        _matrix_cache.update(model=model, ids=ids, mat=mat, n=n, docs=docs)
    ids, mat, docs = _matrix_cache["ids"], _matrix_cache["mat"], _matrix_cache["docs"]
    if doc_ids is not None and len(ids):
        keep = np.isin(docs, np.array(doc_ids, dtype=np.int64))
        return ids[keep], mat[keep], docs[keep]
    return ids, mat, docs
