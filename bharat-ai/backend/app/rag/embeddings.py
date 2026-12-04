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
import json
import time
from pathlib import Path

import numpy as np
import requests

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - optional dependency / env-specific
    faiss = None

from ..core.settings import Settings
from ..memory.db import data_dir, get_db, tx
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


# ---------------------------------------------------------------- in-memory matrix / FAISS index for dense search
_matrix_cache: dict = {"model": None, "ids": None, "mat": None, "n": -1, "docs": None}
_faiss_cache: dict = {"model": None, "n": -1, "index": None}


def invalidate_cache() -> None:
    _matrix_cache.update(model=None, ids=None, mat=None, n=-1, docs=None)
    _faiss_cache.update(model=None, n=-1, index=None)


def _faiss_paths(model: str) -> tuple[Path, Path]:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in model)[:80] or "model"
    base = data_dir() / "faiss"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{safe}.index", base / f"{safe}.meta.json"


def _build_faiss_index(model: str):
    if faiss is None:
        return None
    rows = get_db().execute("SELECT v.chunk_id, v.vec, v.dim FROM chunk_vectors v WHERE v.model=? ORDER BY v.chunk_id",
                            (model,)).fetchall()
    if not rows:
        return None
    dim = int(rows[0]["dim"])
    rows = [r for r in rows if int(r["dim"]) == dim]
    if not rows:
        return None
    mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32).copy() for r in rows]).astype(np.float32)
    # Ensure normalized for cosine similarity via inner product
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    ids = np.array([int(r["chunk_id"]) for r in rows], dtype=np.int64)
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    index.add_with_ids(mat, ids)
    try:
        ipath, mpath = _faiss_paths(model)
        faiss.write_index(index, str(ipath))
        mpath.write_text(json.dumps({"model": model, "dim": dim, "n": int(index.ntotal)}), encoding="utf-8")
    except Exception:
        pass
    return index


def load_faiss_index(model: str):
    """Load or build a FAISS index for model vectors. Returns None when FAISS unavailable/no vectors."""
    if faiss is None:
        return None
    n = get_db().execute("SELECT COUNT(*) FROM chunk_vectors WHERE model=?", (model,)).fetchone()[0]
    if _faiss_cache.get("model") == model and _faiss_cache.get("n") == n and _faiss_cache.get("index") is not None:
        return _faiss_cache["index"]
    # Try loading persisted index if count matches
    ipath, mpath = _faiss_paths(model)
    index = None
    try:
        if ipath.exists() and mpath.exists():
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            if int(meta.get("n", -1)) == int(n) and meta.get("model") == model:
                index = faiss.read_index(str(ipath))
                if hasattr(index, "ntotal") and int(index.ntotal) != int(n):
                    index = None
    except Exception:
        index = None
    if index is None:
        index = _build_faiss_index(model)
    _faiss_cache.update(model=model, n=n, index=index)
    return index


def faiss_search(model: str, query_vec: np.ndarray, top_k: int, doc_ids: list[int] | None = None) -> list[tuple[int, float]]:
    """Dense search using FAISS. Returns [(chunk_id, cosine_score), ...] or [] on fallback."""
    index = load_faiss_index(model)
    if index is None or not top_k:
        return []
    q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1).copy()
    norm = float(np.linalg.norm(q))
    if norm:
        q /= norm
    # Overfetch when filtering by doc_ids, then filter.
    k = min(max(top_k * (8 if doc_ids else 1), top_k), int(index.ntotal) or top_k)
    try:
        scores, ids = index.search(q, k)
    except Exception:
        return []
    allowed = set(int(d) for d in doc_ids) if doc_ids else None
    out: list[tuple[int, float]] = []
    if allowed is not None:
        # Need doc_id mapping for chunk ids; query DB once for candidate ids.
        cand = [int(i) for i in ids[0].tolist() if i != -1]
        if cand:
            ph = ",".join("?" * len(cand))
            rows = get_db().execute(f"SELECT id, document_id FROM chunks WHERE id IN ({ph})", cand).fetchall()
            doc_by_chunk = {int(r["id"]): int(r["document_id"]) for r in rows}
        else:
            doc_by_chunk = {}
    for cid, sc in zip(ids[0].tolist(), scores[0].tolist()):
        if cid == -1:
            continue
        cid = int(cid)
        if allowed is not None and doc_by_chunk.get(cid) not in allowed:
            continue
        out.append((cid, float(sc)))
        if len(out) >= top_k:
            break
    return out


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
