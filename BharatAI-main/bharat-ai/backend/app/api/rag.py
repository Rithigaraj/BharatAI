"""Knowledge-base API (Part 5 / 6A): upload, list, inspect, delete, search, reindex, status."""
from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..core.settings import get_settings
from ..memory.db import data_dir, get_db
from ..rag import embeddings, ingest, retrieval
from ..rag.pdf_parse import OcrEngine, ParseError

router = APIRouter(prefix="/rag")
MAX_UPLOAD = 300 * 1024 * 1024
PROGRESS: dict[int, dict] = {}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|keyword|dense)$")
    doc_ids: list[int] | None = None
    with_text: bool = True


def _doc_row(r) -> dict:
    d = dict(r)
    d["meta"] = json.loads(d["meta"]) if d.get("meta") else {}
    d["progress"] = PROGRESS.get(d["id"])
    return d


@router.get("/status")
def status():
    s = get_settings()
    ocr = OcrEngine(s.tesseract_cmd, s.ocr_langs)
    con = get_db()
    return {
        "embedding_model": embeddings.resolve_model(s),
        "embed_setting": s.embed_model,
        "ocr": {"available": ocr.available, "languages": ocr.langs, "missing": getattr(ocr, "missing", []),
                "problem": ocr.problem or None},
        "documents": con.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
        "chunks": con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        "vectors": [dict(r) for r in con.execute("SELECT model, COUNT(*) AS n FROM chunk_vectors GROUP BY model")],
    }


@router.get("/documents")
def list_documents():
    rows = get_db().execute("SELECT * FROM documents ORDER BY added_at DESC").fetchall()
    return [_doc_row(r) for r in rows]


@router.get("/documents/{doc_id}")
def get_document(doc_id: int):
    con = get_db()
    r = con.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "Document not found.")
    pages = con.execute("SELECT page_no, method, legacy_font, legacy_reason, quality, lang, n_tables, note, "
                        "LENGTH(text) AS chars FROM pages WHERE document_id=? ORDER BY page_no", (doc_id,)).fetchall()
    return {**_doc_row(r), "pages": [dict(p) for p in pages]}


@router.get("/documents/{doc_id}/pages/{page_no}")
def get_page(doc_id: int, page_no: int):
    r = get_db().execute("SELECT * FROM pages WHERE document_id=? AND page_no=?", (doc_id, page_no)).fetchone()
    if r is None:
        raise HTTPException(404, "Page not found.")
    return dict(r)


@router.get("/chunks/{chunk_id}")
def get_chunk(chunk_id: int):
    r = get_db().execute("SELECT c.*, d.name AS doc_name FROM chunks c JOIN documents d ON d.id=c.document_id "
                         "WHERE c.id=?", (chunk_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "Chunk not found.")
    return dict(r)


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int):
    if not ingest.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    embeddings.invalidate_cache()
    return {"deleted": doc_id}


def _worker(doc_id: int, path: str) -> None:
    s = get_settings()

    def progress(stage: str, done: int, total: int) -> None:
        PROGRESS[doc_id] = {"stage": stage, "done": done, "total": total}

    try:
        ingest.process(doc_id, path, s, progress)
    finally:
        PROGRESS.pop(doc_id, None)


@router.post("/documents")
async def upload(request: Request, filename: str):
    """Raw-body upload (no multipart package needed):  POST /rag/documents?filename=report.pdf  body = file bytes."""
    name = re.sub(r"[^\w.\- ()]", "_", Path(filename).name, flags=re.U)[:120] or "document"
    if Path(name).suffix.lower() not in ingest.SUPPORTED:
        raise HTTPException(415, f"Unsupported file type. Supported: {', '.join(sorted(ingest.SUPPORTED))}")
    declared = int(request.headers.get("content-length") or 0)
    if declared > MAX_UPLOAD:
        raise HTTPException(413, "File is larger than 300 MB.")
    upload_dir = data_dir() / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / f"{uuid.uuid4().hex[:8]}_{name}"
    size = 0
    with open(path, "wb") as f:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD:
                f.close()
                path.unlink(missing_ok=True)
                raise HTTPException(413, "File is larger than 300 MB.")
            f.write(chunk)
    if size == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "The upload was empty.")
    try:
        doc_id, new = ingest.register(str(path), name)
    except ParseError as e:
        path.unlink(missing_ok=True)
        raise HTTPException(415, str(e))
    if not new:
        path.unlink(missing_ok=True)
        return {"document_id": doc_id, "status": "duplicate", "message": "This file is already in the knowledge base."}
    PROGRESS[doc_id] = {"stage": "queued", "done": 0, "total": 1}
    threading.Thread(target=_worker, args=(doc_id, str(path)), daemon=True).start()
    return {"document_id": doc_id, "status": "processing"}


@router.post("/search")
def search(req: SearchRequest):
    ret = retrieval.search(get_settings(), req.query, top_k=req.top_k, doc_ids=req.doc_ids, mode=req.mode)
    return ret.to_dict(with_text=req.with_text)


@router.post("/reindex")
def reindex():
    """Embeds every chunk that has no vector for the current embedding model (after switching models)."""
    try:
        return embeddings.embed_missing(get_settings())
    except embeddings.EmbeddingError as e:
        raise HTTPException(502, str(e))
