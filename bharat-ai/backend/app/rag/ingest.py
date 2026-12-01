"""Ingestion pipeline: file -> pages -> cleaned text -> chunks -> database (+ keyword index, + embeddings).

register()  creates the document row immediately (so the UI can show 'processing')
process()   does the heavy work; run it in a background thread for big files
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Callable

from ..core.settings import Settings
from ..lang.detect import detect
from ..memory.db import get_db, tx
from . import chunker, cleaner
from .pdf_parse import OcrEngine, ParseError, PageResult, parse_pdf, table_to_markdown
from .textproc import fts_body

SUPPORTED = {".pdf", ".txt", ".md", ".pptx", ".docx"}
Progress = Callable[[str, int, int], None]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def register(path: str, name: str | None = None) -> tuple[int, bool]:
    """Returns (document_id, is_new). A file with the same content is not added twice."""
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED:
        raise ParseError(f"Unsupported file type '{p.suffix}'. Supported: {', '.join(sorted(SUPPORTED))}")
    digest = sha256_file(path)
    con = get_db()
    row = con.execute("SELECT id, status FROM documents WHERE sha256=?", (digest,)).fetchone()
    if row and row["status"] in ("ready", "processing"):
        return row["id"], False
    if row:  # earlier attempt failed: start clean
        delete_document(row["id"])
    with tx() as c:
        cur = c.execute("INSERT INTO documents (name, sha256, status, added_at) VALUES (?,?,?,?)",
                        (name or p.name, digest, "processing", time.time()))
        return cur.lastrowid, True


def delete_document(doc_id: int) -> bool:
    with tx() as con:
        ids = [r[0] for r in con.execute("SELECT id FROM chunks WHERE document_id=?", (doc_id,))]
        for i in range(0, len(ids), 500):  # FTS5 table is not covered by foreign keys
            part = ids[i:i + 500]
            con.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({','.join('?' * len(part))})", part)
        return con.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount > 0


def _read_text_file(path: str) -> list[PageResult]:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    else:
        text = raw.decode("utf-8", "replace")
    # no real pages in a text file: make virtual pages of about 3000 characters so citations still point somewhere
    pages, buf, n = [], "", 1
    for para in re.split(r"\n\s*\n", text):
        if buf and len(buf) + len(para) > 3000:
            pages.append(PageResult(n, buf.strip(), "text", quality=1.0))
            buf, n = "", n + 1
        buf += para + "\n\n"
    if buf.strip():
        pages.append(PageResult(n, buf.strip(), "text", quality=1.0))
    return pages


def _read_pptx_file(path: str) -> list[PageResult]:
    pages: list[PageResult] = []
    with zipfile.ZipFile(path, "r") as zf:
        slides = []
        for name in zf.namelist():
            m = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", name)
            if m:
                slides.append((int(m.group(1)), name))
        slides.sort(key=lambda x: x[0])
        for slide_no, name in slides:
            root = ET.fromstring(zf.read(name))
            texts = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
            body = "\n".join(t.strip() for t in texts if t.strip())
            pages.append(PageResult(slide_no, body, "text", quality=1.0))
    return pages


def _read_docx_file(path: str) -> list[PageResult]:
    with zipfile.ZipFile(path, "r") as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    paras: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [el.text for el in p.iter() if el.tag.endswith("}t") and el.text]
            line = "".join(texts).strip()
            if line:
                paras.append(line)
    pages, buf, n = [], "", 1
    for para in paras:
        if buf and len(buf) + len(para) > 3000:
            pages.append(PageResult(n, buf.strip(), "text", quality=1.0))
            buf, n = "", n + 1
        buf += para + "\n\n"
    if buf.strip():
        pages.append(PageResult(n, buf.strip(), "text", quality=1.0))
    return pages


def process(doc_id: int, path: str, settings: Settings, progress: Progress | None = None,
            *, embed: bool = True, use_ocr: bool = True, ocr: OcrEngine | None = None) -> dict:
    """Parses, cleans, chunks and stores. Never raises: failures are recorded on the document row."""
    con = get_db()
    try:
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            if ocr is None and use_ocr:
                ocr = OcrEngine(settings.tesseract_cmd, settings.ocr_langs)
            res = parse_pdf(path, ocr=ocr, use_ocr=use_ocr, progress=progress)
            pages, warnings, n_pages = res.pages, list(res.warnings), res.n_pages
        elif ext == ".pptx":
            pages = _read_pptx_file(path)
            warnings, n_pages = [], len(pages)
        elif ext == ".docx":
            pages = _read_docx_file(path)
            warnings, n_pages = [], len(pages)
        else:
            pages = _read_text_file(path)
            warnings, n_pages = [], len(pages)

        # clean the usable pages (header/footer removal needs to see all of them together)
        usable = [p for p in pages if p.method in ("text", "ocr") and p.text.strip()]
        cleaned = cleaner.clean_document([p.text for p in usable])
        for p, t in zip(usable, cleaned):
            p.text = t
            if t.strip():
                p.method = p.method  # unchanged; kept for clarity
        with tx() as c:
            c.execute("DELETE FROM pages WHERE document_id=?", (doc_id,))
            for p in pages:
                lang = detect(p.text[:1500]).language if p.text.strip() else None
                c.execute("INSERT INTO pages (document_id,page_no,text,method,legacy_font,legacy_reason,quality,lang,"
                          "n_tables,note) VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (doc_id, p.page_no, p.text, p.method, int(p.legacy), p.legacy_reason or None, p.quality,
                           lang, len(p.tables), p.note or None))

        if progress:
            progress("chunk", 0, 1)
        chunks = chunker.chunk_pages([(p.page_no, p.text) for p in usable if p.text.strip()])
        # tables become their own chunks (kind='table') so a question about a figure can find the row
        table_rows = []
        for p in pages:
            for idx, t in enumerate(p.tables):
                md = table_to_markdown(t)
                if md:
                    table_rows.append((p.page_no, idx, len(t), max(len(r) for r in t), md))
                    for part in _split_table(md):
                        chunks.append(chunker.Chunk(part, p.page_no, p.page_no, _tok(part), "table"))
        with tx() as c:
            c.execute("DELETE FROM doc_tables WHERE document_id=?", (doc_id,))
            c.executemany("INSERT INTO doc_tables (document_id,page_no,idx,n_rows,n_cols,markdown) VALUES (?,?,?,?,?,?)",
                          [(doc_id, *r) for r in table_rows])
            old = [r[0] for r in c.execute("SELECT id FROM chunks WHERE document_id=?", (doc_id,))]
            for i in range(0, len(old), 500):
                part = old[i:i + 500]
                c.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({','.join('?' * len(part))})", part)
            c.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
            for ordn, ch in enumerate(chunks):
                lang = detect(ch.text[:800]).language
                cur = c.execute("INSERT INTO chunks (document_id,ord,page_start,page_end,text,tokens,lang,kind) "
                                "VALUES (?,?,?,?,?,?,?,?)",
                                (doc_id, ordn, ch.page_start, ch.page_end, ch.text, ch.tokens, lang, ch.kind))
                c.execute("INSERT INTO chunks_fts (rowid, body) VALUES (?,?)", (cur.lastrowid, fts_body(ch.text)))

        by_method: dict[str, int] = {}
        for p in pages:
            by_method[p.method] = by_method.get(p.method, 0) + 1
        meta = {"pages_by_method": by_method, "legacy_pages": [p.page_no for p in pages if p.legacy],
                "skipped_pages": [p.page_no for p in pages if p.method in ("skipped", "empty")],
                "tables": len(table_rows), "warnings": warnings}
        status, error = "ready", None
        if not chunks:
            status = "failed"
            error = "No readable text was found in this file. " + (warnings[0] if warnings else "")
        with tx() as c:
            c.execute("UPDATE documents SET n_pages=?, n_chunks=?, status=?, error=?, meta=? WHERE id=?",
                      (n_pages, len(chunks), status, error, json.dumps(meta, ensure_ascii=False), doc_id))

        if embed and chunks:
            try:
                from . import embeddings
                if progress:
                    progress("embed", 0, len(chunks))
                info = embeddings.embed_document(doc_id, settings, progress=progress)
                meta["embedding"] = info
            except Exception as e:  # keyword search still works without vectors
                meta["embedding"] = {"error": str(e)}
                meta["warnings"].append(f"Embeddings failed ({e}); keyword search still works.")
            with tx() as c:
                c.execute("UPDATE documents SET meta=? WHERE id=?", (json.dumps(meta, ensure_ascii=False), doc_id))
        return {"document_id": doc_id, "status": status, "chunks": len(chunks), "meta": meta}
    except Exception as e:
        with tx() as c:
            c.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(e), doc_id))
        return {"document_id": doc_id, "status": "failed", "error": str(e)}


def _tok(text: str) -> int:
    from ..core.tokens import estimate_tokens
    return estimate_tokens(text)


def _split_table(md: str, max_tokens: int = chunker.MAX_TOKENS) -> list[str]:
    """A long table is split by rows; the header row is repeated in every part."""
    lines = md.split("\n")
    if _tok(md) <= max_tokens or len(lines) <= 3:
        return [md]
    head, rows = lines[:2], lines[2:]
    parts, cur = [], []
    for r in rows:
        if cur and _tok("\n".join(head + cur + [r])) > max_tokens:
            parts.append("\n".join(head + cur))
            cur = []
        cur.append(r)
    if cur:
        parts.append("\n".join(head + cur))
    return parts


def ingest_file(path: str, settings: Settings, name: str | None = None, **kw) -> dict:
    doc_id, new = register(path, name)
    if not new:
        return {"document_id": doc_id, "status": "duplicate"}
    return process(doc_id, path, settings, **kw)
