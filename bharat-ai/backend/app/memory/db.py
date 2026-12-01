"""SQLite storage (one file: backend/data/bharat.db). Conversations (Part 4) and the knowledge base (Part 5).

Everything is local. WAL mode keeps the file safe if the app is closed in the middle of a write.
Schema changes go through MIGRATIONS (append only); PRAGMA user_version records how far a file has got.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Where user data lives. Installed app: %LOCALAPPDATA%\\BharatAI (set through BHARAT_HOME). Dev: backend/data."""
    return Path(os.environ.get("BHARAT_HOME") or (BACKEND_DIR / "data"))


def db_path() -> Path:
    return Path(os.environ.get("BHARAT_DB") or (data_dir() / "bharat.db"))


MIGRATIONS = [
    # 1: conversations
    """
    CREATE TABLE conversations (
        id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT 'New chat',
        created_at REAL NOT NULL, updated_at REAL NOT NULL,
        response_language TEXT, script_preference TEXT, kb_enabled INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
        content TEXT NOT NULL, created_at REAL NOT NULL, meta TEXT
    );
    CREATE INDEX idx_messages_conv ON messages(conversation_id, id);
    """,
    # 2: knowledge base
    """
    CREATE TABLE documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
        n_pages INTEGER NOT NULL DEFAULT 0, n_chunks INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'processing', error TEXT, added_at REAL NOT NULL, meta TEXT
    );
    CREATE TABLE pages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        page_no INTEGER NOT NULL, text TEXT NOT NULL DEFAULT '',
        method TEXT NOT NULL,            -- text | ocr | empty | skipped
        legacy_font INTEGER NOT NULL DEFAULT 0, legacy_reason TEXT,
        quality REAL NOT NULL DEFAULT 0, lang TEXT, n_tables INTEGER NOT NULL DEFAULT 0, note TEXT,
        UNIQUE (document_id, page_no)
    );
    CREATE TABLE chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        ord INTEGER NOT NULL, page_start INTEGER NOT NULL, page_end INTEGER NOT NULL,
        text TEXT NOT NULL, tokens INTEGER NOT NULL, lang TEXT, kind TEXT NOT NULL DEFAULT 'text'
    );
    CREATE INDEX idx_chunks_doc ON chunks(document_id, ord);
    CREATE TABLE chunk_vectors (
        chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
        model TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL,
        PRIMARY KEY (chunk_id, model)
    );
    CREATE TABLE doc_tables (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        page_no INTEGER NOT NULL, idx INTEGER NOT NULL, n_rows INTEGER NOT NULL, n_cols INTEGER NOT NULL,
        markdown TEXT NOT NULL
    );
    CREATE VIRTUAL TABLE chunks_fts USING fts5(body, tokenize='unicode61');
    """,
]

_local = threading.local()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA synchronous = NORMAL")
    ver = con.execute("PRAGMA user_version").fetchone()[0]
    for i in range(ver, len(MIGRATIONS)):
        con.executescript(MIGRATIONS[i])
        con.execute(f"PRAGMA user_version = {i + 1}")
        con.commit()
    return con


def get_db() -> sqlite3.Connection:
    """One connection per thread and per database path (tests point BHARAT_DB at a temp file)."""
    p = db_path()
    cur = getattr(_local, "con", None)
    if cur is None or getattr(_local, "path", None) != str(p):
        if cur is not None:
            cur.close()
        _local.con, _local.path = _connect(p), str(p)
    return _local.con


@contextmanager
def tx():
    con = get_db()
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise


def close_db() -> None:
    cur = getattr(_local, "con", None)
    if cur is not None:
        cur.close()
        _local.con = None
