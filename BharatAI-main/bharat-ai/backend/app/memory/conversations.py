"""Conversation history in SQLite + context trimming (Phase 5)."""
from __future__ import annotations

import time
import uuid

from ..core.tokens import estimate_tokens, trim_to_tokens
from .db import get_db, tx


def _now() -> float:
    return time.time()


def create_conversation(title: str = "New chat", *, response_language: str | None = None,
                        script_preference: str | None = None, kb_enabled: bool = False) -> dict:
    cid = uuid.uuid4().hex[:16]
    with tx() as con:
        con.execute("INSERT INTO conversations (id,title,created_at,updated_at,response_language,script_preference,"
                    "kb_enabled) VALUES (?,?,?,?,?,?,?)",
                    (cid, title, _now(), _now(), response_language, script_preference, int(kb_enabled)))
    return get_conversation(cid)


def get_conversation(cid: str) -> dict | None:
    r = get_db().execute("SELECT * FROM conversations WHERE id=?", (cid,)).fetchone()
    return dict(r) if r else None


def list_conversations(limit: int = 200) -> list[dict]:
    rows = get_db().execute(
        "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) AS n_messages "
        "FROM conversations c ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def update_conversation(cid: str, **fields) -> dict | None:
    allowed = {"title", "response_language", "script_preference", "kb_enabled"}
    bad = set(fields) - allowed
    if bad:
        raise ValueError(f"cannot change: {sorted(bad)}")
    if fields:
        sets = ", ".join(f"{k}=?" for k in fields)
        vals = [int(v) if k == "kb_enabled" else v for k, v in fields.items()]
        with tx() as con:
            con.execute(f"UPDATE conversations SET {sets}, updated_at=? WHERE id=?", (*vals, _now(), cid))
    return get_conversation(cid)


def delete_conversation(cid: str) -> bool:
    with tx() as con:
        return con.execute("DELETE FROM conversations WHERE id=?", (cid,)).rowcount > 0


def add_message(cid: str, role: str, content: str, meta: str | None = None) -> int:
    with tx() as con:
        cur = con.execute("INSERT INTO messages (conversation_id,role,content,created_at,meta) VALUES (?,?,?,?,?)",
                          (cid, role, content, _now(), meta))
        con.execute("UPDATE conversations SET updated_at=? WHERE id=?", (_now(), cid))
        return cur.lastrowid


def get_messages(cid: str) -> list[dict]:
    rows = get_db().execute("SELECT id,role,content,created_at,meta FROM messages WHERE conversation_id=? "
                            "ORDER BY id", (cid,)).fetchall()
    return [dict(r) for r in rows]


def delete_last_assistant(cid: str) -> None:
    """Used by 'regenerate': removes the final assistant message if there is one."""
    with tx() as con:
        r = con.execute("SELECT id, role FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 1",
                        (cid,)).fetchone()
        if r and r["role"] == "assistant":
            con.execute("DELETE FROM messages WHERE id=?", (r["id"],))


def trim_history(messages: list[dict], budget_tokens: int, max_messages: int = 24) -> tuple[list[dict], int]:
    """Keeps the newest messages that fit `budget_tokens`. The last message (the new question) is always kept;
    if it alone is too big it is shortened. Returns (kept_messages, number_dropped).
    Never starts the kept history with an assistant turn (models behave badly when a chat opens that way)."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    if not msgs:
        return [], 0
    last = dict(msgs[-1])
    if estimate_tokens(last["content"]) > budget_tokens:
        last["content"] = trim_to_tokens(last["content"], max(100, budget_tokens))
    used = estimate_tokens(last["content"]) + 8
    keep: list[dict] = []
    for m in reversed(msgs[:-1][-(max_messages - 1):]):
        cost = estimate_tokens(m["content"]) + 8
        if used + cost > budget_tokens:
            break
        keep.append(m)
        used += cost
    keep.reverse()
    while keep and keep[0]["role"] == "assistant":
        keep.pop(0)
    dropped = len(msgs) - 1 - len(keep)
    return keep + [last], dropped
