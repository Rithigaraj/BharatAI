"""Conversations API + the full chat endpoint (Part 4, with optional knowledge-base answers from Part 5C)."""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..core.settings import get_settings
from ..memory import conversations as conv
from ..rag.answer import make_retriever
from ..services.chat_service import ChatOptions, run_chat

router = APIRouter()


class NewConversation(BaseModel):
    title: str = "New chat"
    response_language: str | None = None
    script_preference: str | None = None
    kb_enabled: bool = False


class PatchConversation(BaseModel):
    title: str | None = None
    response_language: str | None = None
    script_preference: str | None = None
    kb_enabled: bool | None = None


class SendMessage(BaseModel):
    message: str = Field(default="", max_length=20000)
    response_language: str | None = None
    script_preference: str | None = None
    use_kb: bool | None = None
    doc_ids: list[int] | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    regenerate: bool = False


def _get(cid: str) -> dict:
    c = conv.get_conversation(cid)
    if c is None:
        raise HTTPException(404, "Conversation not found.")
    return c


@router.get("/conversations")
def list_all():
    return conv.list_conversations()


@router.post("/conversations")
def create(req: NewConversation):
    for v, ok in ((req.script_preference, {None, "auto", "native", "roman"}),):
        if v not in ok:
            raise HTTPException(422, "script_preference must be auto, native or roman")
    return conv.create_conversation(req.title, response_language=req.response_language,
                                    script_preference=req.script_preference, kb_enabled=req.kb_enabled)


@router.get("/conversations/{cid}")
def get_one(cid: str):
    c = _get(cid)
    msgs = conv.get_messages(cid)
    for m in msgs:
        m["meta"] = json.loads(m["meta"]) if m.get("meta") else None
    return {**c, "messages": msgs}


@router.patch("/conversations/{cid}")
def patch(cid: str, req: PatchConversation):
    _get(cid)
    fields = {k: v for k, v in req.model_dump().items() if v is not None}
    if fields.get("script_preference") not in (None, "auto", "native", "roman"):
        raise HTTPException(422, "script_preference must be auto, native or roman")
    return conv.update_conversation(cid, **fields)


@router.delete("/conversations/{cid}")
def delete(cid: str):
    if not conv.delete_conversation(cid):
        raise HTTPException(404, "Conversation not found.")
    return {"deleted": cid}


@router.post("/conversations/{cid}/chat")
async def chat(cid: str, req: SendMessage):
    _get(cid)
    s = get_settings()
    if not req.regenerate and not req.message.strip():
        raise HTTPException(422, "message is empty")
    opts = ChatOptions(response_language=req.response_language, script_preference=req.script_preference,
                       use_kb=req.use_kb, doc_ids=req.doc_ids, model=req.model, temperature=req.temperature,
                       regenerate=req.regenerate)

    async def events():
        try:
            async for ev in run_chat(s, cid, req.message, opts, retriever=make_retriever(s)):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:  # never leave the browser hanging on a half-open stream
            yield f"data: {json.dumps({'type': 'error', 'message': f'Unexpected error: {e}'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
