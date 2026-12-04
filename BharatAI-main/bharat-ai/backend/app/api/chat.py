"""POST /chat - streaming (Server-Sent Events) or one-shot chat."""
from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..core.ollama_client import OllamaError, OllamaUnavailable, build_payload, stream_chat
from ..core.settings import get_settings

router = APIRouter()


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None
    stream: bool = True
    use_system_prompt: bool = True
    temperature: float | None = Field(default=None, ge=0, le=2)
    num_predict: int | None = Field(default=None, ge=1, le=4096)


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@router.post("/chat")
async def chat(req: ChatRequest):
    if req.messages[-1].role != "user":
        raise HTTPException(422, "The last message must have role 'user'.")
    s = get_settings()
    body = build_payload(
        s, [m.model_dump() for m in req.messages], model=req.model, stream=True,
        num_predict=req.num_predict, temperature=req.temperature,
        use_system_prompt=req.use_system_prompt,
    )

    if not req.stream:
        text, stats = [], None
        try:
            async for ev in stream_chat(s, body):
                if ev["type"] == "token":
                    text.append(ev["text"])
                else:
                    stats = ev["stats"]
        except OllamaUnavailable as e:
            raise HTTPException(503, str(e))
        except OllamaError as e:
            raise HTTPException(502, str(e))
        return {"text": "".join(text), "stats": stats}

    async def events():
        yield sse({"type": "start", "model": body["model"]})
        try:
            async for ev in stream_chat(s, body):
                yield sse(ev)
        except OllamaError as e:
            yield sse({"type": "error", "message": str(e)})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
