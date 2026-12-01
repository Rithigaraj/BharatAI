"""POST /chat/routed - /chat plus language detection and routing (Part 3).

Same request/response shape as /chat (Part 2, untouched), with extra optional fields. The stream gets one extra
event right after "start":  {"type":"route", ...plan...}.  Part 4 will fold this into /chat with history + checker.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import Field

from ..core.ollama_client import OllamaError, OllamaUnavailable, build_payload, stream_chat
from ..core.settings import get_settings
from ..lang.detect import detect
from ..lang.router import compose_system_prompt, route
from .chat import ChatRequest, sse

router = APIRouter()


class RoutedChatRequest(ChatRequest):
    response_language: str = "auto"
    script_preference: Literal["auto", "native", "roman"] = "auto"
    fewshot_k: int = Field(default=6, ge=0, le=12)


@router.post("/chat/routed")
async def chat_routed(req: RoutedChatRequest):
    if req.messages[-1].role != "user":
        raise HTTPException(422, "The last message must have role 'user'.")
    s = get_settings()
    users = [m.content for m in req.messages if m.role == "user"]
    latest = users[-1]
    prior = next((d for d in (detect(t) for t in reversed(users[:-1])) if d.language != "und"), None)
    try:
        plan = route(detect(latest), latest, prior=prior, response_language=req.response_language,
                     script_preference=req.script_preference, fewshot_k=req.fewshot_k)
    except ValueError as e:
        raise HTTPException(422, str(e))

    msgs = [m.model_dump() for m in req.messages if m.role != "system"]
    client_system = next((m.content for m in req.messages if m.role == "system"), s.system_prompt)
    msgs.insert(0, {"role": "system", "content": compose_system_prompt(client_system, plan)})
    body = build_payload(s, msgs, model=req.model, stream=True, num_predict=req.num_predict,
                         temperature=req.temperature, use_system_prompt=False)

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
        return {"text": "".join(text), "stats": stats, "route": plan.to_dict()}

    async def events():
        yield sse({"type": "start", "model": body["model"]})
        yield sse({"type": "route", **plan.to_dict()})
        try:
            async for ev in stream_chat(s, body):
                yield sse(ev)
        except OllamaError as e:
            yield sse({"type": "error", "message": str(e)})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
