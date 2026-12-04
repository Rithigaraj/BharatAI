"""Part 7 endpoints (conditional extras). See services/extras.py and docs/PART7_DECISIONS.md."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..core.ollama_client import OllamaError
from ..core.settings import get_settings
from ..services import extras

router = APIRouter(prefix="/extras")


class TextReq(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: str = Field(min_length=2, max_length=5)
    style: str = Field(default="native", pattern="^(native|roman)$")


def _wrap(fn, *a):
    try:
        return fn(*a)
    except (extras.ExtraError, OllamaError) as e:
        raise HTTPException(422, str(e))


@router.post("/transliterate")
async def transliterate(req: TextReq):
    return {"text": await asyncio.to_thread(_wrap, extras.transliterate, get_settings(), req.text, req.language)}


@router.post("/translate")
async def translate(req: TextReq):
    return {"text": await asyncio.to_thread(_wrap, extras.translate, get_settings(), req.text, req.language, req.style)}


@router.get("/voices")
async def voices():
    return await asyncio.to_thread(_wrap, extras.voices)


@router.post("/speak")
async def speak(req: TextReq):
    wav = await asyncio.to_thread(_wrap, extras.speak_wav, req.text, req.language)
    return Response(content=wav, media_type="audio/wav")
