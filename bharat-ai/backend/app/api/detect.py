"""POST /detect and POST /route: inspect language detection and routing without calling the model."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..lang.detect import detect
from ..lang.router import route

router = APIRouter()


class DetectRequest(BaseModel):
    text: str = Field(min_length=0, max_length=20000)


class RouteRequest(DetectRequest):
    prior_text: str | None = None
    response_language: str = "auto"
    script_preference: Literal["auto", "native", "roman"] = "auto"
    fewshot_k: int = Field(default=6, ge=0, le=12)


@router.post("/detect")
def detect_endpoint(req: DetectRequest):
    return detect(req.text).to_dict()


@router.post("/route")
def route_endpoint(req: RouteRequest):
    prior = detect(req.prior_text) if req.prior_text else None
    try:
        plan = route(detect(req.text), req.text, prior=prior, response_language=req.response_language,
                     script_preference=req.script_preference, fewshot_k=req.fewshot_k)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {**plan.to_dict(), "system_addendum_preview": plan.system_addendum[:600]}
