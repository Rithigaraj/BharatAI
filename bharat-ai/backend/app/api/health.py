"""GET /health, GET/PUT /settings."""
from __future__ import annotations

from dataclasses import asdict

import psutil
from fastapi import APIRouter, Body, HTTPException

from ..core.ollama_client import OllamaError, get_json
from ..core.settings import get_settings, update_settings

router = APIRouter()


@router.get("/health")
async def health():
    s = get_settings()
    ollama = {"reachable": False, "version": None, "model_installed": False, "loaded_models": [], "error": None}
    try:
        ollama["version"] = (await get_json(s, "/api/version")).get("version")
        tags = (await get_json(s, "/api/tags")).get("models", [])
        names = {m.get("name") for m in tags} | {m.get("model") for m in tags}
        ollama["reachable"] = True
        ollama["model_installed"] = s.model in names or f"{s.model}:latest" in names
        ps = (await get_json(s, "/api/ps")).get("models", [])
        ollama["loaded_models"] = [m.get("name") for m in ps]
    except OllamaError as e:
        ollama["error"] = str(e)
    vm = psutil.virtual_memory()
    ok = ollama["reachable"] and ollama["model_installed"]
    return {
        "status": "ok" if ok else "degraded",
        "model": s.model,
        "ollama": ollama,
        "ram_gb": {"total": round(vm.total / 1024**3, 1), "used": round(vm.used / 1024**3, 1)},
        "hint": None if ok else (ollama["error"] or f"Run: ollama pull {s.model}"),
    }


@router.get("/settings")
async def read_settings():
    return asdict(get_settings())


@router.put("/settings")
async def write_settings(patch: dict = Body(...)):
    try:
        return asdict(update_settings(patch))
    except ValueError as e:
        raise HTTPException(422, str(e))
