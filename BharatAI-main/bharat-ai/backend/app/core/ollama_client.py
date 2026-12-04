"""Thin client for the local Ollama server.

- stream_chat(): async generator used by the FastAPI service.
- chat_sync():   blocking version used by the evaluation harness.
Both build the request with build_payload(), so the API and the eval tests
exercise exactly the same model settings and system prompt.
"""
from __future__ import annotations

import json
import time
from typing import AsyncIterator

import httpx
import requests

from .settings import Settings


class OllamaError(Exception):
    pass


class OllamaUnavailable(OllamaError):
    pass


UNAVAILABLE_MSG = "Cannot reach Ollama at {host}. Start the Ollama app (system tray) and try again."


def build_messages(s: Settings, messages: list[dict], use_system_prompt: bool = True) -> list[dict]:
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    has_system = bool(msgs) and msgs[0]["role"] == "system"
    if use_system_prompt and s.system_prompt.strip() and not has_system:
        msgs.insert(0, {"role": "system", "content": s.system_prompt})
    return msgs


THINKING_FAMILIES = ("qwen3", "deepseek-r1", "gpt-oss", "magistral", "qwq", "gemma4", "qwen3.5")


def _supports_think(model: str) -> bool:
    m = (model or "").lower()
    return any(f in m for f in THINKING_FAMILIES)


def build_payload(s: Settings, messages: list[dict], *, model: str | None = None, stream: bool = True,
                  num_predict: int | None = None, temperature: float | None = None,
                  use_system_prompt: bool = True) -> dict:
    name = model or s.model
    payload = {
        "model": name,
        "stream": stream,
        "keep_alive": s.keep_alive,
        "messages": build_messages(s, messages, use_system_prompt),
        "options": {
            "num_ctx": s.num_ctx,
            "num_predict": num_predict or s.num_predict,
            "temperature": s.temperature if temperature is None else temperature,
        },
    }
    # qwen2.5 and most other models have no 'think' switch: sending it costs an error and a retry on every call
    if s.think or _supports_think(name):
        payload["think"] = bool(s.think)
    return payload


def make_stats(final: dict, ttft: float | None, total: float, model: str) -> dict:
    ev, ed = final.get("eval_count", 0), final.get("eval_duration", 0)
    return {
        "model": model,
        "ttft_s": round(ttft, 2) if ttft is not None else None,
        "total_s": round(total, 2),
        "out_tokens": ev,
        "gen_tok_s": round(ev / (ed / 1e9), 1) if ed else 0.0,
        "prompt_tokens": final.get("prompt_eval_count", 0),
        "load_s": round(final.get("load_duration", 0) / 1e9, 2),
        "done_reason": final.get("done_reason"),
    }


def friendly_error(status: int, text: str, model: str) -> str:
    if status == 404 or "not found" in text.lower():
        return f"Model '{model}' is not installed. Run:  ollama pull {model}"
    try:
        return json.loads(text).get("error", text)
    except Exception:
        return text or f"Ollama returned HTTP {status}"


async def stream_chat(s: Settings, body: dict) -> AsyncIterator[dict]:
    """Yields {"type":"token","text":...} events, then one {"type":"done","stats":{...}}.

    If the caller disconnects, the generator is closed, the HTTP connection to
    Ollama is dropped and Ollama stops generating.
    """
    url = s.ollama_host.rstrip("/") + "/api/chat"
    timeout = httpx.Timeout(s.request_timeout_s, connect=5.0)
    t0 = time.perf_counter()
    first = None
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in (1, 2):
                async with client.stream("POST", url, json=body) as r:
                    if r.status_code != 200:
                        err = (await r.aread()).decode("utf-8", "replace")
                        if r.status_code == 400 and attempt == 1 and "think" in body and "think" in err.lower():
                            body = {k: v for k, v in body.items() if k != "think"}  # model has no 'think'
                            continue
                        raise OllamaError(friendly_error(r.status_code, err, body["model"]))
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        d = json.loads(line)
                        if "error" in d:
                            raise OllamaError(friendly_error(500, d["error"], body["model"]))
                        piece = d.get("message", {}).get("content", "")
                        if piece:
                            if first is None:
                                first = time.perf_counter() - t0
                            yield {"type": "token", "text": piece}
                        if d.get("done"):
                            stats = make_stats(d, first, time.perf_counter() - t0, body["model"])
                            yield {"type": "done", "stats": stats}
                            return
                    raise OllamaError("Ollama closed the stream before finishing.")
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise OllamaUnavailable(UNAVAILABLE_MSG.format(host=s.ollama_host))


def chat_sync(s: Settings, body: dict) -> tuple[str, dict]:
    """Blocking chat for scripts. Returns (full_text, stats). Raises OllamaError."""
    url = s.ollama_host.rstrip("/") + "/api/chat"
    for attempt in (1, 2):
        t0 = time.perf_counter()
        first, parts, final = None, [], {}
        try:
            r = requests.post(url, json=body, stream=True, timeout=(5, s.request_timeout_s))
        except requests.ConnectionError:
            raise OllamaUnavailable(UNAVAILABLE_MSG.format(host=s.ollama_host))
        if r.status_code != 200:
            if r.status_code == 400 and attempt == 1 and "think" in body and "think" in r.text.lower():
                body = {k: v for k, v in body.items() if k != "think"}
                continue
            raise OllamaError(friendly_error(r.status_code, r.text, body["model"]))
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            if "error" in d:
                raise OllamaError(friendly_error(500, d["error"], body["model"]))
            piece = d.get("message", {}).get("content", "")
            if piece and first is None:
                first = time.perf_counter() - t0
            parts.append(piece)
            if d.get("done"):
                final = d
        return "".join(parts), make_stats(final, first, time.perf_counter() - t0, body["model"])
    raise OllamaError("chat failed")


async def get_json(s: Settings, path: str, timeout: float = 3.0) -> dict:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(s.ollama_host.rstrip("/") + path)
            r.raise_for_status()
            return r.json()
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise OllamaUnavailable(UNAVAILABLE_MSG.format(host=s.ollama_host))
    except httpx.HTTPError as e:
        raise OllamaError(str(e))
