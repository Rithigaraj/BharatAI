"""Single settings file for Bharat AI (backend/settings.json).

Rules:
- One file, plain JSON, human-editable.
- Unknown keys are ignored, missing keys fall back to defaults.
- The Ollama host must be loopback (127.0.0.1 / localhost / ::1). This keeps the
  product offline: the backend refuses to talk to a remote model server.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from urllib.parse import urlparse

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PATH = BACKEND_DIR / "settings.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are Bharat AI, a helpful offline AI assistant for people in India. "
    "You can chat normally and help with general questions. "
    "When document sources are provided, answer from those sources and cite them. "
    "Always reply in the same language and script that the user wrote in. "
    "If the user writes an Indian language in English letters (for example Thanglish or Hinglish), "
    "reply in the same style. Keep answers clear, friendly, and concise. "
    "Keep technical terms in English when that is natural."
)

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


@dataclass
class Settings:
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"  # the model you have installed; change here or via PUT /settings
    num_ctx: int = 4096
    num_predict: int = 512
    temperature: float = 0.3
    think: bool = False
    keep_alive: str = "10m"
    request_timeout_s: int = 600
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # ---- Part 4: language modes, history, checker ----
    response_language: str = "auto"          # "auto" mirrors the user, or a code such as ta, hi, en
    script_preference: str = "auto"          # auto | native | roman
    fewshot_k: int = 4                       # Thanglish examples per prompt (each costs prompt tokens on CPU)
    history_max_messages: int = 24
    check_response: bool = True              # wrong-language detection + one retry
    # ---- Document mode ----
    # strict: answer only from uploaded documents; refuse when not found.
    # hybrid: use documents when relevant; fall back to general multilingual chat when not found/no docs.
    # off: general chat only (do not force document grounding).
    strict_documents: str | bool = "strict"
    rag_temperature: float = 0.1             # low = sticks to the sources (used for document answers)
    # ---- Part 5: RAG ----
    embed_model: str = "auto"                # auto | none | an Ollama embedding model (bge-m3, nomic-embed-text ...)
    rag_top_k: int = 4                       # chunks sent to the model
    rag_candidates: int = 20                 # candidates taken from each retriever before fusion
    rag_min_dense: float = 0.0               # 0 = automatic per embedding model; else: below this cosine AND weak keyword match => "not found"
    rag_rewrite: str = "auto"                # auto | always | never
    rag_context_tokens: int = 1400           # token budget for source text in the prompt
    tesseract_cmd: str = ""                  # full path to tesseract.exe if it is not on PATH
    ocr_langs: str = "tam+hin+eng"           # Tesseract language codes; missing ones are dropped automatically


# Keys that PUT /settings may change at runtime.
EDITABLE = {"strict_documents", "rag_temperature", "model", "num_ctx", "num_predict", "temperature", "think", "keep_alive", "system_prompt",
            "response_language", "script_preference", "fewshot_k", "history_max_messages", "check_response",
            "embed_model", "rag_top_k", "rag_candidates", "rag_min_dense", "rag_rewrite", "rag_context_tokens",
            "tesseract_cmd", "ocr_langs"}


def settings_path() -> Path:
    return Path(os.environ.get("BHARAT_SETTINGS", DEFAULT_PATH))


def _validate(s: Settings) -> Settings:
    host = urlparse(s.ollama_host).hostname
    if host not in LOOPBACK:
        raise ValueError(f"ollama_host must be loopback (127.0.0.1/localhost), got '{s.ollama_host}'")
    if not isinstance(s.model, str) or not s.model.strip():
        raise ValueError("model must be a non-empty string")
    if not (512 <= int(s.num_ctx) <= 32768):
        raise ValueError("num_ctx must be between 512 and 32768")
    if not (1 <= int(s.num_predict) <= 4096):
        raise ValueError("num_predict must be between 1 and 4096")
    if not (0 <= float(s.temperature) <= 2):
        raise ValueError("temperature must be between 0 and 2")
    if s.script_preference not in ("auto", "native", "roman"):
        raise ValueError("script_preference must be auto, native or roman")
    if s.rag_rewrite not in ("auto", "always", "never"):
        raise ValueError("rag_rewrite must be auto, always or never")
    if not (1 <= int(s.rag_top_k) <= 10):
        raise ValueError("rag_top_k must be between 1 and 10")
    if not (0 <= int(s.fewshot_k) <= 12):
        raise ValueError("fewshot_k must be between 0 and 12")
    if not (0.0 <= float(s.rag_min_dense) <= 1.0):
        raise ValueError("rag_min_dense must be between 0 and 1")
    if not (0 <= float(s.rag_temperature) <= 2):
        raise ValueError("rag_temperature must be between 0 and 2")
    sd = s.strict_documents
    if sd is True:
        sd = "strict"
    elif sd is False:
        sd = "off"
    sd = str(sd).strip().lower()
    if sd == "both":
        sd = "hybrid"
    if sd not in ("strict", "hybrid", "off"):
        raise ValueError("strict_documents must be strict, hybrid, off, true, or false")
    s.strict_documents = sd
    s.rag_temperature = float(s.rag_temperature)
    s.num_ctx, s.num_predict = int(s.num_ctx), int(s.num_predict)
    s.fewshot_k, s.rag_top_k = int(s.fewshot_k), int(s.rag_top_k)
    s.history_max_messages = max(2, int(s.history_max_messages))
    s.rag_candidates = max(5, int(s.rag_candidates))
    s.rag_context_tokens = max(200, int(s.rag_context_tokens))
    s.rag_min_dense = float(s.rag_min_dense)
    s.check_response = bool(s.check_response)
    s.temperature, s.think = float(s.temperature), bool(s.think)
    return s


def _from_dict(d: dict) -> Settings:
    known = {f.name for f in fields(Settings)}
    return _validate(Settings(**{k: v for k, v in d.items() if k in known}))


_cache: dict = {"path": None, "mtime": None, "value": None}


def get_settings() -> Settings:
    """Loads settings.json (re-read only when the file changes). Creates it if missing."""
    p = settings_path()
    if not p.exists():
        save_settings(Settings(), p)
    mtime = p.stat().st_mtime_ns
    if _cache["path"] == str(p) and _cache["mtime"] == mtime:
        return _cache["value"]
    value = _from_dict(json.loads(p.read_text(encoding="utf-8")))
    _cache.update(path=str(p), mtime=mtime, value=value)
    return value


def save_settings(s: Settings, path: Path | None = None) -> None:
    p = Path(path or settings_path())
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(asdict(s), ensure_ascii=False, indent=2)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(data)
    os.replace(tmp, p)  # atomic: a crash never leaves half a file
    _cache["path"] = None


def update_settings(patch: dict) -> Settings:
    bad = set(patch) - EDITABLE
    if bad:
        raise ValueError(f"not editable at runtime: {sorted(bad)}")
    merged = {**asdict(get_settings()), **patch}
    new = _from_dict(merged)
    save_settings(new)
    return new
