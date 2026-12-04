"""Bharat AI backend. Run from the backend folder:

    uvicorn app.main:app --host 127.0.0.1 --port 8000

Binds to localhost only. Nothing here calls an external service. Open http://127.0.0.1:8000/ for the web UI.
"""
import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import chat, chat_routed, conversations, detect, extras, health
from .api import rag as rag_api

app = FastAPI(title="Bharat AI", version="1.0.0")

# Allow the browser UI / Electron shell on localhost only.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(http://(127\.0\.0\.1|localhost)(:\d+)?|file://|app://.*)$",
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health.router)
app.include_router(chat.router)             # Part 2: plain /chat
app.include_router(detect.router)           # Part 3: /detect, /route
app.include_router(chat_routed.router)      # Part 3: /chat/routed
app.include_router(conversations.router)    # Part 4: history + full pipeline
app.include_router(rag_api.router)          # Part 5: knowledge base
app.include_router(extras.router)           # Part 7: optional transliteration / translation / speech


@app.on_event("startup")
def _startup() -> None:
    """Documents left 'processing' by a crash or a closed window would stay stuck forever: mark them failed."""
    import threading
    from .memory.db import get_db, tx
    con = get_db()
    with tx() as c:
        c.execute("UPDATE documents SET status='failed', error='Processing was interrupted. Delete this file and "
                  "upload it again.' WHERE status='processing'")
    # warm up the embedder / fill missing vectors in the background (never blocks the UI)
    def warm():
        try:
            from .core.settings import get_settings
            from .rag import embeddings
            embeddings.embed_missing(get_settings())
        except Exception:
            pass
    threading.Thread(target=warm, daemon=True).start()


def _frontend_dir() -> Path | None:
    env = os.environ.get("BHARAT_FRONTEND")
    cands = [Path(env)] if env else []
    if getattr(sys, "frozen", False):                      # PyInstaller bundle
        cands.append(Path(getattr(sys, "_MEIPASS", ".")) / "frontend")
    cands.append(Path(__file__).resolve().parents[2] / "frontend")
    return next((c for c in cands if (c / "index.html").exists()), None)


_FE = _frontend_dir()
if _FE is not None:                                         # Part 6A: web UI served by the backend itself
    app.mount("/ui", StaticFiles(directory=str(_FE)), name="ui")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(str(_FE / "index.html"))
