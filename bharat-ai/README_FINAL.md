# Bharat AI - complete build (Parts 1 to 7)

Offline multilingual assistant for Windows. Chat in Tamil, Hindi, Thanglish, Hinglish and English, ask questions
about your own PDFs with page citations, all on your laptop through Ollama. Default model: **qwen2.5:3b**.

## IMPORTANT: what is and is not verified
- Written and tested **in a sandbox without Ollama, Windows, Tamil/Hindi fonts or the real FastAPI package**.
  What ran here: 52 unit tests (conversation memory, trimming, response checker with retry, ingestion of digital /
  scanned / old-font style PDFs with real OCR, chunking, hybrid search, citation validator, grounded-answer flow with a
  fake model, evaluation scripts, model staging). What did **not** run: the HTTP routes under real FastAPI, the web
  UI in a browser, anything talking to the real Ollama, PowerShell scripts, PyInstaller, Electron, the installer.
  Expect to fix small things on first run; send me the error text.
- **No language is Verified yet.** That needs your native raters and your measured numbers (see GATES.md). qwen2.5:3b
  is a 3B model: expect good English, usable Hindi, weaker Tamil, and unreliable Thanglish. The checker retries a
  wrong-language reply once, but it cannot make a small model fluent.
- Tamil/Hindi PDFs, legacy-font detection on real Bamini/Kruti files, and OCR accuracy on Indic scans are
  untested here (I could only generate English PDFs). Send 10 to 15 real PDFs through the gate.
- The "not found" wording in 14 languages was drafted by me and needs native review before you rely on it.

## Quick start
```
powershell -ExecutionPolicy Bypass -File scripts\setup_all.ps1      # packages + checks + self-test
ollama pull bge-m3                                                   # optional, better document search
powershell -ExecutionPolicy Bypass -File scripts\start_app.ps1       # opens the app window
```
Use these Ollama settings so the chat model and the embedding model can both stay loaded:
`setx OLLAMA_MAX_LOADED_MODELS 2` then restart Ollama. Without bge-m3 the app falls back to a built-in
character-matching embedder (no download), which is weaker but works offline from minute one.

OCR for scanned / old-font PDFs: install Tesseract (UB-Mannheim build) and tick Tamil + Hindi language data.

## What each part gave you
| Part | Where |
|---|---|
| 4 memory + checker | `backend/app/memory/`, `app/lang/checker.py`, `app/services/chat_service.py`, `POST /conversations/{id}/chat` |
| 5A ingestion | `backend/app/rag/{pdf_parse,legacy,cleaner,chunker,ingest}.py` |
| 5B retrieval | `app/rag/{embeddings,retrieval}.py`, `POST /rag/search`, `eval/rag_eval.py` |
| 5C grounded answers | `app/rag/answer.py` (rewrite, citations, not-found, validator) |
| 6A web UI | `frontend/` (served at `/`), tabs: Chat, Knowledge base, Settings |
| 6B packaging | `backend/bharat.spec`, `electron/`, `scripts/build_*.ps1`, `scripts/verify_offline.ps1` |
| 7 extras | `app/services/extras.py`, `docs/PART7_DECISIONS.md` |

## Integrating it into your own app
Everything is a local HTTP API on `http://127.0.0.1:8000` (docs at `/docs`):
- `POST /conversations` -> `{id}`; `POST /conversations/{id}/chat` `{message, use_kb, response_language, script_preference}` returns Server-Sent Events:
  `start, route, sources, token*, [retry, reset], warning, citations, done, error`.
- `POST /rag/documents?filename=x.pdf` (raw file bytes as body), `GET /rag/documents`, `POST /rag/search`.
- `GET/PUT /settings`, `GET /health`, `GET /rag/status`.
Python code can import `app.services.chat_service.run_chat` directly.

## Files that hold your data
Dev: `backend\data\bharat.db`, `backend\data\uploads\`. Installed app: `%LOCALAPPDATA%\BharatAI\`.
