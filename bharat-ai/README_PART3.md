# Bharat AI - Part 3 kit (Phases 3-4: language detection + Thanglish)

Adds new files only. Parts 1-2 files are untouched except: `backend/app/main.py` (2 lines: registers the new routes)
and `requirements.txt` (appends `fasttext-wheel`). `/chat` still works exactly as before.

## What is new
- backend/app/lang/: normalizer.py, scripts.py (Unicode ranges), shared_script.py (Hindi/Marathi, Bengali/Assamese),
  romanized.py (Thanglish/Hinglish/Telugu/Kannada/Malayalam/English), detect.py (the cascade), router.py,
  thanglish.py + data/thanglish_pack.json (30 examples, 60+ English tech terms, style rules)
- API: POST /detect, POST /route (debug, no model call), POST /chat/routed (like /chat, plus detection + routing;
  streams an extra `route` event; accepts response_language, script_preference, fewshot_k)
- scripts/lid_eval.py, thanglish_gate.py, download_fasttext_model.py
- eval/datasets/lid_seed.tsv (about 80 sentences, MY wording), backend/tests/test_lang.py, test_lang_api.py

## Setup (PowerShell, project root)
1. Unzip over your bharat-ai folder.
2. `.venv\Scripts\python.exe -m pip install -r requirements.txt`
   If `fasttext-wheel` fails to install, remove that line: everything still works without it (marker rules only).
3. Optional, needs internet ONCE: `python scripts\download_fasttext_model.py` (1 MB file into backend\models).
4. Tests: `cd backend ; ..\.venv\Scripts\python.exe -m pytest -q`

## Gate 1 - language ID thresholds
`python scripts\lid_eval.py`  -> eval\reports\lid_<date>.md. Plan thresholds: native-script 98%, shared-script 95%.
Add native-speaker files: `python scripts\lid_eval.py --tsv data\lid\mr.tsv ...` (one line per sentence: `Marathi<TAB>text`;
labels: Tamil Hindi Marathi Telugu Kannada Malayalam Bengali Assamese Gujarati Punjabi Odia English Thanglish Hinglish
Telugu-roman Kannada-roman Malayalam-roman).

## Gate 2 - both Thanglish samples behave
Terminal A: `scripts\start_backend.ps1`. Terminal B: `python scripts\thanglish_gate.py`
(add your own Thanglish questions as extra arguments). Then read the replies yourself.

## Known limits (be aware)
- Untested on your machine; I cannot run Ollama. Detection logic and tests ran on my side (13 tests pass); the FastAPI
  routes could not be run here (packages unavailable), so send me any error text.
- **The seed set is small and I tuned the word lists while looking at it, so its 100% is optimistic.** Real numbers come
  from your native-speaker sentences. Only then can a language move towards Verified.
- Thanglish pack = my draft. A Tamil speaker must review all 30 examples. Romanized classifier is a word-list baseline;
  Telugu/Kannada/Malayalam romanized are weakest (small lists, no data).
- fastText lid.176 is optional and unmeasured on your machine. It is only used to compare the two candidate languages.
- 6 few-shot examples add roughly 900 tokens to each Thanglish prompt: slower first token on CPU. Lower with `fewshot_k`.
- `report.py` (Part 2) does not read `lid_latest.json` yet, so statuses stay unchanged until you decide to hook them up.

## Send me for Part 4
lid report (or errors), thanglish_gate output, and any Thanglish replies that sounded wrong.
