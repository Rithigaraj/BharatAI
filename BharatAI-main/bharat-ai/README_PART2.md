# Bharat AI - Part 2 kit (Phases 1-2: chat backend + evaluation harness)

Adds to the Part 1 project. Part 1 files are untouched except `requirements.txt` (new packages appended).

## What is new
- backend/app/main.py, api/chat.py, api/health.py   FastAPI service: POST /chat (streaming), GET /health, GET/PUT /settings
- backend/app/core/settings.py, ollama_client.py    single settings file, Ollama client
- backend/app/core/script_check.py                  script + response-language checks (Part 3 will upgrade with fastText)
- backend/settings.json                             THE settings file (edit `model` here)
- scripts/chat_cli.py, offline_gate.py, start_backend.ps1, setup_part2.ps1
- eval/datasets/prompts_60.json                     60 prompts: 11 Indian languages x4, English 6, Thanglish 6, Hinglish 4
- eval/run_eval.py                                  ONE command: runs the set, scores it, writes the report
- eval/report.py                                    report generator (language status table + rating merge)
- backend/tests/                                    unit tests

## Setup (PowerShell, project root = C:\Users\<you>\bharat-ai)
1. Unzip over your existing bharat-ai folder (Part 1 files stay).
2. `powershell -ExecutionPolicy Bypass -File scripts\setup_part2.ps1`
3. Edit `backend\settings.json` -> `"model"` = your Part 1 choice. It defaults to `gemma4:e2b`
   (safest for 16 GB). Make sure that model is pulled: `ollama pull <model>`.
4. Run the tests: `cd backend ; ..\.venv\Scripts\python.exe -m pytest -q`

## Gate check 1 - reply streams with Wi-Fi off
1. Terminal A: `powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1`
2. Turn Wi-Fi off (unplug Ethernet too).
3. Terminal B: `python scripts\offline_gate.py`  -> must print `GATE 1: PASS`
4. Try the chat: `python scripts\chat_cli.py` (Windows Terminal shows Indian scripts correctly).
   Also open http://127.0.0.1:8000/docs for the API page.

## Gate check 2 - one command produces a report
Quick test first (about 14 prompts):   `python eval\run_eval.py --quick`
Full set:                              `python eval\run_eval.py`
Better numbers (3 replies each):       `python eval\run_eval.py --runs 3`
Time: CPU speed matters. At ~6 tok/s and 300 tokens a reply, 60 prompts take roughly 45-60 minutes
per pass. Ctrl+C is safe (results are saved per reply). Continue with `--resume eval\reports\<folder>`.
Output folder `eval\reports\run_<date>_<model>\`: report.md, summary.csv, results.csv, ratings_template.csv.

Compare models: run once per model (`--model qwen3.5:4b`), reports stay in separate folders.
Test the bare model without the system prompt: `--no-system`.

## Human ratings (needed for any status above Experimental/Beta)
Give `ratings_template.csv` to at least 2 native raters per language. Each fills `rater` (their name),
`fluency_1to5`, `correct_language_yn` (y/n). Save one file per rater, then:
`python eval\report.py eval\reports\<folder> --ratings rater_ta1.csv rater_ta2.csv`

## How status works (from the plan)
Verified = all applicable requirements met; Beta = about half or more; Experimental = below.
Unmeasured requirements count as NOT met. Native-script LID is measured in Part 3, so **nothing can be
Verified yet**. That is deliberate. English is shown as "Baseline".

## Known limits (be aware)
- Untested on a real machine: I cannot run Ollama. The eval and report were tested against a fake Ollama
  server; the FastAPI service and its tests could not be run in my environment (packages unavailable),
  so expect possible small fixes. Send me any error text.
- Hindi/Marathi and Bengali/Assamese separation uses marker words: weak on very short replies. Part 3 fixes this.
- Thanglish/Hinglish: only "is it in Roman letters" is checked. Judge style by hand until Part 3.
- The 48 native-language prompts are my own wording. Have native speakers confirm them (as in Part 1).
- Conversation history is client-side only in the CLI. SQLite memory is Part 4.

## Gate for Part 2
1. `offline_gate.py` prints GATE 1: PASS with Wi-Fi off.   2. `run_eval.py` produces report.md.
Send me: your Part 1 model decision, the report.md (or summary.csv), and any errors, to start Part 3.
