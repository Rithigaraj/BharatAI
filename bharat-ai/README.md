# Bharat AI - Part 1 kit (Phase 0: environment + model bake-off)

Fully offline multilingual AI engine. This kit covers Phase 0 only. No later phase starts until this gate passes.

## Contents
- scripts/setup_phase0.ps1   system check, installs, folders, venv, Ollama env vars
- scripts/benchmark.py       speed, time-to-first-token, tokens/char, peak RAM per model
- scripts/prompts_starter.json  15 starter prompts (12 languages, 2 Thanglish, 1 Hinglish)
- requirements.txt, folder skeleton (backend, eval, frontend, docs)

## How to use
1. Unzip so the folder is C:\Users\<you>\bharat-ai  (the setup script uses $HOME\bharat-ai).
2. Open PowerShell in bharat-ai\scripts and run:
   powershell -ExecutionPolicy Bypass -File .\setup_phase0.ps1
   (edit $ModelsDir at the top first if models should live on another drive; ~25 GB needed)
3. Quit Ollama from the tray, open a NEW PowerShell:
   ollama --version          (Gemma 4 needs 0.22+)
   cd $HOME\bharat-ai ; .\.venv\Scripts\Activate.ps1
4. Pull candidates (~18 GB):
   ollama pull gemma4:e2b
   ollama pull qwen3.5:4b
   ollama pull gemma3:4b
   ollama pull gemma4:e4b
5. Benchmark (close browsers first):
   python scripts\benchmark.py --models gemma4:e2b qwen3.5:4b gemma3:4b --runs 3
   python scripts\benchmark.py --models gemma4:e4b --runs 1
6. Open eval\reports\bakeoff_*.csv in Excel. Fill human_fluency_1to5, correct_language_yn,
   correct_script_yn. Have native speakers confirm prompt wording and rate their language.
7. Pull-test embeddings (tags unverified; a failed pull means the tag is wrong):
   ollama pull bge-m3 ; ollama pull embeddinggemma ; ollama pull qwen3-embedding:0.6b
8. Optional: test Intel iGPU once (Ollama Vulkan is experimental; check current docs).
   Keep CPU if it does not clearly help.

## Notes
- gemma4:e4b is ~9.6 GB on Ollama (8B total params), much bigger than the plan's 3-5 GB estimate. Watch peak RAM.
- num_ctx is set to 4096 explicitly (Gemma 4 defaults to 4K in Ollama). Thinking is disabled for fair timing.
- Starter set is 15 prompts; the full 60 comes with the evaluation harness (Part 2).

## Gate for Part 1
Choose primary LLM + fallback from measured data, decide on iGPU, pick the first embedding model to test.
Send the benchmark summary and your ratings to start Part 2 (chat backend + evaluation harness).
