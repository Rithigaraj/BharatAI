# Part 7 - what was built, what was not, and why

The plan says Part 7 is built only if tests show a gap that prompting cannot close. You asked for every part, so
the cheap, safe pieces are built and **switched off the main path**. The expensive ones are not faked.

| Item | Status | How to decide |
|---|---|---|
| Transliteration (Roman -> native script) | Built: `POST /extras/transliterate` (prompts the local model) | Run `python eval\ab_compare.py --gold <roman-questions.tsv>`. Keep it only if `translit` beats `baseline` by about 5 points of Recall@5. |
| Translation fallback | Built: `POST /extras/translate` | Not used by the chat pipeline. Wire it in only if human raters find direct answers in a language worse than "answer in English, then translate". |
| Text to speech | Built: `POST /extras/speak`, "Listen" button. Uses Windows built-in voices, offline | Works only for languages whose Windows speech pack is installed (Settings > Time & language > Speech). Check `GET /extras/voices`. |
| Voice input (speech to text) | **Not built** | Needs a separate speech model (for example Whisper) and a microphone pipeline. Add only if users ask for it. |
| QLoRA fine-tuning + GGUF export | **Not built, not recommended on this machine** | Training needs a GPU (or days on CPU) and a few thousand clean examples per language. Your 16 GB CPU-only laptop cannot do it sensibly. First get the prompt-only baseline numbers from `run_eval.py` and `rag_eval.py`; if a language is still below the Beta threshold, rent a GPU for a day, or switch to a larger/better multilingual base model instead (that is usually the better fix). |

Rule from the plan: each extra must beat the prompt-only baseline on the frozen test set, or it is dropped.
To drop one, delete its router line in `backend/app/main.py`; nothing else depends on it.
