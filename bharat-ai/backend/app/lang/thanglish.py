"""Thanglish prompt pack: style rules, English tech-terms list, few-shot bank.

The bank has 30+ examples. Putting all of them in every prompt would cost ~1,500 tokens on a CPU-only laptop,
so select_examples() picks only the few that overlap with the user's message (plus always-useful 'core' ones).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

PACK_PATH = Path(__file__).resolve().parent / "data" / "thanglish_pack.json"
_TOK = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def load_pack() -> dict:
    return json.loads(PACK_PATH.read_text(encoding="utf-8"))


def _toks(s: str) -> set[str]:
    return {t for t in _TOK.findall(s.lower()) if len(t) > 2}


def select_examples(user_text: str, k: int = 6) -> list[dict]:
    pack = load_pack()
    q = _toks(user_text)
    scored = []
    for i, ex in enumerate(pack["examples"]):
        bag = _toks(ex["user"]) | {t for tag in ex["tags"] for t in _toks(tag)}
        scored.append((len(q & bag), ex["core"], -i, ex))
    scored.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    return [r[3] for r in scored[:max(0, k)]]


def build_thanglish_addendum(user_text: str, k: int = 6) -> str:
    pack = load_pack()
    rules = "\n".join(f"- {r}" for r in pack["style_rules"])
    terms = ", ".join(pack["tech_terms"])
    shots = "\n\n".join(f"User: {e['user']}\nAssistant: {e['assistant']}" for e in select_examples(user_text, k))
    return (
        "The user is writing Tamil in English letters (Thanglish). Reply in Thanglish too.\n"
        f"Rules:\n{rules}\n"
        f"Keep these words in English: {terms}.\n"
        "Style examples (copy the tone, not the content; answer the user's real question):\n\n" + shots
    )
