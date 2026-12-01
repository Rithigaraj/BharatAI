"""Shared helpers for the Tanglish fine-tune scripts (finetune/ folder of the Bharat AI kit)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # bharat-ai/
sys.path.insert(0, str(ROOT / "backend"))
from app.lang.detect import detect                   # Part 3 detector (no model file needed)  # noqa: E402
from app.lang import romanized                       # noqa: E402
from app.lang.thanglish import load_pack, build_thanglish_addendum  # noqa: E402

SETTINGS = json.loads((ROOT / "backend" / "settings.json").read_text(encoding="utf-8"))
BASE_SYSTEM = SETTINGS["system_prompt"]
PACK = load_pack()
TECH_TERMS = [t.lower() for t in PACK["tech_terms"]]

TAMIL_CHAR = re.compile(r"[\u0B80-\u0BFF]")
URL = re.compile(r"(https?://|www\.)\S+", re.I)
EMAIL = re.compile(r"\S+@\S+\.\S+")
HANDLE = re.compile(r"(?<!\w)@\w{2,}")
PHONE = re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)")
MASKED = re.compile(r"\w\*{2,}|\*{3,}")

# Safety filters. Deliberately blunt: a false positive only costs one training sentence.
TOXIC = re.compile(
    r"\b(punda\w*|pundek\w*|ootha\w*|otha|thevidiya\w*|thevdiya\w*|sunni|koothi\w*|kuthi|gotha|mayiru|myiru|"
    r"naai|naaye|tharkuri\w*|sangi|mangi|fuck\w*|bitch\w*|bastard|asshole|dick|pussy|slut|whore|nigg\w+)\b", re.I)
POLITICS = re.compile(
    r"\b(tvk|dmk|admk|aiadmk|bjp|ntk|congress|modi|stalin|annamalai|seeman|evm|election|elections|vote|votes|"
    r"voted|mla|mlas|minister|ministers|governor|assembly|cm|christian\w*|muslim\w*|hindu\w*|bangladeshi\w*|"
    r"caste|jaathi|sathi|reservation|ltte|rss|sanghi|dravidian|periyar|hindi imposition)\b", re.I)

REQUEST_HINT = re.compile(
    r"(\?|\b(enna|epdi|eppadi|yen|yaen|evlo|evalo|help|venum|vendum|sollu|solunga|sollunga|pannu|pannunga|"
    r"pannalam|pannanum|kathukanum|theriyuma|puriyala|work aagala|aagala|how|what|why|can you|please)\b)", re.I)


def norm_key(text: str) -> str:
    """Near-duplicate key: lowercase letters only, 3+ repeated chars collapsed."""
    t = re.sub(r"(.)\1{2,}", r"\1\1", text.lower())
    return re.sub(r"[^a-z]", "", t)


def tamil_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(bool(TAMIL_CHAR.match(c)) for c in letters) / max(1, len(letters))


def latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(1, len(letters))


def ta_score(text: str) -> float:
    scores, _matched, _n = romanized.score_tokens(text)
    return scores["ta"]


def is_thanglish(text: str) -> bool:
    d = detect(text)
    return d.language == "ta" and d.style == "romanized"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
