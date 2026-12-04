r"""Writes a gold-question template from the passages already in your knowledge base, so you only have to WRITE
THE QUESTIONS. Each row shows a passage and its page number; write one question that only that passage answers.

    python scripts\make_gold_template.py --n 160 --out eval\datasets\gold_template.tsv
Fill the 'question' column, delete rows you do not want, save as gold.tsv. Add ~20 rows with answerable=0 (questions
the documents do NOT answer, pages blank) to test the 'not found' rule.  --draft asks the local model to propose
questions (they need YOUR review: a 3B model writes weak questions, especially in Indian languages).
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.core.ollama_client import OllamaError, build_payload, chat_sync  # noqa: E402
from app.core.settings import get_settings  # noqa: E402
from app.memory.db import get_db  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=160)
ap.add_argument("--out", default=str(ROOT / "eval" / "datasets" / "gold_template.tsv"))
ap.add_argument("--draft", action="store_true", help="let the local model propose a question for each passage")
a = ap.parse_args()
rows = get_db().execute("SELECT c.id, c.page_start, c.page_end, c.text, d.name FROM chunks c JOIN documents d "
                        "ON d.id=c.document_id WHERE c.kind='text' AND c.tokens>=120").fetchall()
if not rows:
    sys.exit("No passages found. Add documents in the Knowledge base tab first.")
random.Random(1).shuffle(rows)
rows = rows[:a.n]
s = get_settings()
with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["question", "doc", "pages", "answerable", "keywords", "passage_preview"])
    for i, r in enumerate(rows, 1):
        q = ""
        if a.draft:
            body = build_payload(s, [{"role": "user", "content": "Write ONE short question, in the same language as this "
                                      "passage, that can be answered only from the passage. Output only the question.\n\n"
                                      + r["text"][:1200]}], stream=True, num_predict=60, temperature=0.2, use_system_prompt=False)
            try:
                q = chat_sync(s, body)[0].strip().split("\n")[0]
            except OllamaError as e:
                sys.exit(str(e))
            print(f"{i}/{len(rows)}", q[:70])
        pages = str(r["page_start"]) if r["page_start"] == r["page_end"] else f"{r['page_start']},{r['page_end']}"
        w.writerow([q, r["name"], pages, 1, "", r["text"][:160].replace("\n", " ").replace("\t", " ")])
print("written:", a.out, "- fill/check the question column, then save as eval\\datasets\\gold.tsv")
