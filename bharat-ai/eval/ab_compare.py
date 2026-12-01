r"""Part 7 decision tool: does a feature beat the prompt-only baseline on the SAME frozen questions?

Compares retrieval Recall@5 / MRR for romanized (Thanglish/Hinglish) questions under three query strategies:
  baseline   the question as typed
  rewrite    the model rewrites it (JSON: native script + English + keywords)       <- Part 5C default for romanized
  translit   transliterate Roman letters to native script, search with both         <- Part 7 candidate

    python eval\ab_compare.py --gold eval\datasets\gold_roman.tsv --language ta
Use a gold file whose questions are written in ROMAN letters (Thanglish/Hinglish) about native-script documents.
A feature that does not beat the baseline by a clear margin (rule of thumb: +5 points Recall@5) is dropped.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

from app.core.settings import get_settings  # noqa: E402
from app.rag import answer, retrieval  # noqa: E402
from app.services import extras  # noqa: E402
import rag_eval  # noqa: E402


def strategy_queries(name: str, s, q: str, lang: str) -> list[str]:
    if name == "baseline":
        return [q]
    if name == "rewrite":
        return answer.search_queries(q, answer.rewrite_query(s, q, []))
    if name == "translit":
        try:
            return [q, extras.transliterate(s, q, lang)]
        except Exception as e:  # keep going, count as baseline
            print("translit failed:", e)
            return [q]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--language", default="ta")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    s = get_settings()
    gold = [g for g in rag_eval.load_gold(a.gold) if g["answerable"] and g["pages"]]
    names = rag_eval.doc_ids_by_name()
    print(f"{len(gold)} questions\n\n| strategy | Recall@{a.k} | MRR |\n|---|---|---|")
    for strat in ("baseline", "rewrite", "translit"):
        hits, rr = 0, 0.0
        for g in gold:
            ids = [names[g["doc"]]] if g["doc"] in names else None
            ret = retrieval.search(s, strategy_queries(strat, s, g["question"], a.language), top_k=a.k, doc_ids=ids)
            rank = next((i for i, h in enumerate(ret.hits, 1) if rag_eval.hit_pages(h) & g["pages"]), None)
            if rank:
                hits += 1
                rr += 1 / rank
        print(f"| {strat} | {hits / len(gold):.3f} | {rr / len(gold):.3f} |")


if __name__ == "__main__":
    main()
