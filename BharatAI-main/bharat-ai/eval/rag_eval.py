r"""RAG evaluation: Part 5B gate (retrieval) and Part 5C gate (answers). Run from the project root, venv active.

Gold file: TSV with a header row. Columns:
    question <TAB> doc <TAB> pages <TAB> answerable <TAB> keywords
  doc        file name as shown in the knowledge base (blank = any document)
  pages      correct page number(s), comma separated, e.g. 3 or 3,4   (blank for unanswerable questions)
  answerable 1 if the documents contain the answer, 0 if not (these test the 'not found' rule)
  keywords   optional, words that a correct answer must contain, separated by |

    python eval\rag_eval.py --gold eval\datasets\gold.tsv                    # retrieval: Recall@5, MRR for each mode
    python eval\rag_eval.py --gold ... --embed-models hash-ngram,bge-m3      # compare embedding models
    python eval\rag_eval.py --gold ... --calibrate                           # suggest the 'not found' cosine threshold
    python eval\rag_eval.py --gold ... --answers --sample 50                 # run the model; faithfulness + citations
Writes eval\reports\rag_<date>.md (+ answers_<date>.csv with ~50 rows for you to rate by hand).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.settings import get_settings  # noqa: E402
from app.memory import conversations as conv  # noqa: E402
from app.memory.db import get_db  # noqa: E402
from app.rag import answer, embeddings, retrieval  # noqa: E402
from app.services.chat_service import ChatOptions, run_chat  # noqa: E402


def load_gold(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            q = (r.get("question") or "").strip()
            if not q:
                continue
            pages = {int(p) for p in re.split(r"[,; ]+", (r.get("pages") or "").strip()) if p.isdigit()}
            ans = (r.get("answerable") or "1").strip() not in ("0", "no", "false", "n")
            rows.append({"question": q, "doc": (r.get("doc") or "").strip(), "pages": pages, "answerable": ans,
                         "keywords": [k for k in (r.get("keywords") or "").split("|") if k.strip()]})
    return rows


import re  # noqa: E402  (used by load_gold)


def doc_ids_by_name() -> dict[str, int]:
    return {r["name"]: r["id"] for r in get_db().execute("SELECT id, name FROM documents WHERE status='ready'")}


def hit_pages(h) -> set[int]:
    return set(range(h.page_start, h.page_end + 1))


def retrieval_eval(s, gold, mode: str, k: int = 5) -> dict:
    names = doc_ids_by_name()
    n = hits = 0
    rr_sum = 0.0
    failures = []
    for g in gold:
        if not g["answerable"] or not g["pages"]:
            continue
        ids = [names[g["doc"]]] if g["doc"] in names else None
        ret = retrieval.search(s, g["question"], top_k=k, doc_ids=ids, mode=mode)
        n += 1
        rank = next((i for i, h in enumerate(ret.hits, 1) if hit_pages(h) & g["pages"]
                     and (not g["doc"] or h.doc_name == g["doc"])), None)
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
        else:
            failures.append((g["question"], sorted(g["pages"]), [(h.doc_name, h.page_start) for h in ret.hits[:3]]))
    return {"n": n, f"recall@{k}": round(hits / n, 3) if n else None, "mrr": round(rr_sum / n, 3) if n else None,
            "failures": failures}


def calibrate(s, gold) -> dict:
    """Best cosine for answerable vs unanswerable questions -> a threshold between the two groups."""
    names = doc_ids_by_name()
    ans, non = [], []
    for g in gold:
        ids = [names[g["doc"]]] if g["doc"] in names else None
        ret = retrieval.search(s, g["question"], top_k=3, doc_ids=ids, mode="dense")
        if ret.best_cosine is None:
            continue
        (ans if g["answerable"] else non).append(ret.best_cosine)
    if not ans or not non:
        return {"note": "need both answerable and unanswerable questions in the gold file", "answerable": len(ans),
                "unanswerable": len(non)}
    ans.sort(); non.sort()
    lo = ans[int(0.10 * (len(ans) - 1))]          # 10th percentile of answerable
    hi = non[int(0.90 * (len(non) - 1))]          # 90th percentile of unanswerable
    thr = round((lo + hi) / 2, 3) if lo > hi else round(hi + 0.01, 3)
    return {"answerable_p10": round(lo, 3), "unanswerable_p90": round(hi, 3), "suggested_rag_min_dense": thr,
            "separable": lo > hi, "answerable": len(ans), "unanswerable": len(non)}


def answers_eval(s, gold, sample: int, out_csv: Path, stream_fn=None) -> dict:
    names = doc_ids_by_name()
    rows = random.Random(7).sample(gold, min(sample, len(gold))) if sample else gold
    res = {"n": len(rows), "answerable": 0, "refused_ok": 0, "unanswerable": 0, "false_refusal": 0, "with_citation": 0,
           "citation_page_ok": 0, "cited_checked": 0, "support_checked": 0, "supported": 0, "number_mismatch": 0,
           "kw_checked": 0, "kw_ok": 0}
    s2 = replace(s, rag_rewrite=s.rag_rewrite)
    out = []
    for g in rows:
        c = conv.create_conversation(kb_enabled=True)
        ids = [names[g["doc"]]] if g["doc"] in names else None

        async def go():
            ev = []
            async for e in run_chat(s2, c["id"], g["question"], ChatOptions(use_kb=True, doc_ids=ids),
                                    retriever=answer.make_retriever(s2), **({"stream_fn": stream_fn} if stream_fn else {})):
                ev.append(e)
            return ev
        events = asyncio.run(go())
        done = next((e for e in reversed(events) if e["type"] == "done"), {})
        text = done.get("final_text") or "".join(e["text"] for e in events if e["type"] == "token")
        refused = bool(done.get("not_found")) or text in answer.NOT_FOUND_MSG.values()
        src = next((e["sources"] for e in events if e["type"] == "sources"), [])
        cit = next((e for e in events if e["type"] == "citations"), {})
        if g["answerable"]:
            res["answerable"] += 1
            res["false_refusal"] += refused
        else:
            res["unanswerable"] += 1
            res["refused_ok"] += refused
        if not refused:
            if cit.get("cited_sources"):
                res["with_citation"] += 1
                if g["pages"]:
                    res["cited_checked"] += 1
                    cited_pages = set()
                    for n in cit["cited_sources"]:
                        if 1 <= n <= len(src):
                            cited_pages |= set(range(src[n - 1]["page_start"], src[n - 1]["page_end"] + 1))
                    res["citation_page_ok"] += bool(cited_pages & g["pages"])
            if cit.get("support_rate") is not None:
                res["support_checked"] += 1
                res["supported"] += cit["support_rate"] >= 0.8
            res["number_mismatch"] += bool(cit.get("number_mismatches"))
            if g["keywords"] and g["answerable"]:
                res["kw_checked"] += 1
                res["kw_ok"] += all(k.lower() in text.lower() for k in g["keywords"])
        out.append({"question": g["question"], "expected_pages": ",".join(map(str, sorted(g["pages"]))),
                    "answerable": int(g["answerable"]), "refused": int(refused), "answer": text,
                    "cited": ",".join(map(str, cit.get("cited_sources", []))),
                    "source_pages": "; ".join(f"[{x['n']}] {x['doc']} p{x['page_start']}" for x in src),
                    "auto_support_rate": cit.get("support_rate"), "RATE_faithful_1_0": "", "RATE_citation_ok_1_0": "",
                    "notes": ""})
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    pct = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {**res, "not_found_correct_rate": pct(res["refused_ok"], res["unanswerable"]),
            "false_refusal_rate": pct(res["false_refusal"], res["answerable"]),
            "answers_with_citation_rate": pct(res["with_citation"], res["answerable"] - res["false_refusal"] + (res["unanswerable"] - res["refused_ok"])),
            "citation_accuracy": pct(res["citation_page_ok"], res["cited_checked"]),
            "auto_support_rate": pct(res["supported"], res["support_checked"]),
            "keyword_hit_rate": pct(res["kw_ok"], res["kw_checked"]), "csv": str(out_csv)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--embed-models", default="", help="comma list, e.g. hash-ngram,bge-m3 (default: current setting)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--answers", action="store_true", help="run the chat model (slow on CPU)")
    ap.add_argument("--sample", type=int, default=50)
    a = ap.parse_args()
    s = get_settings()
    gold = load_gold(a.gold)
    if not gold:
        sys.exit("The gold file has no questions.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    rep_dir = ROOT / "eval" / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# RAG evaluation {stamp}", "", f"Gold questions: {len(gold)} ({sum(g['answerable'] for g in gold)} answerable)", ""]
    models = [m.strip() for m in a.embed_models.split(",") if m.strip()] or [s.embed_model]
    lines += ["## Retrieval (Part 5B gate: Recall@5 >= 80%)", "", f"| embedding model | mode | n | Recall@{a.k} | MRR |", "|---|---|---|---|---|"]
    all_fail = {}
    for m in models:
        sm = replace(s, embed_model=m)
        try:
            real = embeddings.resolve_model(sm)
            if real:
                embeddings.embed_missing(sm, real)          # makes sure every chunk has vectors for this model
        except embeddings.EmbeddingError as e:
            lines.append(f"| {m} | - | - | skipped: {e} | |")
            continue
        for mode in ("keyword", "dense", "hybrid"):
            if mode != "keyword" and not embeddings.resolve_model(sm):
                continue
            r = retrieval_eval(sm, gold, mode, a.k)
            lines.append(f"| {embeddings.resolve_model(sm) or 'none'} | {mode} | {r['n']} | {r[f'recall@{a.k}']} | {r['mrr']} |")
            all_fail[(m, mode)] = r["failures"]
            print(m, mode, r["n"], r[f"recall@{a.k}"], r["mrr"])
    if a.calibrate:
        lines += ["", "## 'Not found' threshold calibration", "", "```", json.dumps(calibrate(s, gold), indent=2), "```"]
    if a.answers:
        out_csv = rep_dir / f"answers_{stamp}.csv"
        r = answers_eval(s, gold, a.sample, out_csv)
        lines += ["", "## Answers (Part 5C gate: measured on the live model)", "", "```", json.dumps(r, indent=2), "```",
                  "", f"Open `{out_csv.name}`, fill the RATE columns by hand for each row, and send it back. "
                  "Automatic numbers support but never replace your rating."]
    lines += ["", "## Questions retrieval missed (first 15 for the last mode run)", ""]
    last = list(all_fail.values())[-1] if all_fail else []
    for q, want, got in last[:15]:
        lines.append(f"- {q}  (wanted page {want}; got {got})")
    p = rep_dir / f"rag_{stamp}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print("report:", p)


if __name__ == "__main__":
    main()
