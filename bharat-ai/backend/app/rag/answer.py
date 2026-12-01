"""Grounded answers (Phase 9): query rewrite, context builder, citations, honest 'not found', citation validator.

Flow (called from services/chat_service.py through make_retriever()):
  question (+ history) -> optional rewrite (JSON from the model) -> hybrid search with every phrasing -> RagContext
  RagContext decides `found` (no model call when nothing relevant), builds the sources block, and after generation
  validates the citations in the answer.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field

from ..core.ollama_client import OllamaError, build_payload, chat_sync
from ..core.settings import Settings
from ..core.tokens import estimate_tokens, trim_to_tokens
from ..lang.detect import detect
from ..lang.router import RoutePlan
from . import embeddings, retrieval
from .textproc import normalize_token_text, split_sentences, terms

NOT_FOUND_TOKEN = "NOT_FOUND"

# Wording drafted by the assistant; a native speaker must review every line before you call a language Verified.
NOT_FOUND_MSG = {
    "en": "I could not find this in your documents.",
    "ta": "இதற்கான பதிலை உங்கள் ஆவணங்களில் என்னால் கண்டுபிடிக்க முடியவில்லை.",
    "ta-roman": "Idhukku answer ungal documents-la enakku kedaikkala.",
    "hi": "मुझे आपके दस्तावेज़ों में इसका जवाब नहीं मिला।",
    "hi-roman": "Mujhe aapke documents mein iska jawab nahi mila.",
    "te": "మీ పత్రాలలో దీనికి సమాధానం నాకు దొరకలేదు.",
    "kn": "ನಿಮ್ಮ ದಾಖಲೆಗಳಲ್ಲಿ ಇದಕ್ಕೆ ಉತ್ತರ ನನಗೆ ಸಿಗಲಿಲ್ಲ.",
    "ml": "നിങ്ങളുടെ രേഖകളിൽ ഇതിനുള്ള ഉത്തരം എനിക്ക് കണ്ടെത്താനായില്ല.",
    "bn": "আপনার নথিতে এর উত্তর আমি খুঁজে পাইনি।",
    "mr": "तुमच्या कागदपत्रांमध्ये मला याचे उत्तर सापडले नाही.",
    "gu": "તમારા દસ્તાવેજોમાં મને આનો જવાબ મળ્યો નથી.",
    "pa": "ਤੁਹਾਡੇ ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚ ਮੈਨੂੰ ਇਸਦਾ ਜਵਾਬ ਨਹੀਂ ਮਿਲਿਆ।",
    "or": "ଆପଣଙ୍କ ଦଲିଲଗୁଡ଼ିକରେ ମୁଁ ଏହାର ଉତ୍ତର ପାଇଲି ନାହିଁ।",
    "as": "আপোনাৰ নথিপত্ৰত ইয়াৰ উত্তৰ মই বিচাৰি নাপালোঁ।",
}

# cosine thresholds depend on the embedding model: unrelated texts score ~0.4 with bge-m3 but ~0.05 with hash-ngram.
# Starting points only. Run `python eval\rag_eval.py --calibrate` to get a value for YOUR documents.
DEFAULT_MIN_COS = {"hash-ngram": 0.16, "bge-m3": 0.50, "embeddinggemma": 0.50, "qwen3-embedding:0.6b": 0.45,
                   "nomic-embed-text": 0.50}
FALLBACK_MIN_COS = 0.45

REWRITE_SYSTEM = (
    "You turn a user's question into search queries for a document search engine. Reply with JSON only, no other "
    'text: {"standalone": "...", "native": "...", "english": "...", "keywords": ["..."]}. '
    "standalone = the question rewritten so it makes sense without the chat history (resolve words like it/that/this). "
    "native = the question written in the NATIVE SCRIPT of the language (for example Tamil script if the user wrote "
    "Tamil in English letters). english = the question in English. keywords = 3 to 8 important search words, in "
    "the native script when the language is Indian, plus English if useful."
)

_PRONOUN_HINT = re.compile(r"\b(it|its|that|this|those|these|they|them|he|she|his|her|iska|uska|woh|yeh|athu|idhu|"
                           r"adhu|ithu|athan|idhan)\b|அது|இது|அதன்|இதன்|वह|यह|इसका|उसका", re.I)


# ---------------------------------------------------------------- query rewrite
def should_rewrite(s: Settings, question: str, history: list[dict]) -> bool:
    if s.rag_rewrite == "never":
        return False
    if s.rag_rewrite == "always":
        return True
    d = detect(question)
    if d.style == "romanized":          # e.g. Thanglish question about a Tamil-script document
        return True
    prior_users = [m for m in history if m["role"] == "user"][:-1]
    return bool(prior_users) and (len(question.split()) <= 6 or bool(_PRONOUN_HINT.search(question)))


def parse_rewrite(raw: str) -> dict:
    """Pulls the JSON object out of a model reply; tolerates code fences and chatter. Returns {} when unusable."""
    if not raw:
        return {}
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except Exception:
        try:
            d = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except Exception:
            return {}
    if not isinstance(d, dict):
        return {}
    out = {}
    for k in ("standalone", "native", "english"):
        v = d.get(k)
        if isinstance(v, str) and 2 <= len(v.strip()) <= 400:
            out[k] = v.strip()
    kw = d.get("keywords")
    if isinstance(kw, list):
        out["keywords"] = [str(x).strip() for x in kw if isinstance(x, (str, int)) and str(x).strip()][:8]
    elif isinstance(kw, str) and kw.strip():
        out["keywords"] = [x.strip() for x in re.split(r"[,;]", kw) if x.strip()][:8]
    return out


def rewrite_query(s: Settings, question: str, history: list[dict]) -> dict:
    """One short model call (blocking). Failure is never fatal: returns {} and the original question is used."""
    ctx = [m for m in history if m["role"] in ("user", "assistant")][-5:-1]
    convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in ctx)
    user = (f"Chat so far:\n{convo}\n\n" if convo else "") + f"Latest question: {question}"
    body = build_payload(s, [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": user}],
                         stream=True, num_predict=220, temperature=0.0, use_system_prompt=False)
    body["format"] = "json"
    try:
        text, _ = chat_sync(s, body)
    except OllamaError:
        return {}
    return parse_rewrite(text)


def search_queries(question: str, rw: dict, limit: int = 4) -> list[str]:
    qs = [question, rw.get("standalone", ""), rw.get("native", ""), rw.get("english", ""),
          " ".join(rw.get("keywords", []))]
    seen, out = set(), []
    for q in qs:
        key = " ".join(normalize_token_text(q).lower().split())
        if q and key and key not in seen:
            seen.add(key)
            out.append(q)
    return out[:limit]


# ---------------------------------------------------------------- 'found' decision
def min_cosine(s: Settings, model: str | None) -> float:
    if s.rag_min_dense and s.rag_min_dense > 0:
        return s.rag_min_dense
    return DEFAULT_MIN_COS.get(model or "", FALLBACK_MIN_COS)


def keyword_coverage(question_queries: list[str], hit_text: str) -> tuple[float, int]:
    """Share of the question's content terms that appear in the best chunk (whole terms only)."""
    ht = set(terms(hit_text))
    best, best_n = 0.0, 0
    for q in question_queries:
        qt = {t for t in terms(q, query=True) if not t.startswith("~")}
        if not qt:
            continue
        n = sum(1 for t in qt if t in ht or (len(t) >= 6 and ("~4:" + t[:4]) in ht and any(
            0x0900 <= ord(ch) <= 0x0DFF for ch in t)))
        if n / len(qt) > best:
            best, best_n = n / len(qt), n
    return best, best_n


def decide_found(s: Settings, ret: retrieval.Retrieved, queries: list[str]) -> tuple[bool, str]:
    if not ret.hits:
        return False, "no matching text"
    cov, n = keyword_coverage(queries, ret.hits[0].text)
    if ret.model == "hash-ngram" and not (s.rag_min_dense and s.rag_min_dense > 0):
        # character n-grams of unrelated text still overlap (cosine 0.2-0.3), so cosine alone cannot refuse:
        # require real word overlap, or a very high cosine
        if cov >= 0.34 and n >= 2:
            return True, f"keyword match ({n} terms, {cov:.0%})"
        if ret.best_cosine is not None and ret.best_cosine >= 0.55:
            return True, f"similarity {ret.best_cosine:.2f}"
        return False, f"weak word overlap ({n} terms) and similarity {ret.best_cosine or 0:.2f}"
    if ret.model is not None and ret.best_cosine is not None:
        thr = min_cosine(s, ret.model)
        if ret.best_cosine >= thr:
            return True, f"similarity {ret.best_cosine:.2f} >= {thr:.2f}"
        if cov >= 0.5 and n >= 2:
            return True, f"keyword match ({n} terms, {cov:.0%})"
        return False, f"similarity {ret.best_cosine:.2f} < {thr:.2f} and weak keyword match ({n} terms)"
    if cov >= 0.34 and n >= 2:
        return True, f"keyword match ({n} terms, {cov:.0%})"
    return False, f"weak keyword match ({n} terms, {cov:.0%})"


# ---------------------------------------------------------------- citations
_CITE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(normalize_token_text(text)) if len(n.replace(",", "")) >= 2}


def _script_family(text: str) -> str:
    from ..lang.scripts import script_counts
    c = script_counts(text)
    return c.most_common(1)[0][0] if c else "none"


def validate_citations(answer: str, sources: list[dict], texts: list[str]) -> tuple[str, dict]:
    """sources[i] belongs to number i+1. Removes citations that point to a non-existent source and measures how
    well the cited sources support each sentence. Lexical support is only checkable when the answer and the source
    are in the same script; numbers are checked across scripts."""
    n = len(texts)
    invalid: list[int] = []

    def fix(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"[,;]", m.group(1))]
        good = [x for x in nums if 1 <= x <= n]
        invalid.extend(x for x in nums if not 1 <= x <= n)
        return "[" + ", ".join(map(str, good)) + "]" if good else ""

    fixed = _CITE.sub(fix, answer)
    fixed = re.sub(r"[ \t]{2,}", " ", fixed).strip()
    cited_all = sorted({int(x) for m in _CITE.finditer(fixed) for x in re.split(r"[,;]", m.group(1))})
    src_terms = [set(terms(t)) for t in texts]
    src_nums = [_numbers(t) for t in texts]
    all_nums = set().union(*src_nums) if src_nums else set()
    ans_script = _script_family(_CITE.sub("", fixed))
    same_script = [_script_family(t) == ans_script for t in texts]

    unsupported, uncited, num_bad, checked, supported = [], 0, [], 0, 0
    for i, sent in enumerate(split_sentences(fixed)):
        refs = sorted({int(x) for m in _CITE.finditer(sent) for x in re.split(r"[,;]", m.group(1))})
        body = _CITE.sub("", sent)
        content = {t for t in terms(body, query=True) if not t.startswith("~")}
        for num in _numbers(body):
            if num not in all_nums:
                num_bad.append({"sentence": i, "number": num})
        if len(content) < 4:
            continue
        if not refs:
            uncited += 1
            continue
        usable = [r - 1 for r in refs if same_script[r - 1]]
        if not usable:
            continue  # cross-script: cannot compare words, numbers were still checked above
        checked += 1
        union = set().union(*(src_terms[r] for r in usable))
        share = len(content & union) / len(content)
        if share >= 0.3:
            supported += 1
        else:
            unsupported.append({"sentence": i, "support": round(share, 2), "text": body.strip()[:140]})
    report = {"cited_sources": cited_all, "invalid_removed": sorted(set(invalid)), "n_sources": n,
              "no_citations": not cited_all, "uncited_sentences": uncited, "unsupported": unsupported,
              "number_mismatches": num_bad, "checkable_sentences": checked,
              "support_rate": round(supported / checked, 2) if checked else None}
    return fixed, report


# ---------------------------------------------------------------- the object used by chat_service
@dataclass
class RagContext:
    question: str
    queries: list
    rewrite: dict
    retrieved: retrieval.Retrieved
    found: bool
    why: str
    sources: list = field(default_factory=list)      # [{n, chunk_id, doc_id, doc, page_start, page_end, text, kind}]
    refused_by_model: bool = False

    def sources_for_ui(self) -> list[dict]:
        out = []
        for s in self.sources:
            snippet = s["text"][:220] + ("..." if len(s["text"]) > 220 else "")
            out.append({"n": s["n"], "chunk_id": s["chunk_id"], "doc_id": s["doc_id"], "doc": s["doc"],
                        "page_start": s["page_start"], "page_end": s["page_end"], "kind": s["kind"],
                        "snippet": snippet, "score": s.get("score"), "cosine": s.get("cosine")})
        return out

    def not_found_message(self, plan: RoutePlan) -> str:
        if plan.style == "thanglish":
            return NOT_FOUND_MSG["ta-roman"]
        if plan.style == "hinglish":
            return NOT_FOUND_MSG["hi-roman"]
        return NOT_FOUND_MSG.get(plan.target_language, NOT_FOUND_MSG["en"])

    def system_block(self) -> str:
        return (
            "You answer from the user's own documents. Use ONLY the numbered sources given in the user's message.\n"
            "Rules:\n"
            "- Put the source number in square brackets after every fact, like [1] or [2][3]. Always write the "
            "numbers with digits 0-9 and square brackets.\n"
            f"- If the sources do not contain the answer, reply with exactly {NOT_FOUND_TOKEN} and nothing else.\n"
            "- Never use outside knowledge, never invent facts, names, numbers or page numbers.\n"
            "- Copy numbers, dates and names exactly as they appear in the sources.\n"
            "- Keep the answer short. Answer in the language and style you were told to use above."
        )

    def user_block(self) -> str:
        parts = []
        for s in self.sources:
            pg = f"page {s['page_start']}" if s["page_start"] == s["page_end"] else f"pages {s['page_start']}-{s['page_end']}"
            parts.append(f"[{s['n']}] ({s['doc']}, {pg})\n{s['text']}")
        return "Sources:\n\n" + "\n\n".join(parts)

    def finish(self, text: str) -> tuple[str, dict]:
        t = text.strip()
        if t.upper().startswith(NOT_FOUND_TOKEN):
            self.refused_by_model = True
            return "", {"not_found": True, "by": "model"}  # caller substitutes the localized message
        fixed, report = validate_citations(t, self.sources, [s["text"] for s in self.sources])
        report["not_found"] = False
        return fixed, report


def build_context(s: Settings, question: str, rw: dict, ret: retrieval.Retrieved, queries: list[str]) -> RagContext:
    found, why = decide_found(s, ret, queries)
    ctx = RagContext(question, queries, rw, ret, found, why)
    budget = s.rag_context_tokens
    for h in ret.hits:
        if len(ctx.sources) >= s.rag_top_k:
            break
        tk = estimate_tokens(h.text) + 12
        text = h.text
        if tk > budget:
            if budget < 150 or ctx.sources and budget < 200:
                break
            text, tk = trim_to_tokens(h.text, budget - 12), budget
        budget -= tk
        ctx.sources.append({"n": len(ctx.sources) + 1, "chunk_id": h.chunk_id, "doc_id": h.document_id,
                            "doc": h.doc_name, "page_start": h.page_start, "page_end": h.page_end, "text": text,
                            "kind": h.kind, "score": round(h.score, 4),
                            "cosine": round(h.cosine, 3) if h.cosine is not None else None})
    return ctx


_SUMMARY_RE = re.compile(
    r"\b(summari[sz]e|summary|overview|tl;?dr|gist|key\s+points|main\s+points)\b",
    re.I,
)


def _is_summary_request(question: str) -> bool:
    return bool(_SUMMARY_RE.search(question or ""))


def _summary_retrieved(s: Settings, doc_ids: list[int] | None) -> retrieval.Retrieved:
    from ..memory.db import get_db
    con = get_db()
    limit = max(s.rag_top_k + 4, 8)
    if doc_ids:
        ph = ",".join("?" * len(doc_ids))
        rows = con.execute(
            f"SELECT c.id, c.document_id, d.name AS doc_name, c.page_start, c.page_end, c.text, c.kind "
            f"FROM chunks c JOIN documents d ON d.id=c.document_id "
            f"WHERE d.status='ready' AND c.document_id IN ({ph}) "
            f"ORDER BY c.document_id, c.ord LIMIT ?",
            (*doc_ids, limit),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT c.id, c.document_id, d.name AS doc_name, c.page_start, c.page_end, c.text, c.kind "
            "FROM chunks c JOIN documents d ON d.id=c.document_id "
            "WHERE d.status='ready' ORDER BY c.document_id, c.ord LIMIT ?",
            (limit,),
        ).fetchall()
    hits = [
        retrieval.Hit(
            chunk_id=r["id"],
            document_id=r["document_id"],
            doc_name=r["doc_name"],
            page_start=r["page_start"],
            page_end=r["page_end"],
            text=r["text"],
            kind=r["kind"],
            score=1.0,
            dense_score=1.0,
            bm25_score=1.0,
        )
        for r in rows
    ]
    return retrieval.Retrieved(hits=hits, embed_model=None, total_chunks=len(hits), notes=[])


def make_retriever(s: Settings):
    """Async callable for chat_service.run_chat(retriever=...)."""
    async def retriever(question: str, history: list[dict], conv: dict, opts) -> RagContext:
        doc_ids = opts.doc_ids if opts is not None else None
        if _is_summary_request(question):
            ret = await asyncio.to_thread(_summary_retrieved, s, doc_ids)
            if ret.hits:
                ctx = build_context(s, question, {}, ret, [question])
                ctx.found = True
                ctx.reason = "summary"
                return ctx
        rw = await asyncio.to_thread(rewrite_query, s, question, history) if should_rewrite(s, question, history) else {}
        queries = search_queries(question, rw)
        ret = await asyncio.to_thread(retrieval.search, s, queries, top_k=s.rag_top_k + 2, doc_ids=doc_ids)
        return build_context(s, question, rw, ret, queries)
    return retriever
