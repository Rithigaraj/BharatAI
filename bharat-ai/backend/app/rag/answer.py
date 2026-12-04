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

# Shown when the knowledge base is empty (document-only mode: the assistant never answers from general knowledge).
NO_DOCS_MSG = {
    "en": "Please upload a document first (Documents tab). I only answer from your documents.",
    "ta": "முதலில் ஒரு ஆவணத்தைப் பதிவேற்றவும் (Documents tab). நான் உங்கள் ஆவணங்களிலிருந்து மட்டுமே பதில் சொல்வேன்.",
    "ta-roman": "Mudhalil oru document upload pannunga (Documents tab). Naan ungal documents-la irundhu mattum dhaan answer pannuven.",
    "hi": "कृपया पहले एक दस्तावेज़ अपलोड करें (Documents tab)। मैं केवल आपके दस्तावेज़ों से उत्तर देता हूँ।",
    "hi-roman": "Pehle ek document upload kijiye (Documents tab). Main sirf aapke documents se hi jawab deta hoon.",
    "te": "దయచేసి ముందుగా ఒక పత్రాన్ని అప్‌లోడ్ చేయండి (Documents tab). నేను మీ పత్రాల నుండి మాత్రమే సమాధానం ఇస్తాను.",
    "kn": "ದಯವಿಟ್ಟು ಮೊದಲು ಒಂದು ದಾಖಲೆಯನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ (Documents tab). ನಾನು ನಿಮ್ಮ ದಾಖಲೆಗಳಿಂದ ಮಾತ್ರ ಉತ್ತರಿಸುತ್ತೇನೆ.",
    "ml": "ആദ്യം ഒരു രേഖ അപ്‌ലോഡ് ചെയ്യുക (Documents tab). ഞാൻ നിങ്ങളുടെ രേഖകളിൽ നിന്ന് മാത്രമേ ഉത്തരം നൽകൂ.",
    "bn": "অনুগ্রহ করে আগে একটি নথি আপলোড করুন (Documents tab)। আমি শুধু আপনার নথি থেকে উত্তর দিই।",
    "mr": "कृपया आधी एक दस्तऐवज अपलोड करा (Documents tab). मी फक्त तुमच्या दस्तऐवजांतून उत्तर देतो.",
    "gu": "કૃપા કરીને પહેલા એક દસ્તાવેજ અપલોડ કરો (Documents tab). હું ફક્ત તમારા દસ્તાવેજોમાંથી જ જવાબ આપું છું.",
    "pa": "ਕਿਰਪਾ ਕਰਕੇ ਪਹਿਲਾਂ ਇੱਕ ਦਸਤਾਵੇਜ਼ ਅੱਪਲੋਡ ਕਰੋ (Documents tab)। ਮੈਂ ਸਿਰਫ਼ ਤੁਹਾਡੇ ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚੋਂ ਹੀ ਜਵਾਬ ਦਿੰਦਾ ਹਾਂ।",
    "or": "ଦୟାକରି ପ୍ରଥମେ ଗୋଟିଏ ଦଲିଲ ଅପଲୋଡ୍ କରନ୍ତୁ (Documents tab)। ମୁଁ କେବଳ ଆପଣଙ୍କ ଦଲିଲରୁ ଉତ୍ତର ଦିଏ।",
    "as": "অনুগ্ৰহ কৰি প্ৰথমে এখন নথি আপলোড কৰক (Documents tab)। মই কেৱল আপোনাৰ নথিৰ পৰাই উত্তৰ দিওঁ।",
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
    "the native script when the language is Indian, plus English if useful. If the user message names the language "
    "of the documents, also add \"document\" = the question translated into that language (native script)."
)

_PRONOUN_HINT = re.compile(r"\b(it|its|that|this|those|these|they|them|he|she|his|her|iska|uska|woh|yeh|athu|idhu|"
                           r"adhu|ithu|athan|idhan)\b|அது|இது|அதன்|இதன்|वह|यह|इसका|उसका", re.I)


# ---------------------------------------------------------------- query rewrite
def should_rewrite(s: Settings, question: str, history: list[dict], doc_langs: list[str] | None = None) -> bool:
    if s.rag_rewrite == "never":
        return False
    if s.rag_rewrite == "always":
        return True
    d = detect(question)
    if d.style == "romanized":          # e.g. Thanglish question about a Tamil-script document
        return True
    if doc_langs and d.language not in ("und", "en") and d.language not in doc_langs[:2]:
        return True                     # e.g. Hindi question about an English document: search in the document's language
    if doc_langs and d.language == "en" and doc_langs[0] not in ("en", "und"):
        return True                     # English question about a Tamil/Hindi/... document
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
    for k in ("standalone", "native", "english", "document"):
        v = d.get(k)
        if isinstance(v, str) and 2 <= len(v.strip()) <= 400:
            out[k] = v.strip()
    kw = d.get("keywords")
    if isinstance(kw, list):
        out["keywords"] = [str(x).strip() for x in kw if isinstance(x, (str, int)) and str(x).strip()][:8]
    elif isinstance(kw, str) and kw.strip():
        out["keywords"] = [x.strip() for x in re.split(r"[,;]", kw) if x.strip()][:8]
    return out


def rewrite_query(s: Settings, question: str, history: list[dict], doc_lang_names: list[str] | None = None) -> dict:
    """One short model call (blocking). Failure is never fatal: returns {} and the original question is used."""
    ctx = [m for m in history if m["role"] in ("user", "assistant")][-5:-1]
    convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in ctx)
    user = (f"Chat so far:\n{convo}\n\n" if convo else "") + f"Latest question: {question}"
    if doc_lang_names:
        user += f"\n\nThe documents are written in: {', '.join(doc_lang_names)}."
    body = build_payload(s, [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": user}],
                         stream=True, num_predict=220, temperature=0.0, use_system_prompt=False)
    body["format"] = "json"
    try:
        text, _ = chat_sync(s, body)
    except OllamaError:
        return {}
    return parse_rewrite(text)


def search_queries(question: str, rw: dict, limit: int = 5) -> list[str]:
    qs = [question, rw.get("standalone", ""), rw.get("document", ""), rw.get("native", ""), rw.get("english", ""),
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
            refs = list(range(1, n + 1))        # no citation: judge the sentence against ALL sources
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
    no_documents: bool = False
    summary: bool = False

    def sources_for_ui(self) -> list[dict]:
        out = []
        for s in self.sources:
            snippet = s["text"][:220] + ("..." if len(s["text"]) > 220 else "")
            out.append({"n": s["n"], "chunk_id": s["chunk_id"], "doc_id": s["doc_id"], "doc": s["doc"],
                        "page_start": s["page_start"], "page_end": s["page_end"], "kind": s["kind"],
                        "snippet": snippet, "score": s.get("score"), "cosine": s.get("cosine")})
        return out

    def not_found_message(self, plan: RoutePlan) -> str:
        table = NO_DOCS_MSG if self.no_documents else NOT_FOUND_MSG
        if plan.style == "thanglish":
            return table["ta-roman"]
        if plan.style == "hinglish":
            return table["hi-roman"]
        return table.get(plan.target_language, table["en"])

    def system_block(self) -> str:
        return (
            "You answer from the user's own documents. Use ONLY the numbered sources given in the user's message.\n"
            "Rules:\n"
            "- Put the source number in square brackets after every fact, like [1] or [2][3]. Always write the "
            "numbers with digits 0-9 and square brackets.\n"
            f"- If the sources do not contain the answer, reply with exactly {NOT_FOUND_TOKEN} and nothing else.\n"
            "- Never use outside knowledge, never invent facts, names, numbers or page numbers.\n"
            "- Copy numbers, dates and names exactly as they appear in the sources.\n"
            "- The sources may be written in a different language than your answer: translate the facts into the "
            "answer language, but keep names, numbers, dates and technical terms exactly as in the sources.\n"
            "- Keep the answer short. Answer in the language and style you were told to use above."
        )

    def user_block(self) -> str:
        parts = []
        for s in self.sources:
            pg = f"page {s['page_start']}" if s["page_start"] == s["page_end"] else f"pages {s['page_start']}-{s['page_end']}"
            parts.append(f"[{s['n']}] ({s['doc']}, {pg})\n{s['text']}")
        head = "Sources:\n\n"
        if self.summary:
            head = ("Sources (excerpts taken from across the document, in order). Summarize only what these excerpts "
                    "say.\n\n")
        return head + "\n\n".join(parts)

    def finish(self, text: str, strict: bool = False) -> tuple[str, dict]:
        t = text.strip()
        if t.upper().startswith(NOT_FOUND_TOKEN) or NOT_FOUND_TOKEN in t.upper()[:60]:
            self.refused_by_model = True
            return "", {"not_found": True, "by": "model"}  # caller substitutes the localized message
        fixed, report = validate_citations(t, self.sources, [s["text"] for s in self.sources])
        report["not_found"] = False
        if strict and not self.summary:
            # Grounding guard: a sentence-level check against the sources. Refuse only on clear evidence that the
            # model ignored the documents (nothing it said overlaps with them and the numbers are not in them).
            checked = report.get("checkable_sentences") or 0
            if checked >= 1 and report.get("support_rate") == 0.0 and (
                    report.get("no_citations") or checked >= 2 or report.get("number_mismatches")):
                return "", {**report, "not_found": True, "by": "guard"}
        return fixed, report


def build_context(s: Settings, question: str, rw: dict, ret: retrieval.Retrieved, queries: list[str], *,
                  budget: int | None = None, max_sources: int | None = None) -> RagContext:
    found, why = decide_found(s, ret, queries)
    ctx = RagContext(question, queries, rw, ret, found, why)
    budget = budget or s.rag_context_tokens
    max_sources = max_sources or s.rag_top_k
    for h in ret.hits:
        if len(ctx.sources) >= max_sources:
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
    r"\b(summari[sz]e|summary|overview|tl;?dr|gist|key\s+points|main\s+points|what\s+is\s+this\s+(?:document|pdf|file)\s+about|"
    r"saaransh|sarans|sankshep|surukkam|surukkama|surukki|sollu\s+document)\b"
    r"|சுருக்க|சுருக்கி|सारांश|संक्षेप|सार\s+बताओ|సారాంశం|సంక్షిప్త|ಸಾರಾಂಶ|ಸಂಕ್ಷಿಪ್ತ|സംഗ്രഹം|ചുരുക്ക|সারাংশ|সংক্ষেপ|"
    r"સારાંશ|સંક્ષિપ્ત|ਸਾਰ\b|ਸੰਖੇਪ|ସାରାଂଶ|ସଂକ୍ଷିପ୍ତ|সাৰাংশ",
    re.I,
)


def _is_summary_request(question: str) -> bool:
    return bool(_SUMMARY_RE.search(question or ""))


def _ready_doc_ids(doc_ids: list[int] | None) -> list[int]:
    from ..memory.db import get_db
    con = get_db()
    if doc_ids:
        ph = ",".join("?" * len(doc_ids))
        rows = con.execute(f"SELECT id FROM documents WHERE status='ready' AND n_chunks>0 AND id IN ({ph})", doc_ids)
    else:
        rows = con.execute("SELECT id FROM documents WHERE status='ready' AND n_chunks>0")
    return [r[0] for r in rows]


def _doc_languages(doc_ids: list[int]) -> list[str]:
    """Languages of the chunks of these documents, most common first (e.g. ['ta', 'en'])."""
    from ..memory.db import get_db
    if not doc_ids:
        return []
    ph = ",".join("?" * len(doc_ids))
    rows = get_db().execute(f"SELECT lang, COUNT(*) n FROM chunks WHERE document_id IN ({ph}) AND lang IS NOT NULL "
                            f"GROUP BY lang ORDER BY n DESC", doc_ids).fetchall()
    return [r[0] for r in rows if r[0] and r[0] != "und"]


def _summary_retrieved(s: Settings, doc_ids: list[int] | None, max_chunks: int = 8) -> retrieval.Retrieved:
    """Excerpts spread evenly over the whole document (start, middle, end) so a summary is not just page 1."""
    from ..memory.db import get_db
    ids = _ready_doc_ids(doc_ids)
    if not ids:
        return retrieval.Retrieved(hits=[], model=None)
    con = get_db()
    per_doc = max(2, max_chunks // len(ids))
    hits = []
    for did in ids[:max_chunks]:
        rows = con.execute(
            "SELECT c.id, c.document_id, d.name AS doc_name, c.page_start, c.page_end, c.text, c.kind "
            "FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.document_id=? AND c.kind='text' "
            "ORDER BY c.ord", (did,)).fetchall()
        if not rows:
            continue
        if len(rows) > per_doc:
            step = (len(rows) - 1) / (per_doc - 1)
            rows = [rows[i] for i in sorted({round(k * step) for k in range(per_doc)})]
        for r in rows:
            hits.append(retrieval.Hit(r["id"], r["document_id"], r["doc_name"], r["page_start"], r["page_end"],
                                      r["text"], r["kind"], 1.0))
    return retrieval.Retrieved(hits=hits, model=None)


def make_retriever(s: Settings):
    """Async callable for chat_service.run_chat(retriever=...)."""
    async def retriever(question: str, history: list[dict], conv: dict, opts) -> RagContext:
        requested = opts.doc_ids if opts is not None else None
        ready = await asyncio.to_thread(_ready_doc_ids, requested)
        if not ready:                                   # nothing to answer from: never fall back to general knowledge
            ctx = RagContext(question, [question], {}, retrieval.Retrieved(hits=[], model=None), False,
                             "no documents", no_documents=True)
            return ctx
        if _is_summary_request(question):
            ret = await asyncio.to_thread(_summary_retrieved, s, ready)
            if ret.hits:
                ctx = build_context(s, question, {}, ret, [question], budget=int(s.rag_context_tokens * 1.4),
                                    max_sources=6)
                ctx.found, ctx.why, ctx.summary = True, "summary request", True
                return ctx
        from ..lang.scripts import LANG_NAME
        doc_langs = await asyncio.to_thread(_doc_languages, ready)
        if should_rewrite(s, question, history, doc_langs):
            names = [LANG_NAME.get(c, c) for c in doc_langs[:2]]
            rw = await asyncio.to_thread(rewrite_query, s, question, history, names)
        else:
            rw = {}
        queries = search_queries(question, rw)
        ret = await asyncio.to_thread(retrieval.search, s, queries, top_k=s.rag_top_k + 2, doc_ids=ready)
        return build_context(s, question, rw, ret, queries)
    return retriever
