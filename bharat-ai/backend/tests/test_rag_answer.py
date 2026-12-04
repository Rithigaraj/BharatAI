"""Part 5C tests: rewrite parsing, 'found' decision, citation validator, full RAG chat with a fake model."""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

D = tempfile.mkdtemp()
os.environ["BHARAT_DB"] = os.path.join(D, "t.db")
os.environ["BHARAT_SETTINGS"] = os.path.join(D, "s.json")
sys.path.insert(0, str(Path(__file__).parent))

import pdf_factory as F  # noqa: E402

from app.core.settings import Settings  # noqa: E402
from app.memory import conversations as conv  # noqa: E402
from app.rag import answer, ingest, retrieval  # noqa: E402
from app.services.chat_service import ChatOptions, run_chat  # noqa: E402

S = Settings(embed_model="hash-ngram", rewrite="never") if False else Settings(embed_model="hash-ngram", rag_rewrite="never")
F.digital_pdf(f"{D}/doc.pdf")
DOC = ingest.ingest_file(f"{D}/doc.pdf", S, use_ocr=False)["document_id"]


def fake(*replies):
    calls = []

    async def stream_fn(s, body):
        calls.append(body)
        text = replies[min(len(calls) - 1, len(replies) - 1)]
        for i in range(0, len(text), 9):
            yield {"type": "token", "text": text[i:i + 9]}
        yield {"type": "done", "stats": {"out_tokens": 5}}
    stream_fn.calls = calls
    return stream_fn


def run(cid, text, model, **kw):
    async def go():
        return [e async for e in run_chat(S, cid, text, ChatOptions(**kw), stream_fn=model,
                                          retriever=answer.make_retriever(S))]
    return asyncio.run(go())


def test_parse_rewrite_is_forgiving():
    assert answer.parse_rewrite('{"standalone":"What is the deadline?","native":"","keywords":["deadline","loan"]}') == {
        "standalone": "What is the deadline?", "keywords": ["deadline", "loan"]}
    assert answer.parse_rewrite('Sure!\n```json\n{"english": "farm loan waiver", "keywords": "loan, waiver",}\n```')["keywords"] == ["loan", "waiver"]
    assert answer.parse_rewrite("not json at all") == {} and answer.parse_rewrite("") == {}
    assert answer.search_queries("Q", {"standalone": "q", "english": "Other", "keywords": ["a", "b"]}) == ["Q", "Other", "a b"]


def test_should_rewrite_rules():
    auto = Settings(rag_rewrite="auto")
    assert answer.should_rewrite(auto, "Farm loan waiver ku epdi apply panrathu?", [])        # romanized
    assert not answer.should_rewrite(auto, "Who is eligible for the farm loan waiver scheme?", [])
    hist = [{"role": "user", "content": "Tell me about the solar subsidy"}, {"role": "assistant", "content": "..."},
            {"role": "user", "content": "what is its deadline?"}]
    assert answer.should_rewrite(auto, "what is its deadline?", hist)                          # follow-up
    assert not answer.should_rewrite(Settings(rag_rewrite="never"), "iska deadline kya hai", hist)


def test_found_vs_not_found():
    good = retrieval.search(S, "Who is eligible for the farm loan waiver?")
    assert answer.decide_found(S, good, ["Who is eligible for the farm loan waiver?"])[0]
    bad_q = "What is the capital city of Australia and its population?"
    bad = retrieval.search(S, bad_q)
    assert not answer.decide_found(S, bad, [bad_q])[0]


def test_citation_validator():
    texts = ["Farmers owning less than five acres are eligible for a full waiver of crop loans up to 50000 rupees.",
             "The rooftop solar subsidy is 40 percent for systems up to three kilowatts."]
    src = [{}, {}]
    ok, rep = answer.validate_citations(
        "Farmers with under five acres get a full waiver of crop loans up to 50000 rupees [1]. "
        "Rooftop solar systems up to three kilowatts get a 40 percent subsidy [2].", src, texts)
    assert rep["invalid_removed"] == [] and rep["cited_sources"] == [1, 2] and rep["support_rate"] == 1.0
    fixed, rep = answer.validate_citations("The waiver covers crop loans up to 99999 rupees for all farmers [7].", src, texts)
    assert "[7]" not in fixed and rep["invalid_removed"] == [7] and rep["no_citations"]
    assert any(m["number"] == "99999" for m in rep["number_mismatches"])
    _, rep = answer.validate_citations("The subsidy is paid in cash to every household directly by the bank [2].", src, texts)
    assert rep["unsupported"], rep                       # cited source does not support the sentence
    _, rep = answer.validate_citations("Farmers should apply early because banks process applications slowly in practice.", src, texts)
    assert rep["uncited_sentences"] == 1


def test_rag_answer_with_citations_end_to_end():
    c = conv.create_conversation(kb_enabled=True)
    model = fake("Farmers with less than five acres are eligible for a full crop loan waiver up to 50000 rupees [1].")
    ev = run(c["id"], "Who is eligible for the farm loan waiver?", model)
    t = [e["type"] for e in ev]
    assert t[:3] == ["start", "route", "sources"] and ev[-1]["type"] == "done"
    src = next(e for e in ev if e["type"] == "sources")
    assert src["found"] and src["sources"][0]["page_start"] in (1, 2, 3, 4)
    cit = next(e for e in ev if e["type"] == "citations")
    assert cit["cited_sources"] == [1] and cit["number_mismatches"] == []
    sent = model.calls[0]["messages"]
    assert "ONLY the numbered sources" in sent[0]["content"]
    assert sent[-1]["content"].startswith("Sources:") and sent[-1]["content"].rstrip().endswith("farm loan waiver?")
    saved = conv.get_messages(c["id"])
    assert saved[0]["content"] == "Who is eligible for the farm loan waiver?"      # history keeps the plain question


def test_not_found_makes_no_model_call():
    c = conv.create_conversation(kb_enabled=True)
    model = fake("should never be used")
    ev = run(c["id"], "What is the capital city of Australia and its population?", model)
    assert model.calls == [] and ev[-1].get("not_found") is True
    assert "could not find" in "".join(e["text"] for e in ev if e["type"] == "token")


def test_model_says_not_found_gets_localized_message():
    c = conv.create_conversation(kb_enabled=True, response_language="ta")
    model = fake("NOT_FOUND")
    ev = run(c["id"], "Who is eligible for the farm loan waiver?", model)
    assert ev[-1]["type"] == "done" and ev[-1]["final_text"] == answer.NOT_FOUND_MSG["ta"]


def test_kb_off_still_uses_documents_in_strict_mode():
    """Document-only mode: even a chat created with kb_enabled=False is answered from the documents."""
    c = conv.create_conversation(kb_enabled=False)
    model = fake("Sure, here is a general answer about loans.")
    ev = run(c["id"], "Who is eligible for the farm loan waiver?", model)
    assert "sources" in [e["type"] for e in ev]
    assert model.calls[0]["messages"][-1]["content"].startswith("Sources:")


def test_plain_chat_only_when_strict_is_off():
    c = conv.create_conversation(kb_enabled=False)
    model = fake("Sure, here is a general answer about loans.")
    loose = Settings(embed_model="hash-ngram", rag_rewrite="never", strict_documents=False)

    async def go():
        return [e async for e in run_chat(loose, c["id"], "Who is eligible for the farm loan waiver?", ChatOptions(),
                                          stream_fn=model, retriever=answer.make_retriever(loose))]
    ev = asyncio.run(go())
    assert "sources" not in [e["type"] for e in ev]


def test_context_budget_limits_sources():
    s2 = Settings(embed_model="hash-ngram", rag_context_tokens=400, rag_top_k=4, rag_rewrite="never")
    ret = retrieval.search(s2, "farm loan waiver", top_k=6)
    ctx = answer.build_context(s2, "farm loan waiver", {}, ret, ["farm loan waiver"])
    assert 1 <= len(ctx.sources) <= 2
    assert sum(len(x["text"]) for x in ctx.sources) < 400 * 5


from envguard import isolate  # noqa: E402

isolate(globals())
