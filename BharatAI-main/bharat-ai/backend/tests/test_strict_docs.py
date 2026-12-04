"""Document-only mode: summary, empty knowledge base, grounding guard, cross-language rewrite trigger."""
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
from app.rag import answer, ingest  # noqa: E402
from app.services.chat_service import ChatOptions, run_chat  # noqa: E402

S = Settings(embed_model="hash-ngram", rag_rewrite="never")
F.digital_pdf(f"{D}/doc.pdf")
ingest.ingest_file(f"{D}/doc.pdf", S, use_ocr=False)


def fake(text):
    calls = []

    async def stream_fn(s, body):
        calls.append(body)
        yield {"type": "token", "text": text}
        yield {"type": "done", "stats": {}}
    stream_fn.calls = calls
    return stream_fn


def run(question, model, **kw):
    c = conv.create_conversation()

    async def go():
        return [e async for e in run_chat(S, c["id"], question, ChatOptions(**kw), stream_fn=model,
                                          retriever=answer.make_retriever(S))]
    return asyncio.run(go())


def final_text(ev):
    return "".join(e.get("text", "") for e in ev if e["type"] == "token")


def test_empty_knowledge_base_never_calls_the_model():
    m = fake("The capital of France is Paris.")
    ev = run("What is the capital of France?", m, doc_ids=[9999])   # no such document = nothing to answer from
    assert not m.calls and "upload a document" in final_text(ev).lower()


def test_summary_works_and_uses_sources():
    m = fake("The document describes a farm loan waiver and a solar subsidy [1].")
    ev = run("Please summarize this document", m)
    assert not [e for e in ev if e["type"] in ("warning", "error")], ev
    assert m.calls and m.calls[0]["messages"][-1]["content"].startswith("Sources")


def test_guard_blocks_answers_that_ignore_the_documents():
    m = fake("Paris is the capital of France and has about two million residents.")
    ev = run("Who is eligible for the farm loan waiver?", m)
    assert "could not find" in final_text(ev).lower().split("paris")[-1]


def test_summary_words_in_many_languages():
    for q in ["Summarize this", "இந்த ஆவணத்தை சுருக்கமாக சொல்லுங்கள்", "इस दस्तावेज़ का सारांश दीजिए", "ఈ పత్రం సారాంశం చెప్పు"]:
        assert answer._is_summary_request(q), q
    assert not answer._is_summary_request("Who is eligible for the loan waiver?")


def test_rewrite_when_question_language_differs_from_document():
    auto = Settings(rag_rewrite="auto")
    assert answer.should_rewrite(auto, "इस योजना की अंतिम तिथि क्या है?", [], ["en"])
    assert answer.should_rewrite(auto, "What is the last date for the scheme?", [], ["ta", "en"])
    assert not answer.should_rewrite(auto, "What is the last date for the scheme?", [], ["en"])
