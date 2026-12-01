"""Part 4 tests: conversations, trimming, checker, chat pipeline with a fake model. No Ollama needed."""
import asyncio
import os
import tempfile

os.environ["BHARAT_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["BHARAT_SETTINGS"] = os.path.join(tempfile.mkdtemp(), "s.json")
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))

from app.core.formatter import clean_reply, make_title  # noqa: E402
from app.core.settings import get_settings  # noqa: E402
from app.core.tokens import estimate_tokens  # noqa: E402
from app.lang.checker import check_reply  # noqa: E402
from app.lang.detect import detect  # noqa: E402
from app.lang.router import route  # noqa: E402
from app.memory import conversations as conv  # noqa: E402
from app.memory.db import close_db, get_db  # noqa: E402
from app.services.chat_service import ChatOptions, run_chat  # noqa: E402

TA = "Python கற்றுக்கொள்ள முதலில் அடிப்படைகளைப் படிக்கவும். தினமும் ஒரு மணி நேரம் பயிற்சி செய்யுங்கள்."
EN = "To learn Python you should start with the basics and practice every day for an hour or so."
TH = "Mudhalla Python install pannunga, appuram print, variables, loops kathukalam. Daily oru mani neram practice pannunga."


def fake_model(*replies):
    """Returns a stream_fn that answers with the given replies in order (one per call) and records the bodies."""
    calls = []

    async def stream_fn(s, body):
        calls.append(body)
        text = replies[min(len(calls) - 1, len(replies) - 1)]
        for i in range(0, len(text), 7):
            yield {"type": "token", "text": text[i:i + 7]}
        yield {"type": "done", "stats": {"out_tokens": len(text), "gen_tok_s": 5.0}}

    stream_fn.calls = calls
    return stream_fn


def collect(cid, text, model, **kw):
    async def go():
        return [ev async for ev in run_chat(get_settings(), cid, text, ChatOptions(**kw), stream_fn=model)]
    return asyncio.run(go())


def types(events):
    return [e["type"] for e in events]


def test_conversation_crud_and_restart_persistence():
    c = conv.create_conversation()
    conv.add_message(c["id"], "user", "hello")
    conv.add_message(c["id"], "assistant", "hi there")
    close_db()  # simulates closing the app
    assert [m["content"] for m in conv.get_messages(c["id"])] == ["hello", "hi there"]
    assert conv.list_conversations()[0]["n_messages"] == 2
    assert get_db().execute("PRAGMA user_version").fetchone()[0] >= 2
    assert conv.delete_conversation(c["id"]) and conv.get_conversation(c["id"]) is None
    assert get_db().execute("SELECT COUNT(*) FROM messages WHERE conversation_id=?", (c["id"],)).fetchone()[0] == 0


def test_trim_history_keeps_latest_and_starts_with_user():
    msgs = []
    for i in range(30):
        msgs += [{"role": "user", "content": f"question number {i} " * 10}, {"role": "assistant", "content": f"answer {i} " * 10}]
    msgs.append({"role": "user", "content": "final question"})
    kept, dropped = conv.trim_history(msgs, 400, 24)
    assert kept[-1]["content"] == "final question" and kept[0]["role"] == "user"
    assert dropped > 0 and sum(estimate_tokens(m["content"]) for m in kept) <= 400
    # a huge last message is shortened, never dropped
    kept, _ = conv.trim_history([{"role": "user", "content": "word " * 5000}], 300, 24)
    assert len(kept) == 1 and estimate_tokens(kept[0]["content"]) <= 310


def test_formatter():
    assert clean_reply("<think>hmm</think>\nAssistant: Hello  world") == "Hello world"
    assert clean_reply("Hi <think>never closed") == "Hi"
    assert make_title("x " * 100).endswith("...") and make_title("  ") == "New chat"


def test_checker_cases():
    ta = route(detect("நான் எப்படி Python கற்றுக்கொள்வது?"), "நான் எப்படி Python கற்றுக்கொள்வது?")
    assert check_reply(ta, TA).ok
    assert check_reply(ta, EN).reason == "wrong-script"
    th = route(detect("Enakku Python kathukanum epdi start panrathu?"), "Enakku Python kathukanum epdi start panrathu?")
    assert th.style == "thanglish" and check_reply(th, TH).ok
    assert check_reply(th, EN).reason == "replied-in-english"
    assert check_reply(th, "ok").ok  # too short to judge


def test_pipeline_happy_path_saves_history():
    c = conv.create_conversation()
    ev = collect(c["id"], "நான் எப்படி Python கற்றுக்கொள்வது?", fake_model(TA))
    assert types(ev)[:2] == ["start", "route"] and ev[-1]["type"] == "done" and not ev[-1]["retried"]
    assert "".join(e["text"] for e in ev if e["type"] == "token") == TA
    msgs = conv.get_messages(c["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["content"] == TA
    assert conv.get_conversation(c["id"])["title"] != "New chat"


def test_pipeline_retries_once_on_wrong_language():
    c = conv.create_conversation()
    model = fake_model(EN, TA)
    ev = collect(c["id"], "நான் எப்படி Python கற்றுக்கொள்வது?", model)
    t = types(ev)
    assert "retry" in t and "reset" in t and len(model.calls) == 2
    assert "IMPORTANT" in model.calls[1]["messages"][0]["content"]
    assert ev[-1]["retried"] and conv.get_messages(c["id"])[-1]["content"] == TA


def test_pipeline_retries_only_once_then_warns():
    c = conv.create_conversation()
    model = fake_model(EN, EN)
    ev = collect(c["id"], "நான் எப்படி Python கற்றுக்கொள்வது?", model)
    assert len(model.calls) == 2 and "warning" in types(ev) and ev[-1]["type"] == "done"


def test_multi_turn_sends_history_and_follow_up_keeps_language():
    c = conv.create_conversation()
    collect(c["id"], "Enakku Python kathukanum epdi start panrathu?", fake_model(TH))
    model = fake_model(TH)
    ev = collect(c["id"], "ok", model)  # 'ok' says nothing about language: reuse the earlier Thanglish
    route_ev = next(e for e in ev if e["type"] == "route")
    assert route_ev["style"] == "thanglish"
    sent = model.calls[0]["messages"]
    assert sent[0]["role"] == "system" and [m["role"] for m in sent[1:]] == ["user", "assistant", "user"]


def test_fixed_language_and_regenerate():
    c = conv.create_conversation(response_language="en")
    ev = collect(c["id"], "நான் எப்படி Python கற்றுக்கொள்வது?", fake_model(EN))
    assert next(e for e in ev if e["type"] == "route")["target_language"] == "en"
    ev = collect(c["id"], "", fake_model(EN + " Again."), regenerate=True)
    msgs = conv.get_messages(c["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["content"].endswith("Again.")


def test_errors_are_reported_not_raised():
    c = conv.create_conversation()

    async def boom(s, body):
        from app.core.ollama_client import OllamaUnavailable
        raise OllamaUnavailable("Cannot reach Ollama")
        yield  # pragma: no cover

    ev = collect(c["id"], "hello there", boom)
    assert ev[-1]["type"] == "error" and "Ollama" in ev[-1]["message"]
    assert collect("nope", "hi", fake_model("x"))[-1]["type"] == "error"


from envguard import isolate  # noqa: E402

isolate(globals())
