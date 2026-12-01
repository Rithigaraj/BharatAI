"""API tests with a fake Ollama stream (no model needed). Needs: pip install -r requirements.txt"""
import os
import tempfile

os.environ["BHARAT_SETTINGS"] = os.path.join(tempfile.mkdtemp(), "settings.json")

from fastapi.testclient import TestClient  # noqa: E402

from app.api import chat as chat_mod  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)


async def fake_stream(s, body):
    for t in ["வணக்கம்", " ", "world"]:
        yield {"type": "token", "text": t}
    yield {"type": "done", "stats": {"ttft_s": 0.1, "gen_tok_s": 9.0, "out_tokens": 3}}


def test_chat_streams_events(monkeypatch):
    monkeypatch.setattr(chat_mod, "stream_chat", fake_stream)
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert r.text.count("data: ") == 5  # start + 3 tokens + done
    assert "வணக்கம்" in r.text


def test_chat_non_stream(monkeypatch):
    monkeypatch.setattr(chat_mod, "stream_chat", fake_stream)
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}], "stream": False})
    assert r.json()["text"] == "வணக்கம் world"


def test_last_message_must_be_user():
    r = client.post("/chat", json={"messages": [{"role": "assistant", "content": "x"}]})
    assert r.status_code == 422


def test_settings_roundtrip_and_loopback_rule():
    assert client.get("/settings").json()["model"]
    assert client.put("/settings", json={"temperature": 0.5}).json()["temperature"] == 0.5
    assert client.put("/settings", json={"ollama_host": "http://example.com"}).status_code == 422
    assert client.put("/settings", json={"temperature": 9}).status_code == 422
