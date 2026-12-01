import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

c = TestClient(app)


def test_detect_endpoint():
    r = c.post("/detect", json={"text": "Indha code work aagala."})
    assert r.status_code == 200 and r.json()["label"] == "Thanglish"


def test_route_endpoint():
    r = c.post("/route", json={"text": "Enakku Python kathukanum.", "script_preference": "native"})
    assert r.status_code == 200 and r.json()["target_script"] == "Tamil"


def test_route_bad_language():
    assert c.post("/route", json={"text": "hi", "response_language": "xx"}).status_code in (400, 422, 500)
