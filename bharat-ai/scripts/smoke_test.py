r"""End-to-end smoke test against a RUNNING backend (installed app or dev server). Needs only `requests`.

    python scripts\smoke_test.py --url http://127.0.0.1:8000 [--with-model]

Checks: health, settings, conversation create/list, PDF upload + ingestion + search, 'not found' without the model,
and (with --with-model) one real streamed chat reply and one knowledge-base answer with citations.
Run it once with Wi-Fi ON and once with Wi-Fi OFF: the results must be identical.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--with-model", action="store_true")
ap.add_argument("--pdf", default=str(ROOT / "eval" / "datasets" / "sample_pdfs" / "sample_digital.pdf"))
a = ap.parse_args()
U = a.url.rstrip("/")
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS  " if ok else "FAIL  ") + name + (f"   {detail}" if detail and not ok else ""))
    fails += (not ok)


def sse(path, body):
    out = []
    with requests.post(U + path, json=body, stream=True, timeout=900) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if line and line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


try:
    h = requests.get(U + "/health", timeout=10).json()
    check("health answers", True)
    check("Ollama reachable and model present", h.get("status") == "ok", json.dumps(h)[:300])
    s = requests.get(U + "/settings", timeout=10).json()
    check("settings readable", "model" in s)
    st = requests.get(U + "/rag/status", timeout=20).json()
    print("      search:", st["embedding_model"], "| OCR:", st["ocr"]["available"], st["ocr"]["languages"])
    c = requests.post(U + "/conversations", json={"kb_enabled": True}, timeout=10).json()
    check("create conversation", bool(c.get("id")))

    if not Path(a.pdf).exists():
        print("      sample PDF missing: run  python scripts\\make_sample_pdfs.py  first"); sys.exit(1)
    r = requests.post(U + "/rag/documents", params={"filename": "smoke.pdf"}, data=Path(a.pdf).read_bytes(), timeout=60).json()
    doc = r["document_id"]
    if r["status"] == "processing":
        for _ in range(240):
            d = requests.get(f"{U}/rag/documents/{doc}", timeout=10).json()
            if d["status"] != "processing":
                break
            time.sleep(1)
        check("PDF ingested", d["status"] == "ready", d.get("error") or "")
    else:
        check("PDF already in knowledge base", r["status"] == "duplicate")
    res = requests.post(U + "/rag/search", json={"query": "Who is eligible for the farm loan waiver?", "top_k": 3}, timeout=60).json()
    check("search returns hits with page numbers", bool(res["hits"]) and res["hits"][0]["page_start"] >= 1)
    ev = sse(f"/conversations/{c['id']}/chat", {"message": "What is the capital city of Australia and its population?"}) if not a.with_model else None
    if ev is not None:
        check("'not found' answer needs no model", ev[-1].get("not_found") is True, str(ev[-1])[:200])
    if a.with_model:
        ev = sse(f"/conversations/{c['id']}/chat", {"message": "Who is eligible for the farm loan waiver?"})
        text = "".join(e.get("text", "") for e in ev if e["type"] == "token")
        check("streamed answer arrives", ev[-1]["type"] == "done" and len(text) > 20, str(ev[-1])[:200])
        check("answer has sources", any(e["type"] == "sources" and e["sources"] for e in ev))
        c2 = requests.post(U + "/conversations", json={}, timeout=10).json()
        ev = sse(f"/conversations/{c2['id']}/chat", {"message": "நான் எப்படி Python கற்றுக்கொள்வது?"})
        text = "".join(e.get("text", "") for e in ev if e["type"] == "token")
        check("Tamil question gets a Tamil-script reply", sum(0x0B80 <= ord(ch) <= 0x0BFF for ch in text) > 10, text[:120])
    requests.delete(f"{U}/rag/documents/{doc}", timeout=10)
except requests.RequestException as e:
    check("backend reachable", False, str(e))
print("\nSMOKE TEST", "PASSED" if not fails else f"FAILED ({fails})")
sys.exit(1 if fails else 0)
