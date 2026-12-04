"""Part 3 gate: do the two sample Thanglish inputs behave? Backend must be running (scripts\start_backend.ps1).

Automatic checks per reply: (a) detected as Thanglish, (b) reply has no Tamil script, (c) reply is mostly Roman letters,
(d) reply itself reads as Thanglish (classifier), (e) English tech term from the question is kept.
Style/naturalness still needs YOUR eyes (and a Tamil speaker's): read the replies printed below.
"""
import json, re, sys
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.lang.detect import detect  # noqa: E402

URL = "http://127.0.0.1:8000/chat/routed"
CASES = [("Enakku Python kathukanum.", "Python"), ("Indha code work aagala.", "code")]
extra = sys.argv[1:]
ok_all = True
for q, term in CASES + [(x, "") for x in extra]:
    r = requests.post(URL, json={"messages": [{"role": "user", "content": q}], "stream": False}, timeout=900)
    if r.status_code != 200:
        print("ERROR", r.status_code, r.text); sys.exit(1)
    d = r.json(); txt = d["text"]
    tamil = bool(re.search(r"[\u0B80-\u0BFF]", txt))
    letters = [c for c in txt if c.isalpha()]
    latin = sum(c.isascii() for c in letters) / max(1, len(letters))
    self_det = detect(txt).label
    checks = {"input detected Thanglish": d["route"]["detected"]["label"] == "Thanglish",
              "no Tamil script": not tamil, "mostly Roman letters": latin >= 0.95,
              "reply reads as Thanglish": self_det == "Thanglish",
              f"keeps English term '{term}'": (term.lower() in txt.lower()) if term else True}
    print("=" * 70, f"\nQ: {q}\nroute: {d['route']['target_label']}  tok/s: {d['stats']['gen_tok_s']}\nA: {txt}\n")
    for k, v in checks.items():
        print(("  PASS  " if v else "  FAIL  ") + k)
    ok_all &= all(checks.values())
print("\nGATE 3 (automatic part):", "PASS" if ok_all else "FAIL", "- now judge the style by eye.")
