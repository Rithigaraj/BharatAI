import json, re
from pathlib import Path

from app.lang.detect import detect
from app.lang.normalizer import normalize_for_detection, loose_key
from app.lang.router import route, compose_system_prompt
from app.lang.thanglish import load_pack, select_examples

ROOT = Path(__file__).resolve().parents[2]


def lab(t):
    return detect(t).label


def test_unique_scripts():
    assert lab("நாளை சென்னைக்கு செல்ல வேண்டும்") == "Tamil"
    assert lab("ఈ కోడ్ పని చేయడం లేదు") == "Telugu"
    assert lab("ನಾನು ನಾಳೆ ಬೆಂಗಳೂರಿಗೆ ಹೋಗಬೇಕು") == "Kannada"
    assert lab("ഈ കോഡ് പ്രവർത്തിക്കുന്നില്ല") == "Malayalam"
    assert lab("આ કોડ કામ કરતો નથી") == "Gujarati"
    assert lab("ਇਹ ਕੋਡ ਕੰਮ ਨਹੀਂ ਕਰ ਰਿਹਾ") == "Punjabi"
    assert lab("ଏହି କୋଡ୍ କାମ କରୁନାହିଁ") == "Odia"


def test_shared_scripts():
    assert lab("यह कोड काम नहीं कर रहा है, क्या आप मदद कर सकते हैं?") == "Hindi"
    assert lab("हा कोड चालत नाही, तुम्ही मदत करू शकता का?") == "Marathi"
    assert lab("এই কোডটা কাজ করছে না, আপনি কি সাহায্য করতে পারেন?") == "Bengali"
    assert lab("এই ক'ডটো কাম কৰা নাই, আপুনি সহায় কৰিব পাৰিবনে?") == "Assamese"


def test_assamese_letter_is_decisive():
    assert lab("মোৰ নাম ৰাম") == "Assamese"


def test_romanized():
    assert lab("Enakku Python kathukanum.") == "Thanglish"
    assert lab("Indha code work aagala.") == "Thanglish"
    assert lab("Mujhe Python seekhni hai, kahan se start karun?") == "Hinglish"
    assert lab("Explain what a variable is in programming.") == "English"
    assert lab("How to install python") == "English"


def test_code_mixed_native():
    d = detect("நான் Python கற்கணும்")
    assert d.label == "Tamil" and d.code_mixed


def test_nothing_to_detect():
    assert detect("123 😀 !!").language == "und"
    assert detect("").language == "und"


def test_code_blocks_do_not_pollute():
    t = "இந்த code வேலை செய்யவில்லை\n```python\nprint('the is a an of and to in it')\n```"
    assert lab(t) == "Tamil"
    assert "print" not in normalize_for_detection(t)


def test_loose_key():
    assert loose_key("naalaikku") == loose_key("nalaiku")


def test_pack_valid():
    p = load_pack()
    assert len(p["examples"]) >= 30 and len(p["tech_terms"]) >= 40
    for e in p["examples"]:
        assert not re.search(r"[\u0B80-\u0BFF]", e["assistant"] + e["user"])
    assert len({e["id"] for e in p["examples"]}) == len(p["examples"])


def test_example_selection_prefers_relevant():
    ids = [e["id"] for e in select_examples("ModuleNotFoundError varudhu python", 3)]
    assert 27 in ids and len(ids) == 3


def test_router_mirrors():
    t = "Enakku Python kathukanum."
    p = route(detect(t), t)
    assert p.style == "thanglish" and p.target_script == "Latin" and p.fewshot_ids
    assert "Thanglish" in compose_system_prompt("base", p)
    t = "प्रोग्रामिंगमध्ये व्हेरिएबल म्हणजे काय?"
    p = route(detect(t), t)
    assert p.target_language == "mr" and "not Hindi" in p.system_addendum


def test_router_preferences_and_prior():
    t = "Enakku Python kathukanum."
    assert route(detect(t), t, script_preference="native").target_script == "Tamil"
    assert route(detect("What is an API?"), "What is an API?", response_language="ta").style == "native"
    short = detect("ok")
    prior = detect("Enakku Python kathukanum.")
    assert route(short, "ok", prior=prior).style == "thanglish"
    assert route(detect("😀"), "😀").style == "english"


def test_seed_set_thresholds():
    rows = [l.split("\t", 1) for l in (ROOT / "eval/datasets/lid_seed.tsv").read_text(encoding="utf-8").splitlines() if "\t" in l]
    bad = [(a, detect(b).label) for a, b in rows if detect(b).label != a]
    assert len(bad) <= 2, bad
