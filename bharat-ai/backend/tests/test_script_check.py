import json
from pathlib import Path

from app.core.script_check import LANGS, check_response

PROMPTS = json.loads((Path(__file__).resolve().parents[2] / "eval/datasets/prompts_60.json").read_text(encoding="utf-8"))


def test_prompt_set_shape():
    assert len(PROMPTS) == 60
    assert len({p["id"] for p in PROMPTS}) == 60
    assert {p["lang"] for p in PROMPTS} <= set(LANGS)


def test_native_prompts_pass_script_check():
    for p in PROMPTS:
        if p["lang"] in ("English", "Thanglish", "Hinglish"):
            continue
        assert check_response(p["lang"], p["prompt"])["script_ok"], p["id"]


def test_wrong_script_fails():
    tamil = next(p["prompt"] for p in PROMPTS if p["lang"] == "Tamil")
    assert not check_response("Hindi", tamil)["script_ok"]
    assert not check_response("Tamil", "This is an English answer about variables.")["script_ok"]


def test_romanized_reply_in_tamil_script_fails():
    tamil = next(p["prompt"] for p in PROMPTS if p["lang"] == "Tamil")
    assert not check_response("Thanglish", tamil)["script_ok"]
    r = check_response("Thanglish", "Python kathukka first basics-la irunthu start pannunga.")
    assert r["script_ok"] and r["lang_ok"] is None


def test_hindi_vs_marathi():
    assert check_response("Hindi", "वेरिएबल डेटा रखने की जगह है और यह नाम से पहचाना जाता है")["lang_ok"]
    marathi = "व्हेरिएबल म्हणजे डेटा साठवण्याची जागा आहे आणि ती नावाने ओळखली जाते"
    assert check_response("Marathi", marathi)["lang_ok"]
    assert not check_response("Hindi", marathi)["lang_ok"]


def test_bengali_vs_assamese():
    asm = "ভেৰিয়েবল হৈছে তথ্য ৰাখিবলৈ এটা ঠাই আৰু ইয়াৰ নাম থাকে"
    ben = "ভ্যারিয়েবল হলো তথ্য রাখার একটি জায়গা এবং এর একটি নাম থাকে"
    assert check_response("Assamese", asm)["lang_ok"] and not check_response("Bengali", asm)["lang_ok"]
    assert check_response("Bengali", ben)["lang_ok"] and not check_response("Assamese", ben)["lang_ok"]


def test_english_and_empty():
    assert check_response("English", "A variable is a name that stores a value in the program.")["lang_ok"]
    assert not check_response("English", "")["lang_ok"]
    assert check_response("Tamil", "")["lang_ok"] is False


def test_small_english_terms_allowed():
    r = check_response("Tamil", "மாறி (variable) என்பது தரவை சேமிக்கும் பெயர் ஆகும், உதாரணமாக x = 5.")
    assert r["script_ok"]
