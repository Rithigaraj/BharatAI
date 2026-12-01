import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import report  # noqa: E402


def row(lang, i, ok=True, lang_ok=True, disamb=None):
    return {"id": f"{lang}-{i}", "lang": lang, "run": 1, "script_ok": ok, "lang_ok": lang_ok, "disamb_ok": disamb,
            "ttft_s": 1.0, "gen_tok_s": 5.0, "tokens_per_char": 0.4, "truncated": False, "error": None}


def test_status_logic():
    rows = [row("Tamil", i) for i in range(4)] + [row("Telugu", i, ok=False, lang_ok=False) for i in range(4)]
    s = {x["lang"]: x for x in report.summarize(rows, [])}
    assert s["Tamil"]["status"] == "Experimental"  # 1/3 met, no ratings, LID unmeasured
    ratings = [{"prompt_id": f"Tamil-{i}", "run": "1", "rater": r, "fluency": 4.0, "lang_yn": None}
               for i in range(2) for r in ("a", "b")]
    s = {x["lang"]: x for x in report.summarize(rows, ratings)}
    assert s["Tamil"]["status"] == "Beta"  # 2/3
    assert s["Telugu"]["status"] == "Experimental"


def test_never_verified_without_lid():
    rows = [row("Tamil", i) for i in range(4)]
    ratings = [{"prompt_id": f"Tamil-{i}", "run": "1", "rater": r, "fluency": 5.0, "lang_yn": None}
               for i in range(4) for r in ("a", "b")]
    assert report.summarize(rows, ratings)[0]["status"] != "Verified"
