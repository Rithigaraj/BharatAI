"""Response checker (Phase 6): is the reply in the language and script the router asked for?

Two entry points:
- early_script_check(): cheap check on the first ~40 letters of a streaming reply (script only). Lets the chat
  service restart a wrong-script reply before the user has seen any of it.
- check_reply(): full check on the finished reply (script + language).

Design rule: only fail on CLEAR evidence. Short replies, code-heavy replies and low-confidence detections pass,
because a false alarm costs a whole extra generation on a CPU-only laptop.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import scripts
from .detect import detect
from .normalizer import normalize_for_detection
from .router import RoutePlan

MIN_LETTERS = 12            # fewer letters than this: not enough to judge
EARLY_LETTERS = 40
EN_FAIL_CONF = 0.8          # replied in English when a roman Indian language was wanted: needs this much confidence
LANG_FAIL_CONF = 0.75


@dataclass
class CheckResult:
    ok: bool
    reason: str = ""            # machine-readable: ok | wrong-script | wrong-language | replied-in-english | too-short
    message: str = ""           # human-readable
    expected: dict = field(default_factory=dict)
    got: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _letters(text: str) -> int:
    return sum(scripts.script_counts(text).values())


def early_script_check(plan: RoutePlan, text: str) -> CheckResult:
    clean = normalize_for_detection(text)
    c = scripts.script_counts(clean)
    total = sum(c.values())
    exp = {"language": plan.target_language, "script": plan.target_script, "style": plan.style}
    if total < EARLY_LETTERS:
        return CheckResult(True, "too-short", "", exp, {})
    latin = c.get("Latin", 0)
    native = total - latin
    got = {"latin_share": round(latin / total, 2), "native_share": round(native / total, 2)}
    if plan.style == "native":
        want = c.get(plan.target_script, 0)
        latin = c.get("Latin", 0)
        # Allow mixed answers (technical terms, citations, code names) as long as the
        # target script is clearly present. Only fail when the reply is mostly Latin / wrong script.
        if want / total < 0.35 or (want < 20 and want < latin):
            return CheckResult(False, "wrong-script", f"expected {plan.target_script} script", exp, got)
    elif plan.style in ("english", "thanglish", "hinglish", "romanized"):
        if native / total > 0.5:
            return CheckResult(False, "wrong-script", "expected Roman letters but got native script", exp, got)
    return CheckResult(True, "ok", "", exp, got)


def check_reply(plan: RoutePlan, text: str) -> CheckResult:
    clean = normalize_for_detection(text)
    exp = {"language": plan.target_language, "script": plan.target_script, "style": plan.style}
    if _letters(clean) < MIN_LETTERS:
        return CheckResult(True, "too-short", "", exp, {})
    early = early_script_check(plan, clean)
    if not early.ok:
        return early
    d = detect(clean)
    got = {"language": d.language, "label": d.label, "style": d.style, "confidence": d.confidence}

    if plan.style == "native":
        if d.style == "native" and d.language != plan.target_language and not d.low_confidence:
            return CheckResult(False, "wrong-language",
                               f"expected {plan.target_label} but the reply looks like {d.label}", exp, got)
        if d.style != "native":
            # mostly Latin letters (e.g. an answer full of code or terms) -> script share already passed above
            return CheckResult(True, "ok", "", exp, got)
        return CheckResult(True, "ok", "", exp, got)

    if plan.style == "english":
        if d.style == "native":
            return CheckResult(False, "wrong-script", "expected English but got native script", exp, got)
        if d.style == "romanized" and d.confidence >= LANG_FAIL_CONF:
            return CheckResult(False, "wrong-language", f"expected English but the reply looks like {d.label}",
                               exp, got)
        return CheckResult(True, "ok", "", exp, got)

    # roman styles: thanglish / hinglish / romanized
    if d.style == "english" and d.confidence >= EN_FAIL_CONF:
        return CheckResult(False, "replied-in-english",
                           f"expected {plan.target_label} but the reply is plain English", exp, got)
    if d.style == "romanized" and d.language != plan.target_language and d.confidence >= LANG_FAIL_CONF:
        return CheckResult(False, "wrong-language",
                           f"expected {plan.target_label} but the reply looks like {d.label}", exp, got)
    return CheckResult(True, "ok", "", exp, got)


def retry_instruction(plan: RoutePlan, result: CheckResult) -> str:
    """Extra system text for the single retry."""
    if plan.style == "native":
        return (f"IMPORTANT: Your previous answer was not written in {plan.target_label}. "
                f"Rewrite the ENTIRE answer in {plan.target_label} using {plan.target_script} script. "
                f"Do not use English sentences. You may keep short technical terms, code, names, and numbers in English/Latin when needed, "
                f"but every sentence and explanation must be in {plan.target_script} script.")
    if plan.style == "english":
        return "IMPORTANT: Your previous answer was not in English. Write the whole answer in English."
    return (f"IMPORTANT: Your previous answer was not in {plan.target_label}. Write the whole answer in "
            f"{plan.target_label} using English letters only (no native script, no plain English sentences).")
