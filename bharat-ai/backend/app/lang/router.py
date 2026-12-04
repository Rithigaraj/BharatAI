"""Router: detection + user preference -> how the assistant should reply.

Inputs
  detection          result of detect() on the latest user message
  prior              detection of an earlier user message (used when the latest one is too short/unclear)
  response_language  "auto" (mirror the user) or a code such as "ta", "hi", "en"
  script_preference  "auto" (mirror), "native" (always native script), "roman" (always Roman letters)
Output: RoutePlan, including the text to append to the system prompt.
Part 4 will feed response_language / script_preference from the settings modes.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .detect import Detection
from .scripts import LANG_NAME, SCRIPT_OF_LANG
from .thanglish import build_thanglish_addendum

CONFIDENT = 0.6
ROMAN_SUPPORTED = {"ta": "Thanglish", "hi": "Hinglish", "te": "romanized Telugu", "kn": "romanized Kannada",
                   "ml": "romanized Malayalam"}
CONFUSABLE = {"hi": "Marathi", "mr": "Hindi", "bn": "Assamese", "as": "Bengali"}

_LANG_REQUEST_PATTERNS = [
    ("ta", "romanized", r"\bthanglish\b|\bin\s+tanglish\b"),
    ("hi", "romanized", r"\bhinglish\b"),
    ("ta", "native", r"\b(?:in|into|to)\s+tamil\b|\btamil\s+(?:la|lo|il|le|laa)\b|\u0ba4\u0bae\u0bbf\u0bb4\u0bbf\u0bb2\u0bcd|\u0ba4\u0bae\u0bbf\u0bb4\u0bbf\u0bb2"),
    ("hi", "native", r"\b(?:in|into|to)\s+hindi\b|\bhindi\s+(?:me|mein|mai)\b|\u0939\u093f\u0902\u0926\u0940\s*\u092e\u0947\u0902|\u0939\u093f\u0928\u094d\u0926\u0940"),
    ("te", "native", r"\b(?:in|into|to)\s+telugu\b|\btelugu\s+lo\b|\u0c24\u0c46\u0c32\u0c41\u0c17\u0c41\u0c32\u0c4b|\u0c24\u0c46\u0c32\u0c41\u0c17\u0c41"),
    ("kn", "native", r"\b(?:in|into|to)\s+kannada\b|\bkannada\s+(?:dalli|alli)\b|\u0c95\u0ca8\u0ccd\u0ca8\u0ca1\u0ca6\u0cb2\u0ccd\u0cb2\u0cbf|\u0c95\u0ca8\u0ccd\u0ca8\u0ca1"),
    ("ml", "native", r"\b(?:in|into|to)\s+malayalam\b|\bmalayalam\s+il\b|\u0d2e\u0d32\u0d2f\u0d3e\u0d33\u0d24\u0d4d\u0d24\u0d3f\u0d7d|\u0d2e\u0d32\u0d2f\u0d3e\u0d33\u0d02"),
    ("bn", "native", r"\b(?:in|into|to)\s+bengali\b|\bbangla\b|\u09ac\u09be\u0982\u09b2\u09be\u09af\u09bc|\u09ac\u09be\u0982\u09b2\u09be"),
    ("mr", "native", r"\b(?:in|into|to)\s+marathi\b|\bmarathi\s+(?:madhe|madhye)\b|\u092e\u0930\u093e\u0920\u0940\u0924|\u092e\u0930\u093e\u0920\u0940"),
    ("gu", "native", r"\b(?:in|into|to)\s+gujarati\b|\u0a97\u0ac1\u0a9c\u0ab0\u0abe\u0aa4\u0ac0\u0aae\u0abe\u0a82|\u0a97\u0ac1\u0a9c\u0ab0\u0abe\u0aa4\u0ac0"),
    ("pa", "native", r"\b(?:in|into|to)\s+punjabi\b|\u0a2a\u0a70\u0a1c\u0a3e\u0a2c\u0a40\s*\u0a35\u0a3f\u0a71\u0a1a|\u0a2a\u0a70\u0a1c\u0a3e\u0a2c\u0a40"),
    ("or", "native", r"\b(?:in|into|to)\s+odia\b|\b(?:in|into|to)\s+oriya\b|\u0b13\u0b21\u0b3c\u0b3f\u0b06\u0b30\u0b47|\u0b13\u0b21\u0b3c\u0b3f\u0b06"),
    ("as", "native", r"\b(?:in|into|to)\s+assamese\b|\u0985\u09b8\u09ae\u09c0\u09af\u09bc\u09be\u09a4|\u0985\u09b8\u09ae\u09c0\u09af\u09bc\u09be"),
    ("en", "native", r"\b(?:in|into|to)\s+english\b|\benglish\s+(?:me|mein|lo|la)\b"),
]
_LANG_REQUEST_RE = [(code, style, re.compile(pat, re.I)) for code, style, pat in _LANG_REQUEST_PATTERNS]


def requested_language(text: str) -> tuple[str, str | None] | None:
    """Detect an explicit output-language request like 'summarize in tamil' / 'தமிழில் சொல்'."""
    t = text or ""
    for code, style, rx in _LANG_REQUEST_RE:
        if rx.search(t):
            return code, style
    return None

HINGLISH_RULES = (
    "The user is writing Hindi in English letters (Hinglish). Reply in Hinglish too: Hindi words in Roman letters, "
    "casual and friendly, with English technical terms kept as they are. Never use Devanagari script. "
    "Example: User: Mujhe Python seekhni hai. Assistant: Bahut badhiya! Pehle Python install karo, phir print, "
    "variables aur loops seekho. Roz 1 ghanta practice karo."
)
GENERIC_ROMAN_RULES = (
    "The user is writing {name} in English letters. Reply in {name} using English letters only, in the same casual "
    "style, with English technical terms kept as they are. Do not use the native script. Keep sentences short."
)


@dataclass
class RoutePlan:
    target_language: str       # code
    target_label: str          # Thanglish, Tamil, English ...
    target_script: str         # Latin or a native script name
    style: str                 # native | thanglish | hinglish | romanized | english
    system_addendum: str
    reason: str
    detected: dict
    fewshot_ids: list

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("system_addendum")
        return d


def _native_rule(lang: str) -> str:
    name = LANG_NAME[lang]
    script = SCRIPT_OF_LANG[lang]
    extra = f" This is {name}, not {CONFUSABLE[lang]}." if lang in CONFUSABLE else ""
    return (f"Reply entirely in {name}, written in {script} script.{extra} "
            f"Every sentence and explanation must be in {script} script. "
            f"Keep common English technical terms (for example Python, API, laptop), code, names, and numbers in English letters when needed. "
            f"Do not reply in English or any other language.")


def _roman_rule(lang: str, user_text: str, fewshot_k: int) -> tuple[str, str, list]:
    if lang == "ta":
        from .thanglish import select_examples
        ids = [e["id"] for e in select_examples(user_text, fewshot_k)]
        return build_thanglish_addendum(user_text, fewshot_k), "thanglish", ids
    if lang == "hi":
        return HINGLISH_RULES, "hinglish", []
    name = ROMAN_SUPPORTED.get(lang, LANG_NAME.get(lang, lang)).replace("romanized ", "")
    return GENERIC_ROMAN_RULES.format(name=name), "romanized", []


def route(detection: Detection, user_text: str = "", *, prior: Detection | None = None,
          response_language: str = "auto", script_preference: str = "auto", fewshot_k: int = 6) -> RoutePlan:
    det = detection
    reason = []
    # Short or unclear message: lean on the earlier message if we have one.
    short_english = det.style == "english" and len(user_text.split()) <= 2  # 'ok', 'thanks' say nothing about language
    if (det.language == "und" or det.confidence < CONFIDENT or short_english) and prior is not None \
            and prior.language != "und":
        reason.append(f"latest message unclear ({det.label}, {det.confidence}); using earlier message")
        det = prior

    req = requested_language(user_text)
    if response_language != "auto":
        lang = response_language
        reason.append(f"fixed response language '{lang}'")
        if lang not in LANG_NAME:
            raise ValueError(f"unknown response_language '{lang}'")
        roman = script_preference == "roman" or (script_preference == "auto" and det.style == "romanized"
                                                 and det.language == lang)
    else:
        if req is not None:
            lang, req_style = req
            reason.append(f"explicit language request '{lang}'")
            if req_style == "romanized":
                roman = script_preference != "native"
            elif lang == "en":
                roman = False
            else:
                roman = script_preference == "roman"
        else:
            lang = det.language if det.language != "und" else "en"
            if det.language == "und":
                reason.append("nothing to detect; defaulting to English")
            roman = (det.style == "romanized" and script_preference != "native") or \
                    (script_preference == "roman" and det.style == "native")
            if script_preference == "native" and det.style == "romanized":
                reason.append("user prefers native script; replying in native script")
            reason.append(f"mirroring detected {det.label}")

    if lang == "en":
        add, style, ids, script = "Reply in English. Keep it clear and concise.", "english", [], "Latin"
    elif roman:
        add, style, ids = _roman_rule(lang, user_text, fewshot_k)
        script = "Latin"
    else:
        add, style, ids, script = _native_rule(lang), "native", [], SCRIPT_OF_LANG[lang]

    label = {"thanglish": "Thanglish", "hinglish": "Hinglish"}.get(style) or \
            (ROMAN_SUPPORTED.get(lang, lang) if style == "romanized" else LANG_NAME[lang])
    return RoutePlan(lang, label, script, style, add, "; ".join(reason), det.to_dict(), ids)


def compose_system_prompt(base: str, plan: RoutePlan) -> str:
    return (base.strip() + "\n\n" + plan.system_addendum).strip()
