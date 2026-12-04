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

from dataclasses import asdict, dataclass

from .detect import Detection
from .scripts import LANG_NAME, SCRIPT_OF_LANG
from .thanglish import build_thanglish_addendum

CONFIDENT = 0.6
ROMAN_SUPPORTED = {"ta": "Thanglish", "hi": "Hinglish", "te": "romanized Telugu", "kn": "romanized Kannada",
                   "ml": "romanized Malayalam"}
CONFUSABLE = {"hi": "Marathi", "mr": "Hindi", "bn": "Assamese", "as": "Bengali"}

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
    return (f"Reply in {name}, written in {script} script.{extra} Keep common English technical terms "
            f"(for example Python, API, laptop) in English letters. Do not switch to another language.")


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

    if response_language != "auto":
        lang = response_language
        reason.append(f"fixed response language '{lang}'")
        if lang not in LANG_NAME:
            raise ValueError(f"unknown response_language '{lang}'")
        roman = script_preference == "roman" or (script_preference == "auto" and det.style == "romanized"
                                                 and det.language == lang)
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
