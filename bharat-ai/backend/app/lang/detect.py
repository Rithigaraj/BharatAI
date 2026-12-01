"""Detection cascade: Unicode script -> shared-script resolver -> romanized classifier."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import romanized, scripts, shared_script
from .normalizer import normalize_for_detection

NATIVE_MIN_SHARE = 0.5      # native letters must be at least half of all letters to call the text "native script"
MIXED_MIN_SHARE = 0.15      # a second script above this share marks the text as code-mixed


@dataclass
class Detection:
    language: str               # ISO-like code: ta, hi, ... en; "und" = nothing to detect
    label: str                  # human label: Tamil, Thanglish, Hinglish, English ...
    script: str | None          # Tamil, Devanagari, Latin ...
    style: str                  # native | romanized | english | unknown
    confidence: float
    low_confidence: bool = False
    code_mixed: bool = False
    method: str = ""
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _label(lang: str, style: str) -> str:
    if style == "romanized":
        return romanized.LABEL.get(lang, lang + "-roman")
    return scripts.LANG_NAME.get(lang, lang)


def detect(text: str) -> Detection:
    clean = normalize_for_detection(text)
    sr = scripts.analyse(clean)
    if sr.script is None:
        return Detection("und", "Undetermined", None, "unknown", 0.0, True, method="no-letters")

    # 1) native script dominates
    if sr.native_share >= NATIVE_MIN_SHARE:
        native = {k: v for k, v in sr.counts.items() if k != "Latin"}
        script = max(native, key=native.get)
        mixed = sr.latin_share >= MIXED_MIN_SHARE or (len(native) > 1)
        if script in scripts.UNIQUE_SCRIPT_LANG:
            lang = scripts.UNIQUE_SCRIPT_LANG[script]
            conf = round(min(0.99, 0.9 + 0.09 * sr.native_share), 3)
            return Detection(lang, _label(lang, "native"), script, "native", conf, False, mixed, "script",
                             {"native_share": round(sr.native_share, 3)})
        a, b = scripts.SHARED_SCRIPT[script]
        r = shared_script.disambiguate(clean, a, b)
        return Detection(r.language, _label(r.language, "native"), script, "native", r.confidence,
                         r.low_confidence, mixed, "script+" + r.method, r.evidence)

    # 2) Latin letters dominate
    rr = romanized.classify(clean)
    mixed = sr.native_share >= MIXED_MIN_SHARE
    if rr.language == "en":
        return Detection("en", "English", "Latin", "english", rr.confidence, rr.low_confidence, mixed,
                         "romanized-classifier", {"scores": rr.scores})
    return Detection(rr.language, _label(rr.language, "romanized"), "Latin", "romanized", rr.confidence,
                     rr.low_confidence, mixed or rr.scores.get("en", 0) >= 2, "romanized-classifier",
                     {"scores": rr.scores, "matched": rr.matched})
