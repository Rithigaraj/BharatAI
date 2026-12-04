"""Text processing shared by ingestion and search: tokenizer, sentence splitter, keyword-index terms.

Why custom code: Python's \\w and most tokenizers treat Indic vowel signs (combining marks) as word breaks, which
shreds Tamil/Hindi words. Here a word is any run of letters, combining marks, digits and ZWJ/ZWNJ.
Index terms are hashed to short ASCII strings before they go into SQLite FTS5, so the keyword index does not
depend on how any SQLite version tokenizes Unicode.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

_ZW = {"\u200c", "\u200d", "\u200b", "\u2060"}
_DIGIT_STARTS = [0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66]
_DIGITS = {s + i: str(i) for s in _DIGIT_STARTS for i in range(10)}

STOP_EN = set("""the is are was were be been am a an of and to in it that you your for on with as this can or by at from
    not have has had if when what how why will would they we i my its one which who where there here about into than
    then so but do does did me us our their them these those some any all each other such only very""".split())
STOP_INDIC = set("""இது அது என்ன எது ஒரு மற்றும் என்று இந்த அந்த உள்ள ஆகும் என்பது இல்லை
    है हैं का की के में और को से पर यह वह एक क्या कि था थी थे हो
    आहे आणि या ते हे एक त्या
    ఉంది ఈ ఆ మరియు ఒక ಇದು ಅದು ಮತ್ತು ಒಂದು ഇത് അത് ഒരു ആണ് ഉണ്ട്
    এই সেই এবং একটি আছে""".split())


def normalize_token_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    return "".join(_DIGITS.get(ord(c), c) for c in t)


def is_word_char(ch: str) -> bool:
    return ch in _ZW or unicodedata.category(ch)[0] in "LMN"


def words(text: str) -> list[str]:
    """Splits into words; keeps combining marks; drops ZWJ/ZWNJ; lowercases."""
    out, cur = [], []
    for ch in normalize_token_text(text):
        if is_word_char(ch):
            if ch not in _ZW:
                cur.append(ch)
        elif cur:
            out.append("".join(cur).lower())
            cur = []
    if cur:
        out.append("".join(cur).lower())
    return out


def _is_indic(w: str) -> bool:
    return any(0x0900 <= ord(c) <= 0x0DFF for c in w)


def _stem_latin(w: str) -> str:
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 4 and w.endswith("es"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def terms(text: str, *, query: bool = False) -> list[str]:
    """Index terms for a text. Indic words also get prefix 'stems' (Tamil/Hindi add many suffixes), tagged so they
    never collide with whole words. For queries, stop words are dropped."""
    out: list[str] = []
    for w in words(text):
        indic = _is_indic(w)
        if query and (len(w) < 2 or (w in STOP_EN if not indic else w in STOP_INDIC)):
            continue
        if indic:
            out.append(w)
            if len(w) >= 6:
                out.append("~4:" + w[:4])
            if len(w) >= 8:
                out.append("~6:" + w[:6])
        else:
            out.append(_stem_latin(w))
    return out


def term_hash(term: str) -> str:
    return "t" + hashlib.blake2b(term.encode("utf-8"), digest_size=6).hexdigest()


def fts_body(text: str) -> str:
    return " ".join(term_hash(t) for t in terms(text))


def fts_query(text: str, max_terms: int = 48) -> str:
    seen, parts = set(), []
    for t in terms(text, query=True):
        h = term_hash(t)
        if h not in seen:
            seen.add(h)
            parts.append(h)
        if len(parts) >= max_terms:
            break
    return " OR ".join(parts)


_SENT_END = re.compile(r"(?<=[.!?।॥?])[\"')\]]*\s+|\n{2,}|\n(?=[-•*●▪]\s)|\n(?=\d{1,2}[.)]\s)")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_END.split(text or "") if p and p.strip()]
    return [re.sub(r"\s*\n\s*", " ", p) for p in parts]


def split_long(sentence: str, max_chars: int) -> list[str]:
    """Splits an over-long 'sentence' (a table row dump, an OCR run-on) at spaces."""
    if len(sentence) <= max_chars:
        return [sentence]
    out, cur = [], ""
    for w in sentence.split(" "):
        if cur and len(cur) + 1 + len(w) > max_chars:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        out.append(cur)
    return out
