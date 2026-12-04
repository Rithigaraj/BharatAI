"""Step 3 of the cascade: Latin-letter text -> English or romanized Indian language.

Baseline classifier = weighted word lists (strong words 1.0, weak/ambiguous words 0.4) plus spelling-variant
matching. It needs no model file and runs in microseconds. It is a BASELINE written without native-speaker data:
measure it with scripts/lid_eval.py and extend the lists from real chat samples (data/lid/ folder).
Covered: Tamil (Thanglish), Hindi (Hinglish), Telugu, Kannada, Malayalam, and English.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .normalizer import collapse_repeats, loose_key

_STRONG = {
    "ta": """naan nan enakku enaku unakku unaku ennoda unnoda avan aval avanga ivan inga anga enga enna ennada yaaru
        epdi eppadi epadi ethuku edhuku yen romba rombha konjam kanjam nalladhu illaya irukku iruku irukkum irukkudhu
        irukkum irundhu pannu pannunga panna pannalam pannanum panren pannren pannuven sollu solla sollunga solluviya
        kudu kudunga vaanga poga pogalam varum varen varamudiyadhu theriyum theriyadhu therila puriyala puriyum aagala
        aagum aachu aayiduchu venum vendam venaam machan macha thaan dhaan kathukanum kathukka padikka padichen indha
        intha andha antha ippo ippodhu appuram aprm apdi ipdi eppo naalaikku nethu inniku indru innaiku mazhai vandhu
        ponen paarunga paakalam mudiyum mudiyala mudiyadhu kedaikkum onnum ellam ellarum rendu moonu sema thambi saapadu
        saaptiya eludhi ezhuthi eludhuradhu vela velai kasu neram nenga neenga unga ungal ungaluku namma namakku
        rombave mattum vera innum pathi pathina seri saringa peiyum peiyumaa pannunga pannidu pannitten pannen
        solren sollren tharen kudukkaren theriyuma irukkaa irukka iruka sollidu sollidunga paaru nallaa nalla""".split(),
    "hi": """mujhe mujhko mera meri mere hum humein tum tumhe tumhara tumhari aap aapko aapka apna apni hai hain hoon hoga
        hogi kya kyun kyu kaise kaisa kahan kab kaun kitna kitne kitni nahi nahin nhi haan bahut bahot bohot bohat thoda
        thodi accha acha achha theek thik sahi karo karna karni karun karu karenge karte karta karti kiya kiye karein
        dena diya lena liya jao jaana jana aao aana aaya chahiye chahie chahta chahti sakta sakti sakte seekhni seekhna
        sikhna batao bataiye bolo kehna kehte matlab lekin aur mein abhi phir kuch koi sabhi yeh woh isse usse kyunki
        isliye kahin yahan wahan idhar udhar aaj parso kaam ghar dost bhai didi samajh samjhao samjha chalo bhejo
        dekho dekhna milta milega rehta rehti raha rahi rahe hota hoti hote bhi toh""".split(),
    "te": """nenu naaku naku meeru nuvvu neeku miku manaku memu enti emiti ela elaa ekkada eppudu evaru enduku entha undi
        unnayi unnadi unnaru ledu ledhu kaadu kaadhu avunu ayindi ayyindi chala chaala bagundi baagundi baaga cheyyali
        cheyali cheyyandi chesanu chestunna cheppandi cheppu cheppali telusu teliyadu kavali kaavali vachindi vastanu
        vastunna randi ippudu tarvata taruvata kani oka moodu naalugu idi ikkada akkada nerchukovali nerchukunta
        nerchukovalani ante kooda koodaa chesi cheyyadam""".split(),
    "kn": """naanu nanage nange neevu ninage nimge nimage namage avanu avalu idu adu ide ive beku beda bekagide gottu
        gottilla helu heli helbeku maadu maadi maadbeku maadlilla hegide hege yaake yenu enu yaava yelli ellide yavaga
        eega mele kelage chennagide chennagi tumba thumba swalpa andre aadre mattu athava kaliyabeku nodi bannali
        hogbeku aaguthe aagide aagilla alli anta kalibeku""".split(),
    "ml": """njan njaan enikku ente ninakku ningal ningalkku nammal ithu athu ethu enthu enthanu evide evideya aaru aaranu
        eppol engane enganeya enthinu undu ille alla aanu aano aayirunnu cheyyam cheyyanam cheyyu cheyyuka cheythu
        parayu paranju parayoo ariyam ariyilla venam venda vendaa pattum pattilla kittum vannu poyi pokam nannayi
        valare kurachu kurach pinne ippol innu nale innale athinu ithinu onnu randu moonnu padikkanam padikkan
        padikkam""".split(),
}
_WEAK = {
    "ta": "illa illai en ah nu da di la ku ala oru po vaa pa na theriyala".split(),
    "hi": "main mai ke ka ki ko se me pe ek ab ya do lo le de ka sab".split(),
    "te": "ra ee aa mari ela".split(),
    "kn": "ide illa ge alli".split(),
    "ml": "illa nalla ila pinne".split(),
}
ENGLISH_STOP = set("""the is are was were be been am a an of and to in it that you your for on with as this can or by at
    from not have has had use if when what how why will would they we i my its one more also which who where there
    here about into than then so but just like please thanks thank hello hi explain write give tell make need want
    should could does did done get got help me us our their them these those some any all each other such only very
    able over after before between during without within through again once yes no ok okay""".split())

LABEL = {"ta": "Thanglish", "hi": "Hinglish", "te": "Telugu-roman", "kn": "Kannada-roman",
         "ml": "Malayalam-roman", "en": "English"}

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _build():
    exact: dict[str, dict[str, float]] = {}
    loose: dict[str, dict[str, float]] = {}
    for table, w in ((_STRONG, 1.0), (_WEAK, 0.4)):
        for lang, words in table.items():
            for word in words:
                exact.setdefault(word, {})
                exact[word][lang] = max(exact[word].get(lang, 0), w)
                if len(word) >= 5:
                    k = loose_key(word)
                    loose.setdefault(k, {})
                    loose[k][lang] = max(loose[k].get(lang, 0), w * 0.9)
    return exact, loose


_EXACT, _LOOSE = _build()


@dataclass
class RomanResult:
    language: str            # en, ta, hi, te, kn, ml
    confidence: float
    scores: dict = field(default_factory=dict)
    low_confidence: bool = False
    matched: list = field(default_factory=list)


def score_tokens(text: str) -> tuple[dict[str, float], list[str], int]:
    toks = [collapse_repeats(t) for t in _TOKEN.findall(text.lower())]
    scores = {k: 0.0 for k in _STRONG}
    scores["en"] = 0.0
    matched: list[str] = []
    for t in toks:
        hit = _EXACT.get(t) or (_LOOSE.get(loose_key(t)) if len(t) >= 5 else None)
        if hit:
            for lang, w in hit.items():
                scores[lang] += w
            matched.append(t)
        if t in ENGLISH_STOP:
            scores["en"] += 1.0
    return scores, matched, len(toks)


def classify(text: str) -> RomanResult:
    scores, matched, n = score_tokens(text)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, bs), (_, ss) = ranked[0], ranked[1]
    if bs < 0.8:  # not enough evidence for any Indian language -> English by default
        en_conf = 0.5 + 0.5 * (1 - math.exp(-0.9 * (scores["en"] + 0.0)))
        return RomanResult("en", round(min(en_conf, 0.99), 3), scores, scores["en"] == 0, matched)
    margin = bs - ss
    if best != "en" and scores["en"] > bs:  # more English function words than Indic evidence
        best, margin = "en", scores["en"] - bs
    conf = 0.5 + 0.5 * (1 - math.exp(-0.9 * max(margin, 0)))
    return RomanResult(best, round(min(conf, 0.99), 3), scores, conf < 0.7, matched)
