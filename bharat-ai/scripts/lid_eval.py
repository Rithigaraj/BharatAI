r"""Measure language identification and write eval/reports/lid_<date>.md (+ lid_latest.json).

  python scripts\lid_eval.py                       # seed set + the 60 Part 2 prompts
  python scripts\lid_eval.py --tsv data\lid\ta.tsv data\lid\mr.tsv   # add native-speaker files (label<TAB>text)

Groups and thresholds come from the plan: native-script 98%, shared-script 95%.
Romanized has no plan threshold; it is reported so you can see weak spots.
"""
import argparse, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.lang.detect import detect  # noqa: E402
from app.lang.shared_script import fasttext_available  # noqa: E402

SHARED = {"Hindi", "Marathi", "Bengali", "Assamese"}
ROMAN = {"Thanglish", "Hinglish", "Telugu-roman", "Kannada-roman", "Malayalam-roman"}
NATIVE_UNIQUE = {"Tamil", "Telugu", "Kannada", "Malayalam", "Gujarati", "Punjabi", "Odia"}


def load(paths, include_prompts):
    rows = []
    for p in paths:
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.startswith("#") and "\t" in ln:
                lab, txt = ln.split("\t", 1)
                rows.append((lab.strip(), txt.strip(), Path(p).name))
    if include_prompts:
        for d in json.loads((ROOT / "eval/datasets/prompts_60.json").read_text(encoding="utf-8")):
            rows.append((d["lang"], d["prompt"], "prompts_60"))
    return rows


def group(label):
    return "shared-script" if label in SHARED else "romanized" if label in ROMAN else \
        "native-script" if label in NATIVE_UNIQUE else "english"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", nargs="*", default=[str(ROOT / "eval/datasets/lid_seed.tsv")])
    ap.add_argument("--no-prompts", action="store_true")
    a = ap.parse_args()
    rows = load(a.tsv, not a.no_prompts)
    per, grp, errs = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), []
    conf = Counter()
    for lab, txt, src in rows:
        got = detect(txt).label
        ok = got == lab
        per[lab][0] += ok; per[lab][1] += 1
        g = group(lab); grp[g][0] += ok; grp[g][1] += 1
        if not ok:
            errs.append((lab, got, txt, src)); conf[(lab, got)] += 1
    # unique-script and shared-script both count towards "native-script LID" in the plan
    nat_ok = grp["native-script"][0] + grp["shared-script"][0]
    nat_n = grp["native-script"][1] + grp["shared-script"][1]
    pct = lambda ok, n: round(100 * ok / n, 1) if n else None
    summary = {
        "date": time.strftime("%Y-%m-%d %H:%M"), "n": len(rows), "fasttext_used": fasttext_available(),
        "native_script_lid_pct": pct(nat_ok, nat_n),
        "shared_script_pct": pct(*grp["shared-script"]), "romanized_pct": pct(*grp["romanized"]),
        "english_pct": pct(*grp["english"]),
        "per_language": {k: {"pct": pct(*v), "n": v[1]} for k, v in sorted(per.items())},
        "pass_native_98": (pct(nat_ok, nat_n) or 0) >= 98, "pass_shared_95": (pct(*grp["shared-script"]) or 0) >= 95,
    }
    small = [k for k, v in per.items() if v[1] < 30]
    md = [f"# LID report {summary['date']}", "", f"Samples: {len(rows)}. fastText used: {summary['fasttext_used']}", "",
          "| Group | Accuracy | Plan threshold | Pass |", "|---|---|---|---|",
          f"| Native-script LID | {summary['native_script_lid_pct']}% | 98% | {summary['pass_native_98']} |",
          f"| Shared-script (hi/mr/bn/as) | {summary['shared_script_pct']}% | 95% | {summary['pass_shared_95']} |",
          f"| Romanized | {summary['romanized_pct']}% | none | - |", f"| English | {summary['english_pct']}% | none | - |",
          "", "## Per language", "", "| Language | Accuracy | n |", "|---|---|---|"]
    md += [f"| {k} | {v['pct']}% | {v['n']} |" for k, v in summary["per_language"].items()]
    md += ["", f"**Caution:** {len(small)} languages have fewer than 30 samples; a pass here is NOT proof. "
               "Add native-speaker sentences (about 100 per language) with --tsv.", "", "## Errors", ""]
    md += [f"- expected {l}, got {g}: {t[:80]} ({s})" for l, g, t, s in errs] or ["- none"]
    out = ROOT / "eval/reports"; out.mkdir(exist_ok=True)
    (out / f"lid_{time.strftime('%Y%m%d_%H%M')}.md").write_text("\n".join(md), encoding="utf-8")
    (out / "lid_latest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
