"""Step 1 - verify Tanglish-Corpus-185k against its own dataset card, then clean and split it.

Run on your laptop OR Colab (needs `pip install datasets` unless you pass --data file.jsonl):
    python finetune/01_verify_dataset.py --hf vishnu-n/Tanglish-Corpus-185k
Outputs (finetune/work/):  verify_report.md, tanglish/{train,val,test}.jsonl
"""
import argparse
import collections
import random
import statistics
from pathlib import Path

from common import (EMAIL, HANDLE, MASKED, PHONE, POLITICS, TOXIC, URL, detect, norm_key, read_jsonl,
                    ta_score, tamil_share, write_jsonl)

ap = argparse.ArgumentParser()
ap.add_argument("--hf", default="vishnu-n/Tanglish-Corpus-185k")
ap.add_argument("--data", help="local JSONL (text, source) instead of downloading")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "work"))
ap.add_argument("--min-ta", type=float, default=1.0, help="min Tamil-word score (kit lexicon) to keep a sentence")
ap.add_argument("--keep-politics", action="store_true")
ap.add_argument("--n-val", type=int, default=1000)
ap.add_argument("--n-test", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

if a.data:
    rows = read_jsonl(a.data)
else:
    from datasets import load_dataset
    rows = [{"text": r["text"], "source": r["source"]} for r in load_dataset(a.hf, split="train")]

lines, n = [], len(rows)
checks = []


def check(name, claim, actual, ok):
    checks.append((name, claim, actual, "PASS" if ok else "WARN"))


# ---- claims from the dataset card -------------------------------------------------------------
toks = [len(r["text"].split()) for r in rows]
check("row count", "185,973", f"{n:,}", n == 185973)
bad_schema = sum(not isinstance(r.get("text"), str) or not isinstance(r.get("source"), str) for r in rows)
check("schema text+source (strings)", "all rows", f"{bad_schema} bad", bad_schema == 0)
tam10 = sum(tamil_share(r["text"]) > 0.10 for r in rows)
tam_any = sum(tamil_share(r["text"]) > 0 for r in rows)
check("Tamil-script rows (>10%)", "0 (Latin only)", f"{tam10} (any Tamil char: {tam_any})", tam10 == 0)
bad_len = sum(not (5 <= t <= 60) or len(r["text"]) < 15 for t, r in zip(toks, rows))
check("length gate 5-60 tokens, >=15 chars", "0 violations", f"{bad_len}", bad_len == 0)
dupes = n - len({r["text"].lower() for r in rows})
check("exact duplicates (lowercase)", "0", f"{dupes}", dupes == 0)
avg = statistics.mean(toks)
check("average tokens", "~14", f"{avg:.1f}", 12 <= avg <= 16)

kinds = collections.Counter(("youtube" if r["source"].startswith("youtube") else
                             "reddit" if r["source"].startswith("reddit") or r["source"].startswith("r/") else
                             r["source"] if r["source"] == "dravidiancodemix" else "other") for r in rows)
check("Reddit rows", "~300", f"{kinds['reddit']:,}", 100 <= kinds["reddit"] <= 600)
check("DravidianCodeMix rows (source=='dravidiancodemix')", "~32k", f"{kinds['dravidiancodemix']:,}",
      25000 <= kinds["dravidiancodemix"] <= 40000)
check("source labels outside youtube/reddit/dcm", "0", f"{kinds['other']:,}", kinds["other"] == 0)
vids = len({r["source"] for r in rows if r["source"].startswith("youtube")})

# ---- quality / safety scan --------------------------------------------------------------------
flags = collections.Counter()
labels = collections.Counter()
keep = []
for r in rows:
    t = r["text"]
    d = detect(t)
    labels[d.label] += 1
    why = []
    if URL.search(t) or EMAIL.search(t) or HANDLE.search(t) or PHONE.search(t):
        why.append("pii_or_link")
    if TOXIC.search(t) or MASKED.search(t):
        why.append("toxic")
    if not a.keep_politics and POLITICS.search(t):
        why.append("politics")
    if ta_score(t) < a.min_ta:
        why.append("weak_tamil_signal")
    for w in why:
        flags[w] += 1
    if not why:
        keep.append(r)

seen, deduped = set(), []
for r in keep:
    k = norm_key(r["text"])
    if k and k not in seen:
        seen.add(k)
        deduped.append(r)
near_dupes = len(keep) - len(deduped)

thg_share = labels["Thanglish"] / n
check("Bharat detector says Thanglish", "high (card claims every row is Tamil)", f"{100*thg_share:.1f}%", thg_share >= 0.6)
check("PII/link/handle/phone rows", "not mentioned", f"{flags['pii_or_link']:,}", flags["pii_or_link"] == 0)
check("toxic/masked-profanity rows", "not mentioned", f"{flags['toxic']:,}", flags["toxic"] / n < 0.005)
check("political rows", "not mentioned", f"{flags['politics']:,}", flags["politics"] / n < 0.02)
check("near-duplicates (after cleaning)", "not mentioned", f"{near_dupes:,}", near_dupes / max(1, len(keep)) < 0.02)

random.Random(a.seed).shuffle(deduped)
test, val, train = deduped[:a.n_test], deduped[a.n_test:a.n_test + a.n_val], deduped[a.n_test + a.n_val:]
out = Path(a.out)
write_jsonl(out / "tanglish" / "train.jsonl", train)
write_jsonl(out / "tanglish" / "val.jsonl", val)
write_jsonl(out / "tanglish" / "test.jsonl", test)

# ---- report -----------------------------------------------------------------------------------
md = ["# Tanglish-Corpus-185k verification\n", f"Rows scanned: {n:,}. Distinct YouTube video ids: {vids:,}.\n",
      "| check | card says | measured | result |", "|---|---|---|---|"]
md += [f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} |" for c in checks]
md += ["\n## Detector labels (Bharat Part 3 detector)", ""]
md += [f"- {k}: {v:,} ({100*v/n:.1f}%)" for k, v in labels.most_common()]
md += ["\n## Rows removed when cleaning (a row can hit several rules)", ""]
md += [f"- {k}: {v:,}" for k, v in flags.most_common()]
md += [f"- near-duplicates: {near_dupes:,}", f"\nKept {len(deduped):,} -> train {len(train):,} / val {len(val):,} / test {len(test):,}"]
(out).mkdir(parents=True, exist_ok=True)
(out / "verify_report.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
