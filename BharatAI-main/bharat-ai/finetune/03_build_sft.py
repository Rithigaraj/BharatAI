"""Step 3 - assemble the chat-format SFT set + a CSV for a native Tamil speaker to rate BEFORE you train.

Mix (all tasks use the short runtime system prompt, so the model learns the Thanglish behaviour WITHOUT the
~1,500-token few-shot addendum - that is the CPU-speed win):
  en2tg  English -> real human Tanglish (target = authentic corpus text)
  tg2en  Tanglish -> English meaning (understanding; capped, target is synthetic)
  chat   Tanglish question -> Thanglish answer (teacher output that passed the gate checks)
  detect Detect Tamil words written in English letters inside Tanglish/English text (+ English negatives)
  gold   the 30 hand-written examples from thanglish_pack.json
"""
import argparse
import csv
import json
import random
from pathlib import Path

from common import BASE_SYSTEM, PACK, ROOT, read_jsonl, romanized, write_jsonl

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--gloss", default=str(HERE / "work/gloss.jsonl"))
ap.add_argument("--chat", default=str(HERE / "work/chat.jsonl"))
ap.add_argument("--detect", default=str(HERE / "work/detect.jsonl"))
ap.add_argument("--lid", default=str(ROOT / "eval/datasets/lid_seed.tsv"))
ap.add_argument("--out", default=str(HERE / "work/sft"))
ap.add_argument("--en2tg", type=int, default=3000)
ap.add_argument("--tg2en", type=int, default=1000)
ap.add_argument("--chat-n", type=int, default=3000)
ap.add_argument("--detect-n", type=int, default=1500)
ap.add_argument("--lid-repeat", type=int, default=5, help="upsample lid_seed rows so all 14 languages stay balanced")
ap.add_argument("--val-frac", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args()
rng = random.Random(a.seed)

EN2TG = ["Say this in Tanglish: {x}", "Write this the way a Tamil person would text it, in English letters: {x}",
         "Tanglish la sollu: {x}", "Rewrite in Tanglish (Tamil in Roman letters, keep English words natural): {x}",
         "Convert to Tanglish, casual WhatsApp style: {x}", "Indha sentence-a Tanglish la maathu: {x}"]
TG2EN = ["What does this mean in English? {x}", "Translate to English: {x}", "Idhu enna artham? English la sollu: {x}",
         "Explain this Tanglish sentence in simple English: {x}"]
DETECT = ["Detect the language and any Tamil words written in English letters: {x}",
          "Identify the language (among the 14 Indian/English languages or Thanglish) for: {x}",
          "Which language is this text, and does it contain Thanglish? {x}"]
SCRIPT_BY_LABEL = {
    "Tamil": "Tamil", "Hindi": "Devanagari", "Marathi": "Devanagari", "Telugu": "Telugu",
    "Kannada": "Kannada", "Malayalam": "Malayalam", "Bengali": "Bengali", "Assamese": "Bengali",
    "Gujarati": "Gujarati", "Punjabi": "Gurmukhi", "Odia": "Odia", "English": "Latin",
    "Thanglish": "Latin", "Hinglish": "Latin", "Telugu-roman": "Latin",
    "Kannada-roman": "Latin", "Malayalam-roman": "Latin",
}


def ex(task, user, assistant):
    return {"task": task, "messages": [{"role": "system", "content": BASE_SYSTEM},
                                       {"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


gloss = read_jsonl(a.gloss) if Path(a.gloss).exists() else []
chat = read_jsonl(a.chat) if Path(a.chat).exists() else []
det = read_jsonl(a.detect) if Path(a.detect).exists() else []
rng.shuffle(gloss)
rng.shuffle(chat)
rng.shuffle(det)
data = []
for r in gloss[:a.en2tg]:                       # prompt = Tanglish original, response = English gloss
    data.append(ex("en2tg", rng.choice(EN2TG).format(x=r["response"]), r["prompt"]))
for r in gloss[a.en2tg:a.en2tg + a.tg2en]:
    data.append(ex("tg2en", rng.choice(TG2EN).format(x=r["prompt"]), r["response"]))
for r in chat[:a.chat_n]:
    data.append(ex("chat", r["prompt"], r["response"]))
for r in det[:a.detect_n]:
    data.append(ex("detect", rng.choice(DETECT).format(x=r["prompt"]), r["response"]))
if det:
    neg_n = min(len(gloss), max(1, a.detect_n // 4))
    for r in gloss[:neg_n]:                     # pure-English negative examples so the detector does not over-trigger
        neg = json.dumps({"language": "English", "script": "Latin", "is_thanglish": False,
                          "tamil_words": [], "english_meaning": r["response"]}, ensure_ascii=False)
        data.append(ex("detect_neg", rng.choice(DETECT).format(x=r["response"]), neg))
if Path(a.lid).exists():                        # 14-language + Thanglish detection examples from lid_seed.tsv
    lid_lines = [l for l in Path(a.lid).read_text(encoding="utf-8").splitlines() if "\t" in l]
    for _ in range(a.lid_repeat):
        for line in lid_lines:
            label, text = line.split("\t", 1)
            is_thg = label == "Thanglish"
            tw = romanized.score_tokens(text)[1] if is_thg else []
            ans = json.dumps({"language": label, "script": SCRIPT_BY_LABEL.get(label, "Latin"),
                              "is_thanglish": is_thg, "tamil_words": tw}, ensure_ascii=False)
            data.append(ex("lid", rng.choice(DETECT).format(x=text), ans))
for _ in range(1):
    for g in PACK["examples"]:
        data.append(ex("gold", g["user"], g["assistant"]))

seen, uniq = set(), []
for d in data:
    k = (d["messages"][1]["content"], d["messages"][2]["content"])
    if k not in seen:
        seen.add(k)
        uniq.append(d)
rng.shuffle(uniq)
n_val = max(1, int(len(uniq) * a.val_frac))
out = Path(a.out)
write_jsonl(out / "val.jsonl", [{"messages": d["messages"]} for d in uniq[:n_val]])
write_jsonl(out / "train.jsonl", [{"messages": d["messages"]} for d in uniq[n_val:]])

with open(out / "review_sample.csv", "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: opens cleanly in Excel
    w = csv.writer(f)
    w.writerow(["task", "user", "assistant", "natural_1to5", "meaning_correct_yn", "comment"])
    for d in rng.sample(uniq, min(200, len(uniq))):
        w.writerow([d["task"], d["messages"][1]["content"], d["messages"][2]["content"], "", "", ""])

by = {}
for d in uniq:
    by[d["task"]] = by.get(d["task"], 0) + 1
print("examples by task:", by, "| train", len(uniq) - n_val, "| val", n_val)
print("NEXT: give review_sample.csv to a Tamil speaker. Train only if mean natural >= 4 and >= 90% meaning_correct.")
