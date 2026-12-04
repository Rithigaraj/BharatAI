"""Step 2 - build the missing half of the training pairs with a bigger open model (build-time only, Colab GPU).

The corpus has real Tanglish but NO pairs. Two tasks create them:
  gloss : Tanglish sentence -> plain English meaning. Later used BACKWARDS (English -> real human Tanglish), so the
          training TARGET is authentic text and only the input is synthetic (back-translation).
  chat  : Tanglish message -> Tanglish reply, generated with Bharat AI's own runtime prompt (rules + few-shot).
          Replies are kept only if they pass the same checks as scripts/thanglish_gate.py (rejection sampling).
Resumable: re-run the same command after a Colab disconnect and it continues where it stopped.

    python finetune/02_teacher_generate.py --task gloss  --n 4000
    python finetune/02_teacher_generate.py --task chat   --n 4000
    python finetune/02_teacher_generate.py --task detect --n 2000
"""
import argparse
import json
import random
import re
from pathlib import Path

from common import (BASE_SYSTEM, REQUEST_HINT, TAMIL_CHAR, TECH_TERMS, TOXIC, build_thanglish_addendum, detect,
                    is_thanglish, latin_share, read_jsonl, ta_score)

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["gloss", "chat", "detect"], required=True)
ap.add_argument("--n", type=int, default=4000, help="prompts to try (not all survive the filters)")
ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct", help="any chat model that fits a 15 GB GPU in 4-bit")
ap.add_argument("--train", default=str(HERE / "work/tanglish/train.jsonl"))
ap.add_argument("--out", default=None)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
out_path = Path(a.out or HERE / f"work/{a.task}.jsonl")
out_path.parent.mkdir(parents=True, exist_ok=True)

rows = read_jsonl(a.train)
random.Random(a.seed).shuffle(rows)
if a.task == "chat":                       # prefer sentences that read like a request/question to an assistant
    rows = [r for r in rows if REQUEST_HINT.search(r["text"]) and 4 <= len(r["text"].split()) <= 30]
rows = rows[:a.n]
done = set()
if out_path.exists():
    done = {json.loads(l)["prompt"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [r["text"] for r in rows if r["text"] not in done]
print(f"{len(todo)} prompts to run ({len(done)} already done)")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

tok = AutoTokenizer.from_pretrained(a.teacher, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    a.teacher, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16))

GLOSS_SYS = ("You translate Tanglish (Tamil written in English letters, mixed with English) into plain, natural "
             "English. Output ONLY the English translation, one sentence or two, no notes, no Tamil words.")
DETECT_SYS = ("You detect the language (Tamil, Hindi, Marathi, Telugu, Kannada, Malayalam, Bengali, Assamese, Gujarati, "
              "Punjabi, Odia, English, Thanglish, or Hinglish) and any Tamil words written in English (Roman) letters. "
              "Output ONLY valid JSON: "
              '{"language": "Thanglish", "script": "Latin", "is_thanglish": true, "tamil_words": ["word1", "word2"], "english_meaning": "..."}. '
              "Include only romanized Tamil words (lowercase, in order of appearance), not standard English words.")


def generate(batch_msgs, max_new):
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_msgs]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        o = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.5, top_p=0.9,
                           pad_token_id=tok.pad_token_id)
    return [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in o]


def ok_gloss(src, en):
    return (3 <= len(en.split()) <= 60 and not TAMIL_CHAR.search(en) and detect(en).language == "en"
            and not TOXIC.search(en) and len(en.split()) <= 3 * len(src.split()) + 5)


def ok_chat(q, reply):
    if not (20 <= len(reply) <= 700) or TAMIL_CHAR.search(reply) or latin_share(reply) < 0.95:
        return False
    if not is_thanglish(reply) or TOXIC.search(reply) or re.search(r"\b(as an ai|language model)\b", reply, re.I):
        return False
    need = [t for t in TECH_TERMS if re.search(rf"\b{re.escape(t)}\b", q.lower())]
    return all(t in reply.lower() for t in need)


def parse_detect(src, raw):
    """Validate and normalize teacher JSON for Tamil-words-in-English detection."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    m = re.search(r"\{.*\}", cleaned, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    words = obj.get("tamil_words")
    meaning = obj.get("english_meaning")
    is_thg = obj.get("is_thanglish", obj.get("has_tamil"))
    if is_thg is not True or not isinstance(words, list) or not isinstance(meaning, str):
        return None
    src_tokens = set(re.findall(r"[a-z]+", src.lower()))
    clean_words = [str(w).strip().lower() for w in words if isinstance(w, str) and str(w).strip().lower() in src_tokens]
    if not clean_words or ta_score(" ".join(clean_words)) < 1.0:
        return None
    meaning = meaning.strip()
    if len(meaning.split()) < 2 or TAMIL_CHAR.search(meaning) or TOXIC.search(meaning):
        return None
    return json.dumps({
        "language": "Thanglish",
        "script": "Latin",
        "is_thanglish": True,
        "tamil_words": clean_words,
        "english_meaning": meaning,
    }, ensure_ascii=False)


kept = tried = 0
with open(out_path, "a", encoding="utf-8") as f:
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        if a.task == "gloss":
            msgs = [[{"role": "system", "content": GLOSS_SYS}, {"role": "user", "content": q}] for q in chunk]
            outs = generate(msgs, 96)
            good = [(q, o) for q, o in zip(chunk, outs) if ok_gloss(q, o)]
        elif a.task == "detect":
            msgs = [[{"role": "system", "content": DETECT_SYS}, {"role": "user", "content": q}] for q in chunk]
            outs = generate(msgs, 160)
            parsed = [(q, parse_detect(q, o)) for q, o in zip(chunk, outs)]
            good = [(q, o) for q, o in parsed if o is not None]
        else:
            msgs = [[{"role": "system", "content": BASE_SYSTEM + "\n\n" + build_thanglish_addendum(q, 6)},
                     {"role": "user", "content": q}] for q in chunk]
            outs = generate(msgs, 220)
            good = [(q, o) for q, o in zip(chunk, outs) if ok_chat(q, o)]
        for q, o in good:
            f.write(json.dumps({"prompt": q, "response": o}, ensure_ascii=False) + "\n")
        f.flush()
        kept += len(good)
        tried += len(chunk)
        print(f"{tried}/{len(todo)} tried, {kept} kept ({100*kept/tried:.0f}%)")
print("done ->", out_path)
