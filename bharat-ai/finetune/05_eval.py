"""Step 5 - does the fine-tune beat what Bharat AI does today? (Your rule: tune only if benchmarks justify it.)

Same held-out prompts, two setups:
  BASE  = base model + FULL runtime prompt (system prompt + Thanglish rules + few-shot addendum)   <- today
  TUNED = base + LoRA adapter + SHORT system prompt only
Reports: gate pass-rates (same checks as scripts/thanglish_gate.py), average prompt tokens, held-out perplexity on
real Tanglish (test.jsonl), and side-by-side replies for a human to read. Numbers do not replace a Tamil speaker.

    python finetune/05_eval.py --base Qwen/Qwen2.5-3B-Instruct --adapter finetune/work/lora/adapter
"""
import argparse
import math
import random
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import (BASE_SYSTEM, REQUEST_HINT, TAMIL_CHAR, TECH_TERMS, TOXIC, build_thanglish_addendum, is_thanglish,
                    latin_share, read_jsonl)

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--adapter", default=str(HERE / "work/lora/adapter"))
ap.add_argument("--test", default=str(HERE / "work/tanglish/test.jsonl"))
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--ppl-n", type=int, default=300)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.base, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    a.base, device_map="auto", torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16))
model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

test = read_jsonl(a.test)
rng = random.Random(3)
prompts = ["Enakku Python kathukanum.", "Indha code work aagala."]
pool = [r["text"] for r in test if REQUEST_HINT.search(r["text"]) and 4 <= len(r["text"].split()) <= 25
        and not TOXIC.search(r["text"])]
rng.shuffle(pool)
prompts += pool[:a.n]


def chat_text(system, user):
    return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)


def run(system_fn):
    texts = [chat_text(system_fn(p), p) for p in prompts]
    ptoks = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts) / len(texts)
    outs = []
    for i in range(0, len(texts), a.batch):
        enc = tok(texts[i:i + a.batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in o]
    return outs, ptoks


def score(p, r):
    need = [t for t in TECH_TERMS if re.search(rf"\b{re.escape(t)}\b", p.lower())]
    c = {"no Tamil script": not TAMIL_CHAR.search(r), "mostly Roman letters": latin_share(r) >= 0.95,
         "reads as Thanglish": is_thanglish(r), "keeps English tech term": all(t in r.lower() for t in need),
         "sane length": 20 <= len(r) <= 900}
    c["ALL"] = all(c.values())
    return c


def ppl(sentences):
    nll = cnt = 0
    for s in sentences:
        ids = tok(s, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        if ids.shape[1] < 2:
            continue
        with torch.no_grad():
            loss = model(input_ids=ids, labels=ids).loss.item()
        nll += loss * (ids.shape[1] - 1)
        cnt += ids.shape[1] - 1
    return math.exp(nll / cnt)


with model.disable_adapter():
    base_out, base_pt = run(lambda p: BASE_SYSTEM + "\n\n" + build_thanglish_addendum(p, 6))
    base_ppl = ppl([r["text"] for r in test[:a.ppl_n]])
tuned_out, tuned_pt = run(lambda p: BASE_SYSTEM)
tuned_ppl = ppl([r["text"] for r in test[:a.ppl_n]])

sb, st = [score(p, r) for p, r in zip(prompts, base_out)], [score(p, r) for p, r in zip(prompts, tuned_out)]
keys = list(sb[0].keys())
pct = lambda rows, k: 100 * sum(x[k] for x in rows) / len(rows)
md = [f"# Thanglish fine-tune evaluation ({len(prompts)} held-out prompts)\n",
      "| metric | BASE + full prompt (today) | TUNED + short prompt |", "|---|---|---|"]
md += [f"| {k} | {pct(sb, k):.0f}% | {pct(st, k):.0f}% |" for k in keys]
md += [f"| avg prompt tokens | {base_pt:.0f} | {tuned_pt:.0f} |",
       f"| held-out Tanglish perplexity (lower = better) | {base_ppl:.1f} | {tuned_ppl:.1f} |"]
better = pct(st, "ALL") >= pct(sb, "ALL") - 2 and tuned_pt < 0.5 * base_pt and tuned_ppl < base_ppl
md += [f"\nAutomatic verdict: {'tuned model justified' if better else 'NOT justified yet'} "
       "(needs ALL-pass >= base-2 points, <50% of the prompt tokens, lower perplexity). A Tamil speaker must still read the replies.\n",
       "## Side by side (read these)\n"]
for p, b, t in list(zip(prompts, base_out, tuned_out))[:15]:
    md += [f"**User:** {p}\n\n- BASE: {b}\n- TUNED: {t}\n"]
(HERE / "work").mkdir(exist_ok=True)
(HERE / "work/eval_report.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
