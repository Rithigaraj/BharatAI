"""Step 4 - QLoRA fine-tune (Colab/Kaggle T4 is enough for a 3B model; your laptop has no NVIDIA GPU).

    python finetune/04_train_lora.py --base Qwen/Qwen2.5-3B-Instruct
Loss is computed on the assistant reply only. Plain transformers+peft (no TRL) so it survives library updates.
"""
import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct", help="must match the family you will run in Ollama")
ap.add_argument("--train", default=str(HERE / "work/sft/train.jsonl"))
ap.add_argument("--val", default=str(HERE / "work/sft/val.jsonl"))
ap.add_argument("--out", default=str(HERE / "work/lora"))
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--bsz", type=int, default=4)
ap.add_argument("--ga", type=int, default=4)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
model = AutoModelForCausalLM.from_pretrained(
    a.base, device_map="auto", torch_dtype=torch.bfloat16 if bf16 else torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16))
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(
    r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()


def encode(ex):
    msgs = ex["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:a.max_len]
    labels = ([-100] * len(p_ids) + f_ids[len(p_ids):])[:len(f_ids)]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


ds = load_dataset("json", data_files={"train": a.train, "val": a.val})
ds = ds.map(encode, remove_columns=ds["train"].column_names)
ds = ds.filter(lambda e: any(l != -100 for l in e["labels"]))      # drop rows where truncation cut off the reply

Trainer(
    model=model, train_dataset=ds["train"], eval_dataset=ds["val"],
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    args=TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.bsz, per_device_eval_batch_size=a.bsz,
        gradient_accumulation_steps=a.ga, num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_ratio=0.03, logging_steps=20, eval_strategy="steps", eval_steps=200, save_steps=200,
        save_total_limit=2, bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit", gradient_checkpointing=True,
        report_to="none", seed=42),
).train()
model.save_pretrained(f"{a.out}/adapter")
tok.save_pretrained(f"{a.out}/adapter")
print("adapter saved ->", f"{a.out}/adapter")
