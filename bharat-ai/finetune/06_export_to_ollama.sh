#!/usr/bin/env bash
# Step 6 (Colab cell, run with: !bash finetune/06_export_to_ollama.sh) - merge LoRA, convert to GGUF, quantize.
# Then download bharat-thanglish-q4_k_m.gguf + Modelfile to your Windows laptop (see README step 6).
set -euo pipefail
BASE=${BASE:-Qwen/Qwen2.5-3B-Instruct}
ADAPTER=${ADAPTER:-finetune/work/lora/adapter}
python - <<PY
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
m = AutoModelForCausalLM.from_pretrained("$BASE", torch_dtype=torch.float16, device_map="cpu")
m = PeftModel.from_pretrained(m, "$ADAPTER").merge_and_unload()
m.save_pretrained("merged"); AutoTokenizer.from_pretrained("$BASE").save_pretrained("merged")
PY
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install -q -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python llama.cpp/convert_hf_to_gguf.py merged --outfile bharat-thanglish-f16.gguf --outtype f16
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF >/dev/null
cmake --build llama.cpp/build --target llama-quantize -j 4
llama.cpp/build/bin/llama-quantize bharat-thanglish-f16.gguf bharat-thanglish-q4_k_m.gguf Q4_K_M
cat > Modelfile <<'MF'
FROM ./bharat-thanglish-q4_k_m.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER num_ctx 6144
PARAMETER temperature 0.3
MF
ls -lh bharat-thanglish-q4_k_m.gguf Modelfile
