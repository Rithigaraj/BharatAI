# Bharat AI - Tanglish fine-tune kit (romanized Tamil + English)

Goal: a Qwen2.5-3B (your current `settings.json` model) that answers in natural Thanglish WITHOUT the ~1,500-token
few-shot addendum, so it is faster on your CPU-only laptop. Fine-tune only if `05_eval.py` says it beats today's setup.

Your laptop has no NVIDIA GPU. Steps 1-6 run on a free Colab/Kaggle T4 (GPU runtime). Only step 7 runs on Windows.

## Colab setup (first cell)
    !pip install -q datasets transformers peft accelerate bitsandbytes
    # upload and unzip Bharat_AI_Complete_Kit.zip (with this finetune/ folder), then:
    %cd bharat-ai

## Steps
1. Verify + clean + split the corpus (CPU, ~2 min)
       !python finetune/01_verify_dataset.py --hf vishnu-n/Tanglish-Corpus-185k
   Read finetune/work/verify_report.md. WARN rows are findings, not crashes.
2. Teacher pairs (GPU, ~30-60 min total; resumable)
       !python finetune/02_teacher_generate.py --task gloss --n 4000
       !python finetune/02_teacher_generate.py --task chat  --n 4000
3. Build the SFT set + native-speaker sheet
       !python finetune/03_build_sft.py
   Give finetune/work/sft/review_sample.csv to a Tamil speaker. Train only if mean natural >= 4 and >= 90% meaning_correct.
   If it fails, fix the data (filters in common.py / teacher choice), do not train.
4. Train (GPU, ~1 h on T4)
       !python finetune/04_train_lora.py
5. Benchmark vs today's prompt-only setup
       !python finetune/05_eval.py
   Read finetune/work/eval_report.md side-by-side replies yourself.
6. Export (only if step 5 passes)
       !bash finetune/06_export_to_ollama.sh
   Download bharat-thanglish-q4_k_m.gguf and Modelfile.
7. Windows
       ollama create bharat-thanglish -f Modelfile
       python scripts\thanglish_gate.py        # backend running; set "model": "bharat-thanglish", "fewshot_k": 0 in a test copy of settings.json
   Keep the base model for every other language. Run scripts\benchmark.py and lid_eval.py before changing the default.

## Using a different base model
Change `--base` in 04/05 and BASE in 06. The Modelfile TEMPLATE in 06 is Qwen-format; for Gemma/other families copy the
template from `ollama show <model> --modelfile`.

## Known limits
- Teacher quality caps the chat replies. Surface checks (script, detector, tech terms) cannot judge fluency. Human review is the real gate.
- en2tg targets are real human comments (authentic but typo-heavy, social-media register). tg2en targets are synthetic.
- The corpus is cleaned of toxic, political, PII rows by blunt keyword filters: read the removed counts in the report.
