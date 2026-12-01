"""Bharat AI - Phase 0 benchmark.

Measures, per model and per prompt: time to first token, generation speed,
prompt-processing speed, tokens per character (tokenizer efficiency) and peak RAM.
Writes a CSV you can open in Excel and fill in the human rating columns.

Usage (from the project root, venv active):
  python scripts\\benchmark.py --models gemma4:e4b qwen3.5:4b gemma3:4b
  python scripts\\benchmark.py --models gemma4:e2b --runs 3 --num_ctx 4096
Embedding models are not benchmarked here (Part 2 of the plan covers retrieval).
"""
import argparse
import csv
import json
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil
import requests

HOST = "http://127.0.0.1:11434"


def ollama_rss_gb() -> float:
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (p.info["name"] or "").lower()
            if name.startswith("ollama"):
                total += p.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 1024**3


class PeakRam(threading.Thread):
    """Samples Ollama process memory and total system memory while a prompt runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.ollama_peak = 0.0
        self.system_peak = 0.0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            self.ollama_peak = max(self.ollama_peak, ollama_rss_gb())
            self.system_peak = max(self.system_peak, psutil.virtual_memory().used / 1024**3)
            time.sleep(0.25)

    def stop(self):
        self._stop_evt.set()
        self.join()
        return self.ollama_peak, self.system_peak


def chat(model, prompt, num_ctx, num_predict):
    """Streams one answer. Returns (text, ttft_seconds, final_chunk)."""
    body = {
        "model": model,
        "stream": True,
        "think": False,  # Qwen3.5 / Gemma 4 can think; we measure plain answers
        "messages": [{"role": "user", "content": prompt}],
        "options": {"num_ctx": num_ctx, "temperature": 0.3, "num_predict": num_predict},
    }
    for attempt in (1, 2):
        t0 = time.perf_counter()
        first, text, final = None, [], {}
        r = requests.post(f"{HOST}/api/chat", json=body, stream=True, timeout=900)
        if r.status_code == 400 and attempt == 1:
            body.pop("think")  # model does not know the 'think' option
            continue
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            piece = d.get("message", {}).get("content", "")
            if piece and first is None:
                first = time.perf_counter() - t0
            text.append(piece)
            if d.get("done"):
                final = d
        return "".join(text), first, final
    raise RuntimeError("chat failed")


def unload(model):
    requests.post(f"{HOST}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


def placement(model):
    """Reports how much of the loaded model sits on GPU (0 = pure CPU)."""
    try:
        for m in requests.get(f"{HOST}/api/ps", timeout=10).json().get("models", []):
            if m.get("name", "").startswith(model.split(":")[0]):
                return round(m.get("size", 0) / 1024**3, 2), round(m.get("size_vram", 0) / 1024**3, 2)
    except Exception:
        pass
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prompts", default="scripts/prompts_starter.json")
    ap.add_argument("--runs", type=int, default=1, help="repeats per prompt (use 3+ for medians)")
    ap.add_argument("--num_ctx", type=int, default=4096)
    ap.add_argument("--num_predict", type=int, default=300, help="max answer tokens")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or f"eval/reports/bakeoff_{stamp}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    cols = ["model", "prompt_id", "lang", "run", "ttft_s", "gen_tok_s", "prefill_tok_s",
            "out_tokens", "tokens_per_char", "ollama_peak_gb", "system_peak_gb",
            "model_gb", "model_vram_gb", "response",
            "human_fluency_1to5", "correct_language_yn", "correct_script_yn", "notes"]
    summary = {}

    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for model in args.models:
            print(f"\n=== {model} ===")
            try:
                t0 = time.perf_counter()
                chat(model, "Hi", args.num_ctx, 5)  # warm-up: loads the model
                print(f"load + warm-up: {time.perf_counter() - t0:.1f}s")
            except Exception as e:
                print(f"  SKIPPED ({e}). Did you 'ollama pull {model}'?")
                continue
            size_gb, vram_gb = placement(model)
            rows = []
            for item in prompts:
                for run in range(1, args.runs + 1):
                    mon = PeakRam()
                    mon.start()
                    text, ttft, fin = chat(model, item["prompt"], args.num_ctx, args.num_predict)
                    o_peak, s_peak = mon.stop()
                    n_out = fin.get("eval_count", 0)
                    gen = n_out / (fin["eval_duration"] / 1e9) if fin.get("eval_duration") else 0
                    pre_n, pre_d = fin.get("prompt_eval_count", 0), fin.get("prompt_eval_duration", 0)
                    pre = pre_n / (pre_d / 1e9) if pre_d else 0
                    row = {
                        "model": model, "prompt_id": item["id"], "lang": item["lang"], "run": run,
                        "ttft_s": round(ttft or 0, 2), "gen_tok_s": round(gen, 1),
                        "prefill_tok_s": round(pre, 1), "out_tokens": n_out,
                        "tokens_per_char": round(n_out / max(len(text), 1), 3),
                        "ollama_peak_gb": round(o_peak, 2), "system_peak_gb": round(s_peak, 2),
                        "model_gb": size_gb, "model_vram_gb": vram_gb, "response": text.strip(),
                    }
                    w.writerow(row)
                    f.flush()
                    rows.append(row)
                    print(f"  {item['id']:7s} ttft {row['ttft_s']:>5}s  {row['gen_tok_s']:>5} tok/s  "
                          f"tok/char {row['tokens_per_char']}  peak {row['system_peak_gb']} GB")
            unload(model)
            summary[model] = rows

    print("\n=== SUMMARY (medians) ===")
    for model, rows in summary.items():
        if not rows:
            continue
        print(f"{model}: gen {statistics.median(r['gen_tok_s'] for r in rows):.1f} tok/s | "
              f"ttft {statistics.median(r['ttft_s'] for r in rows):.1f}s | "
              f"tok/char {statistics.median(r['tokens_per_char'] for r in rows):.3f} | "
              f"peak system RAM {max(r['system_peak_gb'] for r in rows):.1f} GB")
    print(f"\nFull results: {out}\nNow open it in Excel and fill the human_fluency / correct_* columns.")


if __name__ == "__main__":
    main()
