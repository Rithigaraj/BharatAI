"""One command: run the 60-prompt set against the local model and write a report.

From the project root, venv active, Ollama running:
    python eval\run_eval.py                       # full set, model from backend/settings.json
    python eval\run_eval.py --model qwen3.5:4b    # another model
    python eval\run_eval.py --quick               # first prompt per language (about 14 prompts)
    python eval\run_eval.py --runs 3              # 3 replies per prompt (more reliable percentages)
    python eval\run_eval.py --resume eval\reports\<run folder>   # continue an interrupted run
    python eval\run_eval.py --api http://127.0.0.1:8000          # go through the running backend instead

Results are saved after every reply, so Ctrl+C is safe: a report is still written.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.core import ollama_client as oc  # noqa: E402
from app.core.script_check import check_response  # noqa: E402
from app.core.settings import get_settings  # noqa: E402
import report  # noqa: E402


def machine_info() -> str:
    return (f"{platform.system()} {platform.release()}, {platform.processor() or 'cpu?'}, "
            f"{psutil.cpu_count(logical=True)} threads, {psutil.virtual_memory().total / 1024**3:.1f} GB RAM")


def gen_direct(s, model, prompt, args):
    body = oc.build_payload(s, [{"role": "user", "content": prompt}], model=model, stream=True,
                            num_predict=args.num_predict, use_system_prompt=not args.no_system)
    return oc.chat_sync(s, body)


def gen_api(url, model, prompt, args):
    payload = {"messages": [{"role": "user", "content": prompt}], "model": model, "stream": True,
               "num_predict": args.num_predict, "use_system_prompt": not args.no_system}
    try:
        r = requests.post(url.rstrip("/") + "/chat", json=payload, stream=True, timeout=(5, 900))
    except requests.ConnectionError:
        raise oc.OllamaUnavailable(f"Backend not running at {url}. Start it first (scripts\\start_backend.ps1).")
    if r.status_code != 200:
        raise oc.OllamaError(r.text)
    parts, stats = [], {}
    for line in r.iter_lines(decode_unicode=False):
        if not line.startswith(b"data: "):
            continue
        ev = json.loads(line[6:].decode("utf-8"))
        if ev["type"] == "token":
            parts.append(ev["text"])
        elif ev["type"] == "done":
            stats = ev["stats"]
        elif ev["type"] == "error":
            raise oc.OllamaError(ev["message"])
    return "".join(parts), stats


def select_prompts(prompts, args):
    if args.langs:
        want = {x.lower() for x in args.langs}
        prompts = [p for p in prompts if p["lang"].lower() in want]
    if args.quick:
        seen, out = set(), []
        for p in prompts:
            if p["lang"] not in seen:
                seen.add(p["lang"])
                out.append(p)
        prompts = out
    return prompts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="default: model in backend/settings.json")
    ap.add_argument("--prompts", default=str(ROOT / "eval" / "datasets" / "prompts_60.json"))
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--langs", nargs="*", help="only these languages, e.g. --langs Tamil Hindi")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--num_predict", type=int, default=300)
    ap.add_argument("--no-system", action="store_true", help="test the bare model without the system prompt")
    ap.add_argument("--api", default=None, help="use the running backend, e.g. http://127.0.0.1:8000")
    ap.add_argument("--resume", default=None, help="existing run folder to continue")
    ap.add_argument("--out-root", default=str(ROOT / "eval" / "reports"))
    ap.add_argument("--ratings", nargs="*", default=[], help="rating CSVs to merge into the report")
    args = ap.parse_args()

    s = get_settings()
    model = args.model or s.model
    prompts = select_prompts(json.loads(Path(args.prompts).read_text(encoding="utf-8")), args)
    if not prompts:
        sys.exit("No prompts selected.")

    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", model)  # Windows folders cannot contain ':'
    run_dir = Path(args.resume) if args.resume else Path(args.out_root) / f"run_{datetime.now():%Y%m%d_%H%M%S}_{safe}"
    run_dir.mkdir(parents=True, exist_ok=True)
    jl = run_dir / "results.jsonl"
    done = set()
    if jl.exists():
        for line in jl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["id"], int(d["run"])))

    # Preflight
    try:
        if args.api:
            h = requests.get(args.api.rstrip("/") + "/health", timeout=5).json()
            if not h["ollama"]["reachable"]:
                sys.exit(h.get("hint") or "Backend cannot reach Ollama.")
        else:
            tags = requests.get(s.ollama_host.rstrip("/") + "/api/tags", timeout=5).json().get("models", [])
            names = {m["name"] for m in tags}
            if model not in names and f"{model}:latest" not in names:
                sys.exit(f"Model '{model}' is not installed. Run:  ollama pull {model}")
    except requests.ConnectionError:
        sys.exit("Cannot reach Ollama (or the backend). Start the Ollama app and try again.")

    meta = {"model": model, "date": f"{datetime.now():%Y-%m-%d %H:%M}", "runs": args.runs, "partial": False,
            "prompts_file": Path(args.prompts).name, "machine": machine_info(), "num_predict": args.num_predict,
            "num_ctx": s.num_ctx, "temperature": s.temperature, "use_system_prompt": not args.no_system,
            "system_prompt": None if args.no_system else s.system_prompt, "via": args.api or "direct"}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    gen = (lambda p: gen_api(args.api, model, p, args)) if args.api else (lambda p: gen_direct(s, model, p, args))
    total = len(prompts) * args.runs
    print(f"Model {model} | {len(prompts)} prompts x {args.runs} run(s) | folder: {run_dir}")
    if not (args.resume and done):
        print("Warming up (loads the model, can take a minute on CPU)...")
        try:
            gen("Hi") if args.api else oc.chat_sync(s, oc.build_payload(s, [{"role": "user", "content": "Hi"}], model=model,
                                                                       num_predict=5, use_system_prompt=False))
        except oc.OllamaError as e:
            sys.exit(f"Warm-up failed: {e}")

    n = 0
    try:
        with jl.open("a", encoding="utf-8") as out:
            for run in range(1, args.runs + 1):
                for item in prompts:
                    n += 1
                    if (item["id"], run) in done:
                        continue
                    t0 = time.perf_counter()
                    row = {"id": item["id"], "lang": item["lang"], "category": item.get("category", ""),
                           "run": run, "prompt": item["prompt"], "response": "", "error": None}
                    try:
                        text, st = gen(item["prompt"])
                        chk = check_response(item["lang"], text)
                        row.update(response=text.strip(), ttft_s=st.get("ttft_s"), gen_tok_s=st.get("gen_tok_s"),
                                   out_tokens=st.get("out_tokens"), done_reason=st.get("done_reason"),
                                   truncated=st.get("done_reason") == "length",
                                   tokens_per_char=round(st.get("out_tokens", 0) / max(len(text), 1), 3),
                                   script_ok=chk["script_ok"], disamb_ok=chk["disamb_ok"], lang_ok=chk["lang_ok"],
                                   native_ratio=chk["native_ratio"], wrong_script_ratio=chk["wrong_script_ratio"],
                                   note=chk["note"])
                        flag = "ok " if chk["script_ok"] and chk["lang_ok"] is not False else "BAD"
                        print(f"[{n:>3}/{total}] {item['id']:7s} {flag} {st.get('gen_tok_s')} tok/s "
                              f"ttft {st.get('ttft_s')}s  {chk['note']}")
                    except oc.OllamaUnavailable as e:
                        sys.exit(str(e))
                    except oc.OllamaError as e:
                        row.update(error=str(e), script_ok=False, disamb_ok=None, lang_ok=None, note="request failed")
                        print(f"[{n:>3}/{total}] {item['id']:7s} ERROR {e}")
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
    except KeyboardInterrupt:
        meta["partial"] = True
        (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nStopped early. Writing a report from what finished.")

    if not jl.exists() or not jl.read_text(encoding="utf-8").strip():
        sys.exit("No results to report.")
    path = report.write_report(run_dir, [Path(x) for x in args.ratings])
    report.print_table(run_dir, [Path(x) for x in args.ratings])
    print(f"\nReport: {path}\nRatings template for native raters: {run_dir / 'ratings_template.csv'}")


if __name__ == "__main__":
    main()
