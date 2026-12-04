"""Command-line test client for the Bharat AI backend (streams the reply as it is generated).

    python scripts\chat_cli.py                      # interactive, multi-turn (history kept in memory only)
    python scripts\chat_cli.py --once "Hello"       # single prompt
Commands inside the chat: /reset  /quit
Use Windows Terminal (not the old cmd window) so Indian scripts display correctly.
"""
import argparse
import json
import sys

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def ask(url, history, model):
    payload = {"messages": history, "stream": True}
    if model:
        payload["model"] = model
    try:
        r = requests.post(url.rstrip("/") + "/chat", json=payload, stream=True, timeout=(5, 900))
    except requests.ConnectionError:
        print(f"\n[Backend not running at {url}. Start it with scripts\\start_backend.ps1]")
        return None
    if r.status_code != 200:
        print(f"\n[Error {r.status_code}] {r.text}")
        return None
    parts = []
    for line in r.iter_lines():
        if not line.startswith(b"data: "):
            continue
        ev = json.loads(line[6:].decode("utf-8"))
        if ev["type"] == "token":
            parts.append(ev["text"])
            print(ev["text"], end="", flush=True)
        elif ev["type"] == "done":
            st = ev["stats"]
            print(f"\n[first token {st['ttft_s']}s | {st['gen_tok_s']} tok/s | {st['out_tokens']} tokens]")
        elif ev["type"] == "error":
            print(f"\n[Error] {ev['message']}")
            return None
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--once", default=None)
    a = ap.parse_args()
    history = []
    if a.once:
        ask(a.url, [{"role": "user", "content": a.once}], a.model)
        return
    print("Bharat AI chat. /reset clears history, /quit exits.")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            history = []
            print("[history cleared]")
            continue
        history.append({"role": "user", "content": text})
        print("Bharat AI: ", end="", flush=True)
        reply = ask(a.url, history, a.model)
        if reply is None:
            history.pop()
        else:
            history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
