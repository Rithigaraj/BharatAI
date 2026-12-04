"""Part 2 gate check #1: does a reply stream with the network off?

Turn Wi-Fi off (and unplug Ethernet), start the backend, then run:
    python scripts\offline_gate.py
It reports network state, /health, and streams one reply, printing time to first token.
"""
import json
import socket
import sys
import time

import requests

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def internet_reachable() -> bool:
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=2).close()
        return True
    except OSError:
        return False


online = internet_reachable()
print(f"Internet reachable: {'YES (turn Wi-Fi off for a real gate test)' if online else 'no (good, offline)'}")

try:
    h = requests.get(URL + "/health", timeout=5).json()
except requests.ConnectionError:
    sys.exit("FAIL: backend not running. Start scripts\\start_backend.ps1")
print(f"/health: {h['status']} | model {h['model']} | ollama {h['ollama']['version']} | RAM {h['ram_gb']}")
if h["status"] != "ok":
    sys.exit(f"FAIL: {h.get('hint')}")

t0, first, text = time.perf_counter(), None, []
r = requests.post(URL + "/chat", json={"messages": [{"role": "user", "content": "Say hello in Tamil and Hindi."}],
                                       "num_predict": 60}, stream=True, timeout=(5, 600))
for line in r.iter_lines():
    if line.startswith(b"data: "):
        ev = json.loads(line[6:].decode("utf-8"))
        if ev["type"] == "token":
            if first is None:
                first = time.perf_counter() - t0
            text.append(ev["text"])
        elif ev["type"] == "error":
            sys.exit("FAIL: " + ev["message"])
print("Reply:", "".join(text).strip())
ok = first is not None and len(text) > 1
print(f"First token after {first:.1f}s, {len(text)} chunks (more than 1 chunk = real streaming)." if ok else "")
print("GATE 1:", "PASS" if ok and not online else ("PASS (but network was on)" if ok else "FAIL"))
