r"""Part 7 (conditional extras). All OFF the main path: nothing here runs unless you call these endpoints.
Keep a feature only if eval\ab_compare.py (or your ratings) show it beats the prompt-only baseline on your frozen
test set; otherwise delete the endpoint. See docs\PART7_DECISIONS.md.

  transliterate  Roman letters -> native script, by prompting the local model (experimental)
  translate      text -> another language, by prompting the local model (experimental)
  speak / voices Text-to-speech through Windows' built-in voices (System.Speech); fully offline, but Tamil/Hindi
                 voices exist only if you installed those Windows language + speech packs
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

from ..core.ollama_client import build_payload, chat_sync
from ..core.settings import Settings
from ..lang.scripts import LANG_NAME, SCRIPT_OF_LANG


class ExtraError(Exception):
    pass


def _ask(s: Settings, system: str, user: str, num_predict: int = 400) -> str:
    body = build_payload(s, [{"role": "system", "content": system}, {"role": "user", "content": user}], stream=True,
                         num_predict=num_predict, temperature=0.0, use_system_prompt=False)
    text, _ = chat_sync(s, body)
    return text.strip().strip('"').strip()


def transliterate(s: Settings, text: str, target_language: str) -> str:
    name, script = LANG_NAME.get(target_language), SCRIPT_OF_LANG.get(target_language)
    if not name or not script:
        raise ExtraError(f"No native script known for '{target_language}'.")
    sys_p = (f"You convert {name} written in English letters into {script} script. Do not translate. Keep English "
             f"words that are in English letters as they are. Output only the converted text, nothing else.")
    return _ask(s, sys_p, text)


def translate(s: Settings, text: str, target_language: str, style: str = "native") -> str:
    name = LANG_NAME.get(target_language)
    if not name:
        raise ExtraError(f"Unknown language '{target_language}'.")
    how = "in its native script" if style == "native" else "written in English letters (romanized), the way people text"
    sys_p = f"Translate the user's text into {name}, {how}. Output only the translation, nothing else."
    return _ask(s, sys_p, text)


# ---------------------------------------------------------------- text to speech (Windows only)
_PS_VOICES = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$s.GetInstalledVoices() | Where-Object {$_.Enabled} | ForEach-Object { "
              "[pscustomobject]@{name=$_.VoiceInfo.Name; culture=$_.VoiceInfo.Culture.Name} } | ConvertTo-Json -Compress")
_PS_SPEAK = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
             "if ($env:BHARAT_TTS_VOICE) { $s.SelectVoice($env:BHARAT_TTS_VOICE) }; "
             "$s.SetOutputToWaveFile($env:BHARAT_TTS_OUT); $s.Speak($env:BHARAT_TTS_TEXT); $s.Dispose()")


def _ps(script: str, env: dict | None = None, timeout: int = 60) -> subprocess.CompletedProcess:
    if platform.system() != "Windows":
        raise ExtraError("Text-to-speech uses Windows' built-in voices and works on Windows only.")
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                          text=True, timeout=timeout, env={**os.environ, **(env or {})}, encoding="utf-8")


def voices() -> list[dict]:
    r = _ps(_PS_VOICES)
    if r.returncode != 0 or not r.stdout.strip():
        return []
    data = json.loads(r.stdout)
    return data if isinstance(data, list) else [data]


def pick_voice(language: str, available: list[dict]) -> str | None:
    for v in available:
        if v["culture"].lower().split("-")[0] == language.lower():
            return v["name"]
    return None


def speak_wav(text: str, language: str) -> bytes:
    """Returns WAV bytes. Text goes through an environment variable, never into the command line."""
    text = text.strip()[:4000]
    if not text:
        raise ExtraError("Nothing to read aloud.")
    voice = pick_voice(language, voices())
    if voice is None:
        raise ExtraError(f"No installed Windows voice for '{language}'. Add one in Windows Settings > Time & language > "
                         f"Speech (install the language's speech pack), then try again.")
    out = Path(tempfile.mkdtemp()) / "speech.wav"
    r = _ps(_PS_SPEAK, {"BHARAT_TTS_TEXT": text, "BHARAT_TTS_OUT": str(out), "BHARAT_TTS_VOICE": voice}, timeout=120)
    if r.returncode != 0 or not out.exists():
        raise ExtraError("Speech failed: " + (r.stderr.strip()[:200] or "unknown error"))
    try:
        return out.read_bytes()
    finally:
        out.unlink(missing_ok=True)
