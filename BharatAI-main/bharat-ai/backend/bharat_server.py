"""Entry point of the packaged backend (PyInstaller) and a convenient way to run it by hand.

    bharat-server.exe --port 8000            (installed app)
    python bharat_server.py --port 8000      (development)

User data (chat history, knowledge base, settings, uploads) goes to %LOCALAPPDATA%\\BharatAI so that uninstalling or
updating the program never deletes it, and so the program folder can be read-only.
"""
import argparse
import multiprocessing
import os
import sys
from pathlib import Path


def default_home() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "BharatAI"


def main() -> None:
    multiprocessing.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--home", default="", help="data folder (default: %%LOCALAPPDATA%%\\BharatAI when packaged)")
    a = ap.parse_args()
    frozen = getattr(sys, "frozen", False)
    home = Path(a.home) if a.home else (default_home() if frozen else None)
    if home is not None:
        home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("BHARAT_HOME", str(home))
        os.environ.setdefault("BHARAT_SETTINGS", str(home / "settings.json"))
    if frozen:
        exe_dir = Path(sys.executable).parent
        for key, sub in (("BHARAT_MODELS", "models"),):
            if (exe_dir / sub).exists():
                os.environ.setdefault(key, str(exe_dir / sub))
    import uvicorn
    from app.main import app
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
