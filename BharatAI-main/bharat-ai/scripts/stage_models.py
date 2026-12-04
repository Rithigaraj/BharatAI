r"""Copies ONLY the Ollama models you choose (manifests + the blobs they reference) into a bundle folder, so the
installer does not drag along every model you ever pulled.

    python scripts\stage_models.py --models qwen2.5:3b,bge-m3 --out electron\resources\ollama-models
    python scripts\stage_models.py --models qwen2.5:3b --out ... --dry-run      # show what would be copied

Source: %USERPROFILE%\.ollama\models (or OLLAMA_MODELS).  The result is a valid OLLAMA_MODELS folder.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def models_root() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def manifest_path(root: Path, name: str) -> Path:
    model, _, tag = name.partition(":")
    tag = tag or "latest"
    parts = model.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", parts[0]]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai", *parts]
    return root / "manifests" / Path(*parts) / tag


def blobs_of(manifest: Path) -> list[str]:
    m = json.loads(manifest.read_text(encoding="utf-8"))
    digests = [m["config"]["digest"]] + [layer["digest"] for layer in m.get("layers", [])]
    return [d.replace(":", "-") for d in digests]


def stage(models: list[str], out: Path, src: Path, dry: bool = False) -> int:
    total = 0
    for name in models:
        mp = manifest_path(src, name)
        if not mp.exists():
            sys.exit(f"Model '{name}' not found at {mp}. Run:  ollama pull {name}")
        rel = mp.relative_to(src)
        if not dry:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mp, out / rel)
        for b in blobs_of(mp):
            bp = src / "blobs" / b
            if not bp.exists():
                sys.exit(f"Missing blob {bp} for {name}")
            total += bp.stat().st_size
            if not dry:
                (out / "blobs").mkdir(parents=True, exist_ok=True)
                if not (out / "blobs" / b).exists():
                    shutil.copy2(bp, out / "blobs" / b)
        print(f"{'would copy' if dry else 'copied'} {name}")
    print(f"total size of blobs: {total / 1e9:.2f} GB")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    stage([m.strip() for m in a.models.split(",") if m.strip()], Path(a.out), Path(a.src) if a.src else models_root(), a.dry_run)
