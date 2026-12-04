"""ONE-TIME download of fastText lid.176.ftz (about 1 MB) into backend\models. Needs internet once.
After this the product runs fully offline. Optional: without it Hindi/Marathi and Bengali/Assamese use marker rules only.
"""
import sys, urllib.request
from pathlib import Path

URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
dest = Path(__file__).resolve().parents[1] / "backend" / "models" / "lid.176.ftz"
dest.parent.mkdir(parents=True, exist_ok=True)
if dest.exists():
    print("Already there:", dest); sys.exit(0)
print("Downloading", URL)
urllib.request.urlretrieve(URL, dest)
print("Saved", dest, dest.stat().st_size, "bytes")
