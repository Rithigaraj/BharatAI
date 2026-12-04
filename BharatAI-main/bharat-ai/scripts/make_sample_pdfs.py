r"""Creates three small English test PDFs (digital, scanned, old-font style) so you can check the install before
using your own Tamil/Hindi PDFs.   python scripts\make_sample_pdfs.py   -> eval\datasets\sample_pdfs\ """
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "tests"))
try:
    import pdf_factory as F
except ImportError as e:
    sys.exit(f"Needs: pip install reportlab pillow pypdf ({e})")
out = ROOT / "eval" / "datasets" / "sample_pdfs"
out.mkdir(parents=True, exist_ok=True)
F.digital_pdf(str(out / "sample_digital.pdf"))
F.scanned_pdf(str(out / "sample_scanned.pdf"))
F.legacy_pdf(str(out / "sample_oldfont.pdf"))
print("created in", out)
