"""PDF parsing, page by page (Phase 7): text layer first, OCR fallback per page, legacy-font detection, tables.

Decision for every page:
  1. read the text layer (pypdf) and the font names used on the page
  2. legacy font / garbage text layer  -> OCR that page (or mark it 'skipped' if OCR is not installed)
  3. almost no text (scanned page)     -> OCR that page (or mark it 'empty')
  4. poor-looking text                 -> second opinion from pdfplumber, then OCR if still poor
  5. otherwise                         -> keep the text layer (method 'text'), also extract tables with pdfplumber
Everything optional (pdfplumber, pytesseract, Tesseract itself, pypdfium2) degrades gracefully with a clear note.
"""
from __future__ import annotations

import io
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .legacy import detect_legacy, page_quality

MIN_TEXT_CHARS = 20
GOOD_QUALITY = 0.6
SCRIPT_TO_TESS = {"bamini": "tam", "tscii": "tam", "tab-": "tam", "tam-": "tam", "tamil": "tam", "amudham": "tam",
                  "mylai": "tam", "elango": "tam", "kavipriya": "tam", "vanavil": "tam", "tamilweb": "tam",
                  "kruti": "hin", "chanakya": "hin", "dv": "hin", "shree": "hin", "akruti": "hin", "preeti": "hin",
                  "devlys": "hin", "sulekha": "hin"}


class ParseError(Exception):
    pass


@dataclass
class PageResult:
    page_no: int
    text: str = ""
    method: str = "empty"            # text | ocr | empty | skipped
    legacy: bool = False
    legacy_reason: str = ""
    quality: float = 0.0
    fonts: list = field(default_factory=list)
    tables: list = field(default_factory=list)   # list of tables; table = list of rows; row = list of cell strings
    note: str = ""


@dataclass
class ParseResult:
    pages: list
    n_pages: int
    ocr_langs: list
    ocr_ready: bool
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------- OCR plumbing
class OcrEngine:
    """Thin wrapper over pytesseract. `available` is False when the package or the Tesseract program is missing."""

    def __init__(self, tesseract_cmd: str = "", wanted_langs: str = "tam+hin+eng"):
        self.available, self.langs, self.problem = False, [], ""
        try:
            import pytesseract
            self._pt = pytesseract
        except ImportError:
            self.problem = "Python package 'pytesseract' is not installed (pip install pytesseract pillow)"
            return
        cmd = (tesseract_cmd.strip() or os.environ.get("BHARAT_TESSERACT", "") or shutil.which("tesseract")
               or _windows_default())
        if not cmd or not Path(cmd).exists() and not shutil.which(cmd):
            self.problem = "Tesseract program not found. Install it (UB-Mannheim build on Windows) or set tesseract_cmd."
            return
        self._pt.pytesseract.tesseract_cmd = cmd
        try:
            installed = set(self._pt.get_languages(config=""))
        except Exception as e:
            self.problem = f"Tesseract could not be started: {e}"
            return
        want = [x for x in wanted_langs.split("+") if x]
        self.langs = [x for x in want if x in installed] or (["eng"] if "eng" in installed else [])
        self.missing = [x for x in want if x not in installed]
        if not self.langs:
            self.problem = "Tesseract has no usable language data (need at least eng)."
            return
        self.available = True

    def read(self, image, prefer: str | None = None) -> str:
        langs = list(self.langs)
        if prefer and prefer in langs:
            langs.remove(prefer)
            langs.insert(0, prefer)
        img = image.convert("L")
        w, h = img.size
        if max(w, h) < 1600:  # small scans: upscale, OCR likes ~300 dpi
            img = img.resize((int(w * 1.6), int(h * 1.6)))
        return self._pt.image_to_string(img, lang="+".join(langs), config="--psm 6 --oem 1") or ""


def _windows_default() -> str:
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if Path(p).exists():
            return p
    return ""


class PageRenderer:
    """Renders one PDF page to a PIL image: pypdfium2 if installed, else the largest embedded image (scans)."""

    def __init__(self, path: str):
        self.path, self._pdfium = path, None
        try:
            import pypdfium2
            self._pdfium = pypdfium2.PdfDocument(path)
        except Exception:
            self._pdfium = None

    def render(self, idx: int, reader_page=None, scale: float = 3.0):
        if self._pdfium is not None:
            try:
                return self._pdfium[idx].render(scale=scale).to_pil()
            except Exception:
                pass
        if reader_page is not None:
            from PIL import Image
            best, best_px = None, 0
            try:
                for im in reader_page.images:
                    img = Image.open(io.BytesIO(im.data))
                    img.load()
                    if img.size[0] * img.size[1] > best_px:
                        best, best_px = img, img.size[0] * img.size[1]
            except Exception:
                pass
            if best is not None:
                return best
        raise ParseError("cannot render this page (install pypdfium2, or the page has no embedded image)")

    def close(self):
        if self._pdfium is not None:
            try:
                self._pdfium.close()
            except Exception:
                pass


# ---------------------------------------------------------------- helpers
def page_font_names(page) -> list[str]:
    names = []
    try:
        res = page.get("/Resources")
        res = res.get_object() if res is not None else None
        fonts = res.get("/Font") if res else None
        fonts = fonts.get_object() if fonts is not None else None
        for _, ref in (fonts or {}).items():
            f = ref.get_object()
            names.append(str(f.get("/BaseFont", "")))
            for d in (f.get("/DescendantFonts") or []):
                names.append(str(d.get_object().get("/BaseFont", "")))
    except Exception:
        pass
    return [n for n in dict.fromkeys(names) if n]


def _fitz_page_fonts(page) -> list[str]:
    names: list[str] = []
    try:
        for f in page.get_fonts(full=True) or []:
            base = f[3] if len(f) > 3 else ""
            name = f[4] if len(f) > 4 else ""
            for v in (base, name):
                if v:
                    names.append(str(v))
    except Exception:
        pass
    return [n for n in dict.fromkeys(names) if n]


def _ocr_lang_hint(fonts: list[str]) -> str | None:
    for n in fonts:
        low = n.lower()
        for k, v in SCRIPT_TO_TESS.items():
            if k in low:
                return v
    return None


def _ranges(nums: list[int], limit: int = 12) -> str:
    out = ", ".join(str(n) for n in nums[:limit])
    return out + (f" and {len(nums) - limit} more" if len(nums) > limit else "")


def table_to_markdown(rows: list[list]) -> str:
    cells = [[re.sub(r"\s+", " ", (c or "")).replace("|", "/").strip() for c in r] for r in rows if r]
    cells = [r for r in cells if any(r)]
    if len(cells) < 2:
        return ""
    width = max(len(r) for r in cells)
    cells = [r + [""] * (width - len(r)) for r in cells]
    out = ["| " + " | ".join(cells[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in cells[1:]]
    return "\n".join(out)


def _plumber_text_and_tables(plumber_pdf, idx: int, want_tables: bool):
    try:
        pg = plumber_pdf.pages[idx]
        txt = pg.extract_text() or ""
        tabs = []
        if want_tables:
            for t in pg.extract_tables() or []:
                if t and len(t) >= 2 and max(len(r) for r in t) >= 2:
                    tabs.append(t)
        return txt, tabs
    except Exception:
        return "", []


# ---------------------------------------------------------------- main entry
def parse_pdf(path: str, *, ocr: OcrEngine | None = None, use_ocr: bool = True, extract_tables: bool = True,
              progress: Callable[[str, int, int], None] | None = None) -> ParseResult:
    fitz_doc = None
    reader = None
    n = 0
    # Primary extractor: PyMuPDF (Phase 1). Fallback: pypdf.
    try:
        import fitz  # PyMuPDF
    except Exception:
        fitz = None  # type: ignore
    if fitz is not None:
        try:
            fitz_doc = fitz.open(path)
            if fitz_doc.is_encrypted and not fitz_doc.authenticate(""):
                fitz_doc.close()
                raise ParseError("This PDF is password protected.")
            n = fitz_doc.page_count
        except ParseError:
            raise
        except Exception as e:
            if fitz_doc is not None:
                try:
                    fitz_doc.close()
                except Exception:
                    pass
                fitz_doc = None
            # fall back to pypdf for open errors that may be fitz-specific
            try:
                from pypdf import PdfReader
                reader = PdfReader(path)
                if reader.is_encrypted and not reader.decrypt(""):
                    raise ParseError("This PDF is password protected.")
                n = len(reader.pages)
            except ParseError:
                raise
            except Exception as e2:
                raise ParseError(f"Cannot read this PDF: {e2}") from e2
    else:
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ParseError("Python package 'pypdf' is not installed (pip install pypdf)") from e
        try:
            reader = PdfReader(path)
            if reader.is_encrypted and not reader.decrypt(""):
                raise ParseError("This PDF is password protected.")
            n = len(reader.pages)
        except ParseError:
            raise
        except Exception as e:
            raise ParseError(f"Cannot read this PDF: {e}") from e
    if n == 0:
        if fitz_doc is not None:
            fitz_doc.close()
        raise ParseError("The PDF has no pages.")

    plumber = None
    try:
        import pdfplumber
        plumber = pdfplumber.open(path)
    except Exception:
        plumber = None
    ocr = ocr if (ocr is not None and use_ocr) else None
    renderer = PageRenderer(path) if (ocr is not None and ocr.available) else None
    warnings: list[str] = []
    if ocr is not None and getattr(ocr, "missing", None) and ocr.available:
        warnings.append("Tesseract language data missing: " + ", ".join(ocr.missing) +
                        ". OCR will use: " + "+".join(ocr.langs))

    pages: list[PageResult] = []
    try:
        for i in range(n):
            if progress:
                progress("parse", i, n)
            rp = reader.pages[i] if reader is not None and i < len(reader.pages) else None
            fp = fitz_doc[i] if fitz_doc is not None else None
            pr = PageResult(page_no=i + 1)
            try:
                if fp is not None:
                    text = fp.get_text("text") or ""
                elif rp is not None:
                    text = rp.extract_text() or ""
                else:
                    text = ""
            except Exception as e:
                text, pr.note = "", f"text layer failed: {e}"
            if fp is not None:
                pr.fonts = _fitz_page_fonts(fp)
            elif rp is not None:
                pr.fonts = page_font_names(rp)
            leg = detect_legacy(pr.fonts, text)
            pr.legacy, pr.legacy_reason = leg.is_legacy, leg.reason
            pr.quality = page_quality(text)
            need_ocr, why = False, ""
            if len(text.strip()) < MIN_TEXT_CHARS:
                need_ocr, why = True, "no text layer (scanned page)"
            elif leg.is_legacy:
                need_ocr, why = True, f"legacy font text layer ({leg.reason})"
            elif pr.quality < GOOD_QUALITY:
                alt, _ = _plumber_text_and_tables(plumber, i, False) if plumber else ("", [])
                if alt and page_quality(alt) >= GOOD_QUALITY and not detect_legacy(pr.fonts, alt).is_legacy:
                    text, pr.quality, pr.note = alt, page_quality(alt), "text taken from pdfplumber"
                else:
                    need_ocr, why = True, "text layer looks unreliable"
            if not need_ocr:
                pr.text, pr.method = text, "text"
                if extract_tables and plumber:
                    _, pr.tables = _plumber_text_and_tables(plumber, i, True)
            elif renderer is not None and ocr is not None and ocr.available:
                try:
                    img = renderer.render(i, rp)
                    o = ocr.read(img, prefer=_ocr_lang_hint(pr.fonts)).strip()
                    if len(o) >= 10:
                        pr.text, pr.method = o, "ocr"
                        pr.quality = page_quality(o)
                        pr.note = f"OCR ({'+'.join(ocr.langs)}): {why}"
                    else:
                        pr.method, pr.note = "empty", f"OCR found no text ({why})"
                except Exception as e:
                    pr.method, pr.note = "skipped", f"OCR failed: {e} ({why})"
            else:
                pr.method = "skipped" if leg.is_legacy else "empty"
                pr.note = f"{why}; OCR not available"
            pages.append(pr)
        if progress:
            progress("parse", n, n)
        unread = [p.page_no for p in pages if p.method in ("skipped", "empty") and "OCR not available" in p.note]
        if unread:
            reason = (ocr.problem if ocr is not None and not ocr.available else "OCR is switched off")
            warnings.insert(0, f"OCR is not available ({reason}): {len(unread)} page(s) had no readable text layer "
                               f"and were skipped (pages {_ranges(unread)}).")
    finally:
        if renderer is not None:
            renderer.close()
        if plumber is not None:
            try:
                plumber.close()
            except Exception:
                pass
        if fitz_doc is not None:
            try:
                fitz_doc.close()
            except Exception:
                pass
    return ParseResult(pages, n, ocr.langs if ocr and ocr.available else [], bool(ocr and ocr.available), warnings)
