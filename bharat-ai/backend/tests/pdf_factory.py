"""Builds small test PDFs (needs reportlab, pillow, pypdf): digital, scanned, legacy-font-like, with a table.
Used by the tests and by scripts/make_sample_pdfs.py. Everything is English because that is what can be generated
without Indic fonts; the pipeline is script-agnostic, but you must still test your own Tamil/Hindi PDFs."""
from __future__ import annotations

import io
import textwrap
from pathlib import Path

FARM = [
    "The State Farm Loan Waiver Scheme was announced to help small and marginal farmers who borrowed from cooperative banks.",
    "Farmers owning less than five acres of land are eligible for a full waiver of crop loans up to fifty thousand rupees.",
    "Applications must be submitted at the nearest cooperative bank branch before the thirty first of March.",
    "The bank verifies land records and the loan account, and the waiver is credited within sixty days of approval.",
    "Farmers who took loans for non agricultural purposes or who are government employees are not eligible.",
]
SOLAR = [
    "The Rooftop Solar Subsidy gives households a subsidy of forty percent for systems up to three kilowatts.",
    "Residents must apply on the electricity board portal and attach a recent electricity bill and an identity proof.",
    "An approved vendor installs the panels and the net meter, and the subsidy is paid directly to the vendor.",
    "Systems above three kilowatts receive a lower subsidy of twenty percent on the additional capacity.",
]
WATER = [
    "The Village Water Supply Mission aims to provide a functional tap connection to every rural household.",
    "Each gram panchayat forms a water committee that collects a small monthly fee for maintenance of pipelines.",
    "Women self help groups are trained to test water quality using field kits once every quarter.",
]
TOPICS = [("Farm Loan Waiver", FARM), ("Rooftop Solar Subsidy", SOLAR), ("Village Water Mission", WATER)]


def _font(size):
    from PIL import ImageFont
    for cand in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
                 "C:/Windows/Fonts/segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            continue
    return ImageFont.load_default()


def digital_pdf(path: str, n_pages: int = 6, with_table: bool = True) -> dict:
    """Digital PDF with a repeating header and footer, three topics, and a table on page 3."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    st = getSampleStyleSheet()
    flow, page_topics = [], {}
    for p in range(1, n_pages + 1):
        title, sents = TOPICS[(p - 1) % len(TOPICS)]
        page_topics[p] = title
        flow.append(Paragraph(f"{title} - section {p}", st["Heading2"]))
        for s in sents * 2:
            flow.append(Paragraph(s, st["BodyText"]))
        if with_table and p == 3:
            flow.append(Spacer(1, 12))
            t = Table([["Scheme", "Maximum benefit", "Deadline"], ["Farm Loan Waiver", "50000 rupees", "31 March"],
                       ["Rooftop Solar", "40 percent subsidy", "30 June"], ["Water Mission", "Tap connection", "Ongoing"]])
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black)]))
            flow.append(t)
        flow.append(PageBreak())

    def deco(c, d):
        c.setFont("Helvetica", 8)
        c.drawString(40, A4[1] - 25, "State Department Annual Report 2026")
        c.drawString(40, 20, f"Page {d.page} of {n_pages}")

    SimpleDocTemplate(path, pagesize=A4).build(flow[:-1], onFirstPage=deco, onLaterPages=deco)
    return {"topics": page_topics}


def _text_image(lines, size=34, width=1500):
    from PIL import Image, ImageDraw
    f = _font(size)
    wrapped = [w for ln in lines for w in textwrap.wrap(ln, 52)]
    img = Image.new("L", (width, 120 + len(wrapped) * (size + 14)), 255)
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(wrapped):
        d.text((60, 60 + i * (size + 14)), ln, fill=0, font=f)
    return img


def scanned_pdf(path: str, lines_per_page=(FARM, SOLAR)) -> None:
    """Pages that are only pictures of text (no text layer)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(path, pagesize=A4)
    for lines in lines_per_page:
        img = _text_image(lines)
        c.drawImage(ImageReader(img), 20, 150, width=A4[0] - 40, height=(A4[0] - 40) * img.size[1] / img.size[0])
        c.showPage()
    c.save()


GARBAGE = ("¾Á¢ú¿¡ðÎ «ÃÍ ¸¢ì Å¢ÅÃí¸û ¯ò¾ÃÅ¢ý «È¢Å¢ìÌõ ÅÆí¸ôÀÎõ ¦ÅÇ¢Â¢¼ô¾ðÎûÇÐ ¸¡Ä «ðÅ¨½ "
           "ÅÆí¸ôÀÎõ ¦ÅÇ¢Â¢¼ô¾ðÎûÇÐ «È¢Å¢ìÌõ ¯ò¾ÃÅ¢ý ¸¢ì Å¢ÅÃí¸û")


def legacy_pdf(path: str, font_name: str = "Bamini") -> None:
    """Page 1: normal digital text. Page 2: looks fine on screen (picture of readable text) but its text layer is
    garbage in a font named like a legacy Tamil font. That is exactly the situation of old Tamil PDFs."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    tmp = Path(path).with_suffix(".tmp.pdf")
    c = canvas.Canvas(str(tmp), pagesize=A4)
    c.setFont("Helvetica", 11)
    y = 780
    for s in WATER:
        c.drawString(40, y, s[:95])
        y -= 18
    c.showPage()
    img = _text_image(SOLAR)
    c.drawImage(ImageReader(img), 20, 300, width=A4[0] - 40, height=(A4[0] - 40) * img.size[1] / img.size[0])
    t = c.beginText(40, 200)
    t.setTextRenderMode(3)  # invisible, like the real thing: the garbage is only the hidden layer
    t.setFont("Helvetica", 10)
    for part in textwrap.wrap(GARBAGE, 70):
        t.textLine(part)
    c.drawText(t)
    c.showPage()
    c.save()
    r = PdfReader(str(tmp))
    w = PdfWriter()
    for i, pg in enumerate(r.pages):
        if i == 1:
            for _, ref in pg["/Resources"]["/Font"].items():
                ref.get_object()[NameObject("/BaseFont")] = NameObject("/" + font_name)
        w.add_page(pg)
    with open(path, "wb") as f:
        w.write(f)
    tmp.unlink()
