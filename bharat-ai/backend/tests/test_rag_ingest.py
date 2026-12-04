"""Part 5A/5B tests: parsing (digital, scanned, legacy-font), cleaning, chunking, ingestion, hybrid search.
Uses generated English PDFs; needs reportlab, pillow, pypdf (pip install -r requirements-dev.txt).
OCR tests are skipped automatically when Tesseract is not installed."""
import json
import os
import sys
import tempfile
from pathlib import Path

D = tempfile.mkdtemp()
os.environ["BHARAT_DB"] = os.path.join(D, "t.db")
os.environ["BHARAT_SETTINGS"] = os.path.join(D, "s.json")
sys.path.insert(0, str(Path(__file__).parent))

import pdf_factory as F  # noqa: E402

from app.core.settings import Settings  # noqa: E402
from app.memory.db import get_db  # noqa: E402
from app.rag import chunker, cleaner, embeddings, ingest, retrieval  # noqa: E402
from app.rag.legacy import detect_legacy  # noqa: E402
from app.rag.pdf_parse import OcrEngine, parse_pdf  # noqa: E402
from app.rag.textproc import fts_query, terms, words  # noqa: E402

S = Settings(embed_model="hash-ngram")
DIGITAL, SCAN, LEGACY = f"{D}/digital.pdf", f"{D}/scan.pdf", f"{D}/legacy.pdf"
F.digital_pdf(DIGITAL)
F.scanned_pdf(SCAN)
F.legacy_pdf(LEGACY)
OCR = OcrEngine("", "eng")


def test_tokenizer_keeps_indic_words_whole():
    assert words("தமிழ்நாடு அரசு, கடன்!") == ["தமிழ்நாடு", "அரசு", "கடன்"]
    assert words("नमस्ते दुनिया ३") == ["नमस्ते", "दुनिया", "3"]
    assert "~4:கடன்" in terms("கடன்தள்ளுபடியாகும்")
    assert fts_query("the of is") == ""  # only stop words


def test_legacy_detector():
    assert detect_legacy(["/AAAAAA+Bamini"], F.GARBAGE).is_legacy
    assert detect_legacy([], F.GARBAGE).is_legacy
    assert not detect_legacy(["/AAAAAA+Arial"], "A perfectly normal English sentence about the farm scheme and more.").is_legacy
    assert not detect_legacy([], "குடும்ப அட்டை வைத்திருக்கும் ஒவ்வொருவருக்கும் உதவித்தொகை வழங்கப்படும்.").is_legacy
    assert detect_legacy([], "வணக்கம் (cid:12)(cid:45)(cid:77)(cid:8)(cid:9) text (cid:1)(cid:3)").is_legacy


def test_cleaner_removes_headers_footers_and_hyphens():
    pages = [f"Annual Report 2026\nThe inter-\nnational plan number {i} is long enough here.\nPage {i} of 5" for i in range(1, 6)]
    out = cleaner.clean_document(pages)
    assert all("Annual Report" not in p and "Page" not in p for p in out)
    assert "international plan" in out[0]


def test_chunker_sizes_overlap_and_pages():
    pages = [(p, " ".join(f"Sentence {p}-{i} explains the loan policy in plain words for everyone." for i in range(30)))
             for p in range(1, 5)]
    ch = chunker.chunk_pages(pages)
    assert len(ch) >= 6
    assert all(c.tokens <= chunker.MAX_TOKENS + 5 for c in ch)
    assert sum(1 for c in ch[:-1] if c.tokens >= chunker.MIN_TOKENS) >= len(ch) - 2
    assert ch[0].page_start == 1 and ch[-1].page_end == 4
    first_sentence_of_next = ch[1].text.split(". ")[0]
    assert first_sentence_of_next in ch[0].text  # overlap


def test_digital_pdf_pages_tables_and_header_removal():
    r = parse_pdf(DIGITAL, ocr=None, use_ocr=False)
    assert r.n_pages == 6 and all(p.method == "text" for p in r.pages)
    assert len(r.pages[2].tables) == 1 and r.pages[2].tables[0][1][0] == "Farm Loan Waiver"


def test_legacy_pages_skipped_without_ocr_and_ocr_with_it():
    r = parse_pdf(LEGACY, ocr=None, use_ocr=False)
    assert [p.method for p in r.pages] == ["text", "skipped"] and r.pages[1].legacy
    assert any("OCR is not available" in w for w in r.warnings)
    if OCR.available:
        r = parse_pdf(LEGACY, ocr=OCR)
        assert r.pages[1].method == "ocr" and r.pages[1].legacy and "solar" in r.pages[1].text.lower()


def test_scanned_pdf_uses_ocr():
    if not OCR.available:
        return
    r = parse_pdf(SCAN, ocr=OCR)
    assert [p.method for p in r.pages] == ["ocr", "ocr"]
    assert "loan waiver" in r.pages[0].text.lower()


def test_ingest_search_and_delete():
    res = ingest.ingest_file(DIGITAL, S, ocr=OCR)
    assert res["status"] == "ready" and res["chunks"] >= 6
    assert res["meta"]["tables"] == 1 and res["meta"]["embedding"]["model"] == "hash-ngram"
    doc_id = res["document_id"]
    assert ingest.ingest_file(DIGITAL, S)["status"] == "duplicate"  # same bytes are not added twice

    con = get_db()
    assert con.execute("SELECT COUNT(*) FROM pages WHERE document_id=?", (doc_id,)).fetchone()[0] == 6
    assert con.execute("SELECT COUNT(*) FROM chunks WHERE kind='table'").fetchone()[0] >= 1
    assert con.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == res["chunks"]

    # farm questions land on pages 1 and 4, solar on 2 and 5, water on 3 and 6
    cases = [("Who is eligible for the farm loan waiver?", {1, 4}), ("subsidy for rooftop solar panels", {2, 5}),
             ("water committee pipelines maintenance fee", {3, 6})]
    for q, pages in cases:
        for mode in ("hybrid", "keyword", "dense"):
            ret = retrieval.search(S, q, top_k=3, mode=mode)
            got = {p for h in ret.hits for p in range(h.page_start, h.page_end + 1)}
            assert got & pages, (q, mode, got)
        top = retrieval.search(S, q, top_k=1).hits[0]
        assert set(range(top.page_start, top.page_end + 1)) & pages
    # table row is findable
    ret = retrieval.search(S, "maximum benefit and deadline for rooftop solar", top_k=3)
    assert any(h.kind == "table" for h in ret.hits)

    # restrict to documents
    assert retrieval.search(S, "farm loan", doc_ids=[doc_id + 999]).hits == []

    assert ingest.delete_document(doc_id)
    assert con.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0] == 0
    embeddings.invalidate_cache()
    assert retrieval.search(S, "farm loan waiver").hits == []


def test_rrf_prefers_chunks_found_by_both():
    sc = retrieval.rrf_fuse([[1, 2, 3], [3, 4, 1]])
    assert sc[1] > sc[2] and sc[3] > sc[4] and max(sc, key=sc.get) in (1, 3)


def test_unsupported_and_bad_files(tmp_path=None):
    p = Path(D) / "x.exe"
    p.write_bytes(b"x")
    try:
        ingest.register(str(p))
        assert False
    except Exception as e:
        assert "Unsupported" in str(e)
    bad = Path(D) / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    did, new = ingest.register(str(bad))
    out = ingest.process(did, str(bad), S, embed=False)
    assert out["status"] == "failed"
    assert "Cannot read this PDF" in (out.get("error") or "") or get_db().execute("SELECT status,error FROM documents WHERE id=?", (did,)).fetchone()["status"] == "failed"
    assert get_db().execute("SELECT status,error FROM documents WHERE id=?", (did,)).fetchone()["status"] == "failed"
    txt = Path(D) / "n.txt"
    txt.write_text("The council meets on the first Monday of every month at ten in the morning.\n\n" * 20, encoding="utf-8")
    r = ingest.ingest_file(str(txt), S)
    assert r["status"] == "ready"


def test_pymupdf_primary_extraction_and_page_numbers():
    import fitz  # PyMuPDF must be installed for Phase 1
    assert fitz.__version__
    r = parse_pdf(DIGITAL, ocr=None, use_ocr=False)
    assert r.n_pages == 6
    assert [p.page_no for p in r.pages] == [1, 2, 3, 4, 5, 6]
    assert all(p.method == "text" for p in r.pages)
    assert any("loan waiver" in p.text.lower() for p in r.pages)


def test_empty_scanned_pdf_detected_without_ocr():
    # scanned.pdf has no text layer; without OCR it should be marked empty/skipped, not silently ready with content
    r = parse_pdf(SCAN, ocr=None, use_ocr=False)
    assert r.n_pages == 2
    assert all(p.method in ("empty", "skipped") for p in r.pages)
    assert any("OCR is not available" in w or "no readable text layer" in w for w in r.warnings)


def test_duplicate_prevention_same_bytes():
    p = Path(D) / "dup.pdf"
    p.write_bytes(Path(DIGITAL).read_bytes())
    # Ensure clean state even if an earlier test left the same content behind.
    existing = get_db().execute("SELECT id FROM documents WHERE sha256=?", (ingest.sha256_file(str(p)),)).fetchone()
    if existing:
        ingest.delete_document(existing["id"])
    r1 = ingest.ingest_file(str(p), S, embed=False)
    r2 = ingest.ingest_file(str(p), S, embed=False)
    assert r1["status"] == "ready"
    assert r2["status"] == "duplicate"
    assert r1["document_id"] == r2["document_id"]
    ingest.delete_document(r1["document_id"])


from envguard import isolate  # noqa: E402

isolate(globals())
