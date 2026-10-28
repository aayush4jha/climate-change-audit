"""OCR fallback (src/ocr.py) and its opt-in hook in src/ingest.extract_pdf.

Run from rag_app/:  python -m pytest tests/test_ocr.py -q
OCR tests are skipped when the tesseract binary is not installed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import ocr  # noqa: E402
from src.ingest import extract_pdf  # noqa: E402

_LINES = ["Total Scope 1 emissions 12345", "Total Scope 2 emissions 67890"]
needs_tesseract = pytest.mark.skipif(not ocr.available(), reason="tesseract not installed")


def _text_pdf() -> fitz.Document:
    doc = fitz.open()
    page = doc.new_page()
    for k, line in enumerate(_LINES):
        page.insert_text((72, 100 + 40 * k), line, fontsize=20)
    return doc


def _scanned_pdf(path: Path) -> Path:
    """A page whose only content is a raster image of the text (no text layer)."""
    src = _text_pdf()
    png = src[0].get_pixmap(dpi=200).tobytes("png")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=png)
    doc.save(path)
    return path


def test_page_classification(tmp_path):
    assert not ocr.page_needs_ocr(_text_pdf()[0])
    assert not ocr.page_needs_ocr(fitz.open().new_page())  # blank: nothing to OCR
    scanned = fitz.open(_scanned_pdf(tmp_path / "scan.pdf"))
    assert ocr.pages_needing_ocr(scanned) == [0]


def test_hook_is_noop_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("OCR_FALLBACK", raising=False)
    monkeypatch.setenv("OCR_CACHE_DIR", str(tmp_path / "cache"))
    pdf = _scanned_pdf(tmp_path / "scan.pdf")
    doc = fitz.open(pdf)
    assert ocr.maybe_ocr_document(pdf, doc) is doc
    assert extract_pdf(pdf, with_images=False)[0].text.strip() == ""
    assert not (tmp_path / "cache").exists()


@needs_tesseract
def test_ocr_copy_and_ingest_hook(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("OCR_CACHE_DIR", str(cache))
    pdf = _scanned_pdf(tmp_path / "scan.pdf")

    res = ocr.build_ocr_pdf(pdf)
    assert res is not None and res.ocr_pages == [1] and res.pages_with_text == 0  # < 20 words
    assert res.words_inserted >= 8
    layer = fitz.open(res.output)[0].get_text()
    assert "Scope" in layer and "12345" in layer and "67890" in layer
    assert "12345" in (Path(res.text_dir) / "p001.txt").read_text()

    monkeypatch.setenv("OCR_FALLBACK", "1")
    text = extract_pdf(pdf, with_images=False)[0].text
    assert "Total Scope 1 emissions" in text and "12345" in text


@needs_tesseract
def test_text_pdf_needs_no_ocr(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_CACHE_DIR", str(tmp_path))
    pdf = tmp_path / "text.pdf"
    _text_pdf().save(pdf)
    assert ocr.build_ocr_pdf(pdf) is None
