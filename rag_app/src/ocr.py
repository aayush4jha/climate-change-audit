"""OCR fallback for PDF pages without a usable text layer.

Some BRSR PDFs are exported with every glyph converted to vector outlines
(HDFC Bank / Tech Mahindra FY23 entirely; HCLTech FY23 and IndiGo FY24 for
most table cells). PyMuPDF finds no text there, so no chunks, claims or
emissions metrics come out of those pages.

This module renders such pages, runs Tesseract (CPU, via its CLI; no Python
binding needed) and writes the recognised words back into a copy of the PDF
as an *invisible* text layer (render mode 3) at the recognised positions. The
original vector content -- including table rulings -- is kept, so the normal
extraction path (``find_tables``, glyph-based table rows, layout emission
tables) runs unchanged on the copy.

Opt-in only. ``src.ingest.extract_pdf`` calls :func:`maybe_ocr_document` when
``OCR_FALLBACK=1``, and ``src.chunker.chunk_pdf`` then hands the same copy
to OpenDataLoader (see :func:`cached_copy`). With the variable unset nothing
here is imported and behaviour is identical to before. Rotated pages are not
handled (none of the affected reports have any).

OCR'd copies are cached under ``data/ocr/<sha1-12 of source bytes>.pdf`` so a
re-index does not re-run Tesseract. The cache key is the source hash, which is
also what ``service.ingest_pdf`` uses for doc ids, so a cached copy built from
``data/raw/brsr/X.pdf`` is found again when the same bytes arrive as
``storage/<doc_id>/source.pdf``.

Build copies ahead of time (no indexing):

    python -m src.ocr data/raw/brsr/TECHM/BRSR_2022-23.pdf ...
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Sequence

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT / "data" / "ocr"

# Page classification thresholds (see page_needs_ocr).
_MIN_WORDS = 30          # fewer words than this: treat as no text layer
_OUTLINE_DRAWINGS = 800  # many vector paths ...
_OUTLINE_RATIO = 4       # ... and fewer than drawings/ratio words: glyphs are outlines


def enabled() -> bool:
    """True when the OCR fallback is switched on (env var OCR_FALLBACK=1)."""
    return os.environ.get("OCR_FALLBACK", "").strip().lower() in ("1", "true", "yes", "on")


def tesseract_path() -> Optional[str]:
    """Path to the tesseract binary, or None if it is not installed."""
    return os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")


def available() -> bool:
    return tesseract_path() is not None


def cache_dir() -> Path:
    return Path(os.environ.get("OCR_CACHE_DIR") or DEFAULT_CACHE_DIR)


def source_hash(pdf_bytes: bytes) -> str:
    """Same 12-hex SHA1 prefix that service.ingest_pdf uses in doc ids."""
    return hashlib.sha1(pdf_bytes).hexdigest()[:12]


# ------------------------------------------------------------------ detection

def page_needs_ocr(page: fitz.Page) -> bool:
    """True if the page has no usable text layer.

    Either (a) almost no extractable words, or (b) a drawing-heavy page whose
    word count is tiny relative to its vector paths -- the signature of text
    converted to outlines, where only a few headers survived as real text.
    """
    if page.rotation:
        return False  # see add_text_layer
    n_words = len(page.get_text("words"))
    if n_words < _MIN_WORDS:
        # A truly blank page (no drawings, no images) has nothing to OCR.
        return bool(page.get_drawings() or page.get_images())
    if n_words >= 1000:
        return False
    n_drawings = len(page.get_drawings())
    return n_drawings > _OUTLINE_DRAWINGS and n_words < n_drawings / _OUTLINE_RATIO


def pages_needing_ocr(doc: fitz.Document) -> List[int]:
    """0-based indices of pages that need OCR."""
    return [i for i, p in enumerate(doc) if page_needs_ocr(p)]


# ------------------------------------------------------------------ OCR engine

@dataclass
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float
    line: tuple = ()   # tesseract (block, paragraph, line) id


def ocr_image(png_bytes: bytes, *, lang: str = "eng", psm: int = 11) -> List[Word]:
    """Run tesseract on a PNG and return words in pixel coordinates.

    psm 11 ("sparse text") suits table-heavy BRSR pages better than full-page
    layout analysis: cells are recognised individually instead of being merged
    into paragraphs across column boundaries.
    """
    exe = tesseract_path()
    if not exe:
        raise RuntimeError("tesseract not found (brew install tesseract)")
    with tempfile.TemporaryDirectory() as td:
        img = Path(td) / "page.png"
        img.write_bytes(png_bytes)
        env = dict(os.environ, OMP_THREAD_LIMIT=os.environ.get("OMP_THREAD_LIMIT", "1"))
        proc = subprocess.run(
            [exe, str(img), "stdout", "-l", lang, "--psm", str(psm), "tsv"],
            capture_output=True, text=True, env=env, timeout=600,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract failed: {proc.stderr.strip()[:300]}")
    words: List[Word] = []
    reader = csv.DictReader(io.StringIO(proc.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        text = (row.get("text") or "").strip()
        if not text or row.get("level") != "5":
            continue
        try:
            conf = float(row["conf"])
            x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        except (KeyError, TypeError, ValueError):
            continue
        if conf < 0:
            continue
        key = tuple(row.get(k) for k in ("block_num", "par_num", "line_num"))
        words.append(Word(x, y, x + w, y + h, text, conf, key))
    # Give every word its line's vertical extent: word boxes differ by
    # ascenders/descenders, and uneven boxes would scatter one printed line
    # over several text lines once inserted.
    extent: dict = {}
    for w in words:
        y0, y1 = extent.get(w.line, (w.y0, w.y1))
        extent[w.line] = (min(y0, w.y0), max(y1, w.y1))
    for w in words:
        w.y0, w.y1 = extent[w.line]
    return words


def _invert_dark_boxes(page: fitz.Page, pix: fitz.Pixmap, zoom: float) -> int:
    """Invert dark filled rectangles (table header bands) in the rendered image.

    Tesseract binarises globally and loses white-on-dark text -- in BRSR
    tables that is typically the current-FY column header, without which no
    value can be assigned to a fiscal year. Only plain rectangle fills are
    touched; outlined glyphs are curve paths and are left alone.
    """
    n = 0
    m = fitz.Matrix(zoom, zoom)
    for d in page.get_drawings():
        fill, r = d.get("fill"), d["rect"]
        if not fill or not all(it[0] in ("re", "qu") for it in d["items"]):
            continue
        lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2] if len(fill) == 3 else fill[0]
        if lum < 0.5 and 6 < r.height < 80 and r.width > 15:
            box = fitz.IRect(r * m) & pix.irect
            if not box.is_empty:
                pix.invert_irect(box)
                n += 1
    return n


def ocr_page_words(page: fitz.Page, *, dpi: int = 300, min_conf: float = 30.0) -> List[Word]:
    """OCR a page; return words in *display* page coordinates (points)."""
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    _invert_dark_boxes(page, pix, dpi / 72.0)
    scale = 72.0 / dpi
    out = []
    for w in ocr_image(pix.tobytes("png")):
        if w.conf < min_conf:
            continue
        out.append(Word(w.x0 * scale, w.y0 * scale, w.x1 * scale, w.y1 * scale, w.text, w.conf, w.line))
    return out


# ------------------------------------------------------------------ text layer

def _overlaps_existing(r: fitz.Rect, existing: Sequence[fitz.Rect], frac: float = 0.3) -> bool:
    area = r.get_area() or 1.0
    for e in existing:
        inter = r & e
        if not inter.is_empty and inter.get_area() / area > frac:
            return True
    return False


def add_text_layer(page: fitz.Page, words: Sequence[Word]) -> tuple[int, str]:
    """Insert OCR words as invisible text; skip words already present as real text.

    Returns (words inserted, plain OCR text of the page in reading order).
    """
    if page.rotation:
        # Not needed for the current corpus (no rotated outline pages) and
        # TextWriter would write the layer at the wrong orientation.
        return 0, ""
    existing = [fitz.Rect(w[:4]) for w in page.get_text("words")]
    inserted = 0
    font = fitz.Font("helv")
    # One TextWriter per page: per-word insert_text() calls rewrite the page's
    # content stream each time and get quadratically slow on 400-word pages.
    writer = fitz.TextWriter(page.rect)
    for w in words:
        r = fitz.Rect(w.x0, w.y0, w.x1, w.y1)
        if r.is_empty or _overlaps_existing(r, existing):
            continue
        # One font size per printed line (from the line height) so MuPDF
        # keeps the line's words together; each word starts at its recognised
        # x position, which is what table-cell assignment relies on.
        fs = max(2.0, r.height / (font.ascender - font.descender))
        baseline = r.y1 + font.descender * fs
        # Helvetica's advance widths differ from the source font, so place each
        # character at its proportional position inside the recognised box
        # rather than letting the word overrun into the next table cell.
        natural = font.text_length(w.text, fontsize=fs) or 1.0
        stretch = min(1.0, r.width / natural)  # compress only: gaps would read as spaces
        try:
            x = 0.0
            for ch in w.text:
                writer.append(fitz.Point(r.x0 + x * stretch, baseline), ch, font=font, fontsize=fs)
                x += font.text_length(ch, fontsize=fs)
            inserted += 1
        except Exception:
            continue
    if inserted:
        # Some producers leave the graphics state (CTM) altered at the end of
        # the content stream; without q/Q wrapping the new text would land
        # mirrored or shifted.
        if not page.is_wrapped:
            page.wrap_contents()
        writer.write_text(page, render_mode=3)
    lines: dict = {}
    for w in words:
        lines.setdefault(w.line or (w.y0, w.y1), []).append(w)
    ordered = sorted(lines.values(), key=lambda ws: (round(ws[0].y0 / 4), min(x.x0 for x in ws)))
    text = "\n".join(" ".join(x.text for x in sorted(ws, key=lambda x: x.x0)) for ws in ordered)
    return inserted, text


@dataclass
class OcrResult:
    source: str
    sha: str
    pages: int
    ocr_pages: List[int]          # 1-based pages that were OCR'd
    pages_with_text: int          # of those, pages where OCR found >= 20 words
    words_inserted: int
    output: str
    text_dir: str


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)  # mkstemp creates 0600
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def build_ocr_pdf(src: str | Path, *, out_dir: Optional[Path] = None, dpi: int = 300,
                  force: bool = False, log=None) -> Optional[OcrResult]:
    """Write an OCR'd copy of ``src`` (only pages needing OCR are touched).

    Output: ``<out_dir>/<sha>.pdf`` plus per-page OCR text in
    ``<out_dir>/<sha>_text/p###.txt`` and ``<sha>.json`` with stats.
    Returns None if no page needs OCR.
    """
    src = Path(src)
    data = src.read_bytes()
    sha = source_hash(data)
    out_dir = Path(out_dir or cache_dir())
    out_pdf = out_dir / f"{sha}.pdf"
    meta_path = out_dir / f"{sha}.json"
    if out_pdf.exists() and meta_path.exists() and not force:
        return OcrResult(**json.loads(meta_path.read_text()))

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        todo = pages_needing_ocr(doc)
        if not todo:
            return None
        text_dir = out_dir / f"{sha}_text"
        inserted_total, with_text = 0, 0
        for n, i in enumerate(todo, 1):
            page = doc[i]
            words = ocr_page_words(page, dpi=dpi)
            inserted, text = add_text_layer(page, words)
            inserted_total += inserted
            if len(words) >= 20:
                with_text += 1
            _atomic_write_text(text_dir / f"p{i + 1:03d}.txt", text + "\n")
            if log:
                log(f"  {src.name} p{i + 1}: {len(words)} words ocr'd, {inserted} inserted ({n}/{len(todo)})")
        pdf_bytes = doc.tobytes(garbage=1, deflate=True)
    finally:
        doc.close()
    _atomic_write_bytes(out_pdf, pdf_bytes)
    res = OcrResult(source=str(src), sha=sha, pages=len(fitz.open(stream=pdf_bytes, filetype="pdf")),
                    ocr_pages=[i + 1 for i in todo], pages_with_text=with_text,
                    words_inserted=inserted_total, output=str(out_pdf), text_dir=str(text_dir))
    _atomic_write_text(meta_path, json.dumps(asdict(res), indent=1))
    return res


# ------------------------------------------------------------------ ingest hook

def cached_copy(pdf_path: str | Path) -> Optional[Path]:
    """The OCR'd copy of ``pdf_path`` if OCR_FALLBACK=1 and one is cached, else None.

    Used by the chunker so OpenDataLoader parses the same text layer that
    extract_pdf used (extract_pdf builds the copy first during ingestion).
    """
    if not enabled():
        return None
    try:
        cached = cache_dir() / f"{source_hash(Path(pdf_path).read_bytes())}.pdf"
    except OSError:
        return None
    return cached if cached.exists() else None


def maybe_ocr_document(pdf_path: str | Path, doc: fitz.Document) -> fitz.Document:
    """Ingestion hook: return an OCR'd document to extract from, or ``doc`` unchanged.

    Only acts when OCR_FALLBACK=1 and some page lacks a text layer. Uses the
    cached copy if present; otherwise builds it (requires tesseract). Any
    failure falls back to the original document.
    """
    if not enabled():
        return doc
    try:
        data = Path(pdf_path).read_bytes()
        cached = cache_dir() / f"{source_hash(data)}.pdf"
        if not cached.exists():
            if not pages_needing_ocr(doc):
                return doc
            if not available():
                print(f"[ocr] {pdf_path}: pages lack a text layer but tesseract is missing", file=sys.stderr)
                return doc
            build_ocr_pdf(pdf_path)
        if cached.exists():
            ocr_doc = fitz.open(cached)
            if len(ocr_doc) == len(doc):
                doc.close()
                return ocr_doc
            ocr_doc.close()
    except Exception as e:  # never let OCR break ingestion
        print(f"[ocr] {pdf_path}: OCR fallback failed: {e}", file=sys.stderr)
    return doc


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Build OCR'd text-layer copies of PDFs into data/ocr/.")
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if not available():
        print("tesseract not found", file=sys.stderr)
        return 1
    for p in args.pdfs:
        res = build_ocr_pdf(p, out_dir=Path(args.out_dir) if args.out_dir else None,
                            dpi=args.dpi, force=args.force, log=print)
        if res is None:
            print(f"{p}: text layer present on every page, nothing to do")
        else:
            print(f"{p}: {len(res.ocr_pages)} pages OCR'd, {res.pages_with_text} with text, "
                  f"{res.words_inserted} words inserted -> {res.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
