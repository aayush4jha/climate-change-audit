"""PDF ingestion: extracts page-aware text + tables using PyMuPDF.

Returns page-aware records with text, tables, layout metadata, and optional
document identifiers. We keep tables separately so the chunker can preserve them
as atomic units.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from .table_reconstruct import is_financial_results_page, reconstruct_financial_table


@dataclass
#This is a data structure describing an image extracted from a PDF
class ImageRef:
    """A meaningful image extracted from a PDF page."""
    page: int                # 1-indexed
    index: int               # per-page index (0, 1, 2, ...)
    bytes: bytes             # raw image bytes
    ext: str                 # 'png', 'jpeg', 'jpg', 'webp'
    width: int
    height: int

    @property
    def mime(self) -> str:
        """MIME type implied by the image extension."""
        e = self.ext.lower()
        if e in ("jpg", "jpeg"): return "image/jpeg"
        if e == "webp": return "image/webp"
        return "image/png"

    @property
    def filename(self) -> str:
        """Stable filename derived from page and index, used for storage and citations."""
        return f"p{self.page:03d}_i{self.index:02d}.{self.ext}"


@dataclass
class Page:
    """One extracted page: text, tables, images and layout metadata.

    Tables are kept separate from text rather than inlined, so the chunker can
    treat them as atomic units instead of letting a splitter cut through rows.
    """
    page: int  # 1-indexed
    text: str
    tables: List[str] = field(default_factory=list)
    images: List[ImageRef] = field(default_factory=list)
    doc_id: str = ""
    section: str = ""
    layout: List[dict] = field(default_factory=list)
    # Emissions tables rebuilt from word positions where ruling-line table
    # detection missed or mangled them (see _layout_emission_tables). Used only
    # for metric rows, never chunked, so chunk ids are unaffected.
    layout_tables: List[str] = field(default_factory=list)


_WS = re.compile(r"[ \t]+")
_MULTI_NL = re.compile(r"\n{3,}")
_SECTION_RE = re.compile(r"^([A-Z][A-Za-z0-9&.,:/() \-]{4,90})$")


def _clean(text: str) -> str:
    """Normalise whitespace and strip artefacts from extracted text."""
    text = text.replace("\u00a0", " ")
    text = _WS.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def _extract_layout(page: fitz.Page) -> List[dict]:
    """Extract lightweight layout blocks from PyMuPDF's structured text dict."""
    blocks: List[dict] = []
    try:
        raw = page.get_text("dict", sort=True) or {}
    except Exception:
        return blocks

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines: List[str] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            txt = "".join(span.get("text", "") for span in spans).strip()
            if txt:
                lines.append(txt)
        text = _clean("\n".join(lines))
        if not text:
            continue
        blocks.append({
            "bbox": [round(float(v), 2) for v in block.get("bbox", [])[:4]],
            "text": text[:1000],
        })
    return blocks

# Which section does this page probably belong to?
def _guess_section(text: str, previous: str = "") -> str:
    """Best-effort section detection from prominent early lines."""
    lines = [ln.strip(" -:|") for ln in text.splitlines()[:12] if ln.strip()]
    for line in lines:
        if len(line) < 5 or len(line) > 90:
            continue
        if _SECTION_RE.match(line) and sum(ch.isalpha() for ch in line) >= 4:
            return line
        if line.isupper() and any(ch.isalpha() for ch in line):
            return line.title()
    return previous


def _merge_multirow_header(rows: List[List[str]], max_header_rows: int = 3) -> tuple[List[str], List[List[str]]]:
    """Detect and merge multi-row table headers into single compound column labels.

    Financial statement tables commonly have 2-3 header rows:
      Row 0: "Quarter Ended" | "Half Year Ended" | "Year Ended"  (group labels)
      Row 1: "30-09-2025"    | "30-06-2025"      | "31-03-2025"  (period dates)
      Row 2: "(Unaudited)"   | "(Unaudited)"     | "(Audited)"   (qualifiers)

    A row is a header row when it has NO financial values (4+-digit numbers or
    multi-decimal figures like '5,066.43' or '469.80').
    Date strings ('30-09-2025') and qualifiers ('(Unaudited)') count as header text.
    """
    _FIN_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{2,}")
    # A cell that is nothing but a number is data, even without thousands
    # separators ("2529576", "2.3" in BRSR tables) — unless it is a bare year,
    # which financial statements do use as column headers.
    _BARE_NUM = re.compile(r"^\(?-?\d[\d,]*(?:\.\d+)?\)?$")
    _YEAR = re.compile(r"^(?:19|20)\d{2}$")

    def _is_header_row(row: List[str]) -> bool:
        """Whether a row looks like part of a header rather than data."""
        filled = [(c or "").strip() for c in row if (c or "").strip()]
        if len(filled) >= 2 and filled == [str(i) for i in range(1, len(filled) + 1)]:
            return True                        # column-numbering row: "1 | 2 | 3 | 4"
        for cell in row:
            c = (cell or "").strip()
            if not c:
                continue
            if _FIN_NUM.search(c) or (_BARE_NUM.match(c) and not _YEAR.match(c)):
                return False
        return True

    if not rows:
        return [], []

    header_row_count = 1
    for i in range(1, min(max_header_rows, len(rows))):
        if _is_header_row(rows[i]):
            header_row_count = i + 1
        else:
            break

    if header_row_count == 1:
        return rows[0], rows[1:]

    width = max(len(r) for r in rows[:header_row_count])
    merged: List[str] = []
    for col_idx in range(width):
        parts = [
            rows[r][col_idx]
            for r in range(header_row_count)
            if col_idx < len(rows[r]) and rows[r][col_idx]
        ]
        merged.append(" ".join(parts) if parts else f"Column {col_idx + 1}")
    return merged, rows[header_row_count:]


# Some PDF generators embed TrueType subsets whose character codes are glyph
# indices, which for standard glyph ordering is the character minus 29: "Break"
# extracts as "%UHDN", "0.36" as "\x13\x11\x16\x19" (HCL Tech FY24). Digits,
# "," "." and space all land on control characters, which never occur in real
# text, so a span holding one is a candidate; the page is decoded only when a
# decoded candidate also reads as English, so another private encoding is
# never "decoded" into plausible-looking digits.
_SHIFT29_EVIDENCE = re.compile(r"\b(?:the|and|of|total|emissions?|scope|energy|water)\b", re.I)


def _is_shift29_candidate(text: str) -> bool:
    return (any(ord(c) < 0x20 and c not in "\t\n\r" for c in text)
            and all(ord(c) <= 0x61 or ord(c) > 0x7F for c in text))


def _unshift29(text: str) -> str:
    return "".join(chr(ord(c) + 29) if ord(c) <= 0x61 else c for c in text)


def _page_uses_shift29(texts: List[str]) -> bool:
    return any(_SHIFT29_EVIDENCE.search(_unshift29(t)) for t in texts if _is_shift29_candidate(t))


_FOOTNOTE_MARK = re.compile(r"^[\d*#†‡,]{1,3}$")


def _footnote_spans(spans: List[dict]) -> set:
    """ids of spans that are footnote markers glued to a number.

    Cipla prints "1,95,777" followed by a raised, smaller "24" (a footnote
    reference); rebuilding the cell from glyphs then reads "1,95,77724". A
    span is a marker when it is 1-3 digits/symbols, at most 80% of the size of
    a digit glyph that ends right where it starts, and raised above it. Only
    horizontal text is checked. "m³" and "CO₂" are untouched: the glyph before
    them is a letter.
    """
    digits = [(sp, ch) for sp in spans for ch in sp.get("chars", []) if ch["c"].isdigit()]
    marks = set()
    for sp in spans:
        text = "".join(ch["c"] for ch in sp.get("chars", [])).strip()
        if not _FOOTNOTE_MARK.match(text) or sp.get("_dir") != (1.0, 0.0):
            continue
        x0, y0, x1, y1 = sp["bbox"]
        for other, ch in digits:
            if other is sp or sp["size"] > 0.8 * other["size"]:
                continue
            bx0, by0, bx1, by1 = ch["bbox"]
            if (x0 - 2.0 <= bx1 <= x0 + 1.0 and min(y1, by1) > max(y0, by0)
                    and (y0 + y1) / 2 < (by0 + by1) / 2 - 0.1 * other["size"]):
                marks.add(id(sp))
                break
    return marks


def _page_glyphs(page: fitz.Page) -> List[tuple]:
    """Every glyph on the page as (centre_x, centre_y, char, line_key), in PDF span order.

    Text extraction reports coordinates on the unrotated page, while
    find_tables() reports table and cell boxes on the page as displayed. On a
    page with /Rotate (landscape BRSR tables, e.g. Infosys) the two disagree and
    every cell would collect the wrong glyphs, so glyph centres are mapped
    through the page's rotation matrix first. Footnote markers glued to a
    number are dropped (_footnote_spans).
    """
    out: List[tuple] = []
    try:
        raw = page.get_text("rawdict")
    except Exception:
        return out
    rot = page.rotation_matrix if page.rotation else None
    spans = []
    for b_no, block in enumerate(raw.get("blocks", [])):
        for l_no, line in enumerate(block.get("lines", [])):
            for span in line.get("spans", []):
                span["_dir"] = tuple(round(v, 3) for v in line.get("dir", (1.0, 0.0)))
                span["_key"] = (b_no, l_no)
                spans.append(span)
    span_text = {id(sp): "".join(ch["c"] for ch in sp.get("chars", [])) for sp in spans}
    if _page_uses_shift29(list(span_text.values())):
        for sp in spans:
            if _is_shift29_candidate(span_text[id(sp)]):
                for ch in sp.get("chars", []):
                    ch["c"] = _unshift29(ch["c"])
    try:
        marks = _footnote_spans(spans)
    except Exception:
        marks = set()
    for span in spans:
        if id(span) in marks:
            continue
        for ch in span.get("chars", []):
            x0, y0, x1, y1 = ch["bbox"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if rot is not None:
                pt = fitz.Point(cx, cy) * rot
                cx, cy = pt.x, pt.y
            out.append((cx, cy, ch["c"], span["_key"]))
    return out


def _glyph_table_rows(table, glyphs: List[tuple]) -> List[List[str]]:
    """Table cells rebuilt from glyphs whose centre lies inside each cell.

    find_tables().extract() assembles cell text its own way, and on some
    BRSR PDFs it splits a decimal point off its number ("7985999.42" comes out
    as "798599942\n.") and drops word spaces. The PDF's span order is correct,
    so cells are rebuilt from the page's glyphs instead. Using the glyph centre
    (not any overlap) stops text from a neighbouring cell bleeding in.
    Returns [] when no cell geometry is available, so the caller falls back.
    """
    if not glyphs or not getattr(table, "rows", None):
        return []
    tx0, ty0, tx1, ty1 = table.bbox
    inside_table = [g for g in glyphs if tx0 <= g[0] <= tx1 and ty0 <= g[1] <= ty1]
    rows: List[List[str]] = []
    for row in table.rows:
        cells: List[str] = []
        for bbox in row.cells:
            if not bbox:
                cells.append("")
                continue
            x0, y0, x1, y1 = bbox
            text, prev_line = "", None
            for cx, cy, c, line in inside_table:
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    if prev_line is not None and line != prev_line and not text.endswith(" "):
                        text += " "
                    text += c
                    prev_line = line
            cells.append(" ".join(text.split()))
        rows.append(cells)
    return rows if any(any(c for c in r) for r in rows) else []


_NUM_TOKEN = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])")


def _has_absorbed_rows(rows: List[List[str]]) -> bool:
    """A cell holding several numbers: rows the detector failed to separate."""
    return any(len(_NUM_TOKEN.findall(c or "")) >= 3 for r in rows for c in r[1:])


def _best_overlap(table, candidates) -> object | None:
    """The candidate table whose bbox overlaps `table`'s the most."""
    best, best_area = None, 0.0
    ax0, ay0, ax1, ay1 = table.bbox
    for c in candidates:
        bx0, by0, bx1, by1 = c.bbox
        area = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
        if area > best_area:
            best, best_area = c, area
    return best


def _merge_continuation_rows(rows: List[List[str]]) -> List[List[str]]:
    """Re-attach wrapped label lines that text-based row detection split off.

    A row with text only in its first cell, starting lower-case or with a
    closing bracket ("operations) (Kl/INR Lacs)"), continues the previous
    row's label — and often carries its unit, so it must not be dropped.
    """
    out: List[List[str]] = []
    for r in rows:
        first = (r[0] or "").strip() if r else ""
        only_first = first and not any((c or "").strip() for c in r[1:])
        if out and only_first and (first[0].islower() or first[0] in ")]"):
            out[-1][0] = f"{out[-1][0]} {first}".strip()
            continue
        out.append(list(r))
    return out


def _table_to_markdown(rows: List[List[str | None]]) -> str:
    """Convert a PyMuPDF table (list of rows) into a compact markdown table.

    Detects and merges multi-row headers so each column gets a compound label
    like 'Quarter Ended 30-09-2025 (Unaudited)' rather than just 'Quarter Ended'.
    """
    cleaned = [
        [(c or "").strip().replace("\n", " ") for c in row]
        for row in rows
        if row and any((c or "").strip() for c in row)
    ]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (width - len(r)) for r in cleaned]
    header, body = _merge_multirow_header(cleaned)
    md = "| " + " | ".join(header) + " |\n"
    md += "| " + " | ".join(["---"] * len(header)) + " |\n"
    for r in body:
        md += "| " + " | ".join(r) + " |\n"
    return md.strip()


# ------------------------------------------------- emissions tables from word positions

_LAYOUT_ANCHOR_RE = re.compile(r"\btotal\s+scope\s*[-–]?\s*[12]\b|\bscope\s*[-–]?\s*[12]\s+(?:ghg\s+)?emissions?\b", re.I)
# A row label starts with the metric itself, optionally after a bullet. Not
# after "(": "(Total Scope 1 and Scope 2 GHG emissions / Revenue)" is the
# formula line under an intensity label, not a new row.
_LAYOUT_ROW_START_RE = re.compile(r"^[•·*\-–\s]{0,3}(?:total\b|scope\s*[-–]?\s*[123]\b)", re.I)
_LAYOUT_STOP_RE = re.compile(r"^\W{0,3}(?:note\b|leadership\s+indicators|\d{1,2}\s*[.)]\s+[A-Z])", re.I)
_LAYOUT_UNIT_HDR_RE = re.compile(r"^(?:please\s+specify\s+)?(?:units?|uom|unit\s+of\s+measure(?:ment)?)\b", re.I)
_LAYOUT_FY_WORD_RE = re.compile(r"(?:current|previous)\s+(?:financial\s+)?year", re.I)


def _layout_lines(page: fitz.Page) -> List[List[dict]]:
    """Words grouped into visual lines, then into cells split at wide gaps.

    Returns lines top to bottom; each line is a list of cells
    {x0, x1, y, h, text} left to right. Coordinates are on the page as
    displayed (rotation applied), like find_tables().
    """
    try:
        words = page.get_text("words")
    except Exception:
        return []
    rot = page.rotation_matrix if page.rotation else None
    shifted = _page_uses_shift29([w[4] for w in words])
    items = []
    for w in words:
        r = fitz.Rect(w[:4])
        if rot is not None:
            r = r * rot
        text = _unshift29(w[4]) if shifted and _is_shift29_candidate(w[4]) else w[4]
        if r.height <= 0 or not text.strip():
            continue
        items.append((r.x0, r.y0, r.x1, r.y1, " ".join(text.split())))
    items.sort(key=lambda t: ((t[1] + t[3]) / 2, t[0]))
    lines: List[List[tuple]] = []
    for it in items:
        yc, h = (it[1] + it[3]) / 2, it[3] - it[1]
        if lines:
            last = lines[-1]
            lyc = sum((t[1] + t[3]) / 2 for t in last) / len(last)
            lh = min(t[3] - t[1] for t in last)
            if abs(yc - lyc) <= 0.45 * min(h, lh):
                last.append(it)
                continue
        lines.append([it])
    out: List[List[dict]] = []
    for ln in lines:
        ln.sort(key=lambda t: t[0])
        h = sorted(t[3] - t[1] for t in ln)[len(ln) // 2]
        gap = max(3.0, 0.6 * h)
        cells: List[dict] = []
        for x0, y0, x1, y1, txt in ln:
            if cells and x0 - cells[-1]["x1"] <= gap:
                cells[-1]["x1"] = max(cells[-1]["x1"], x1)
                cells[-1]["text"] += " " + txt
                cells[-1]["words"].append((x0, txt))
            else:
                cells.append({"x0": x0, "x1": x1, "y": (y0 + y1) / 2, "h": h, "text": txt, "words": [(x0, txt)]})
        out.append(cells)
    return out


def _is_fy_header_cell(text: str) -> bool:
    from .brsr import normalize_fiscal_year
    t = text.strip()
    return len(t) <= 40 and bool(normalize_fiscal_year(t) or _LAYOUT_FY_WORD_RE.search(t))


def _layout_emission_tables(page: fitz.Page, lines: List[List[dict]] | None = None) -> List[str]:
    """BRSR Principle 6 GHG tables rebuilt from word positions, as markdown.

    For pages where find_tables() saw no table (no ruling lines, Bajaj Auto) or
    merged its columns (Maruti). Deliberately narrow and conservative:

    - a table starts at a header line holding two or more fiscal-year cells
      ("FY 2022-23", "Fiscal 2024", "Current Financial Year") found within a few
      lines above a "Total Scope 1/2 ..." label; no header, no table;
    - value columns are the header's year cells; a number belongs to the
      column whose centre is nearest, and only within 0.6 x column spacing;
    - a row starts at a label line beginning "Total ..." or "Scope N ...";
      wrapped label and unit lines join the row above. A column that collects
      two figures for one row is left as text, so parse_number() rejects it
      rather than picking one;
    - only the first row of each metric is kept (a later "Scope 1" breakdown
      row can never stand in for a missing total);
    - the table ends at "Note", the next numbered question, a new year header
      or a vertical gap;
    - a header that repeats a year (Standalone | Consolidated column groups)
      is skipped: which group is the reporting entity is not decidable here.

    The rows then go through climate.extract_metric_rows like any other table.
    """
    from .climate import classify_metric

    lines = _layout_lines(page) if lines is None else lines
    tables: List[str] = []
    consumed = -1
    for ai, anchor in enumerate(lines):
        if ai <= consumed:
            continue
        start = next((c for c in anchor if _LAYOUT_ANCHOR_RE.search(c["text"])
                      and _LAYOUT_ROW_START_RE.search(c["text"])), None)
        if start is None:
            continue
        # The label column's left edge; text further left (the other column
        # of a two-column page) is not part of the table.
        left = start["x0"] - 15
        # Year header: nearest line above (within 10 lines) with >= 2 year
        # cells to the right of the label.
        def fy_cells_of(line):
            return [c for c in line if c["x0"] > start["x0"] and _is_fy_header_cell(c["text"])]
        # The search does not cross a "Note" or numbered-question line: a header
        # above one belongs to another table.
        hi = None
        for j in range(ai - 1, max(-1, ai - 11), -1):
            if len(fy_cells_of(lines[j])) >= 2:
                hi = j
                break
            if lines[j] and _LAYOUT_STOP_RE.search(lines[j][0]["text"]):
                break
        if hi is None or hi <= consumed:
            continue
        fy_cells = fy_cells_of(lines[hi])
        if len({" ".join(c["text"].lower().split()) for c in fy_cells}) < len(fy_cells):
            # A year repeats: column groups (Standalone | Consolidated) whose
            # group labels the rebuild cannot tie to the entity. Skip.
            consumed = ai
            continue
        centres = [(c["x0"] + c["x1"]) / 2 for c in fy_cells]
        spacing = min(b - a for a, b in zip(centres, centres[1:]))
        if spacing <= 0:
            continue
        reach = 0.6 * spacing
        right = centres[-1] + reach
        # Unit column: a "Unit"/"UoM" header cell on the year line or just above it.
        unit_x = None
        for j in range(hi, max(-1, hi - 3), -1):
            if fy_cells[0]["y"] - lines[j][0]["y"] > 3 * fy_cells[0]["h"]:
                break
            u = next((c for c in lines[j] if _LAYOUT_UNIT_HDR_RE.match(c["text"].strip())
                      and start["x0"] < c["x0"] < centres[0] - reach), None)
            if u:
                unit_x = u["x0"]
                break
        unit_split = (left + unit_x) / 2 if unit_x is not None else None

        # Pass 1: the table's lines, up to the first stop line.
        body: List[tuple] = []
        prev_y = fy_cells[0]["y"]
        last = hi
        for j in range(hi + 1, min(len(lines), hi + 60)):
            cells = [c for c in lines[j] if left <= c["x0"] and c["x1"] <= right + 0.5 * spacing]
            if not cells:
                continue
            h = cells[0]["h"]
            if j > ai and (_LAYOUT_STOP_RE.search(cells[0]["text"]) or cells[0]["y"] - prev_y > 3.5 * h
                           or sum(_is_fy_header_cell(c["text"]) for c in cells) >= 2):
                break
            prev_y = cells[0]["y"]
            last = j
            body.append((j, cells))

        def is_value(c) -> int | None:
            xc = (c["x0"] + c["x1"]) / 2
            k = min(range(len(centres)), key=lambda i: abs(centres[i] - xc))
            return k if abs(centres[k] - xc) <= reach and c["x0"] >= centres[0] - reach - 5 else None

        def is_unit(c) -> bool:
            return (unit_split is not None and c["x0"] >= unit_split
                    and (c["x0"] + c["x1"]) / 2 < centres[0] - reach)

        # The unit column's left edge, from cells that stand alone in it
        # (often left of a centred "Unit" header).
        unit_left = min((c["x0"] for _, cells in body for c in cells if is_value(c) is None and is_unit(c)),
                        default=unit_x)

        # Pass 2: rows.
        rows: List[dict] = []
        for j, cells in body:
            label, unit, vals = [], [], [[] for _ in centres]
            for c in cells:
                k = is_value(c)
                if k is not None:
                    vals[k].append(c["text"])
                elif is_unit(c):
                    unit.append(c["text"])
                elif unit_left is not None and c["x0"] < unit_left - 5 < c["x1"] and any(
                        abs(x - unit_left) <= 3 for x, _ in c["words"][1:]):
                    # Label and unit run together with a single space ("...into
                    # CO2, Metric tonnes of CO2"): split where the unit column starts.
                    k = next(i for i in range(1, len(c["words"])) if abs(c["words"][i][0] - unit_left) <= 3)
                    label.append(" ".join(t for _, t in c["words"][:k]))
                    unit.append(" ".join(t for _, t in c["words"][k:]))
                else:
                    label.append(c["text"])
            text = " ".join(label)
            if j < ai:
                continue            # lines between the header and the first row
            if _LAYOUT_ROW_START_RE.search(text) or not rows:
                rows.append({"label": [], "unit": [], "vals": [[] for _ in centres]})
            row = rows[-1]
            row["label"] += label
            row["unit"] += unit
            for k, v in enumerate(vals):
                row["vals"][k] += v
        consumed = last
        seen, kept = set(), []
        for r in rows:
            label = " ".join(" ".join(r["label"]).split())
            metric = classify_metric(label)
            if not metric or metric in seen:
                continue
            seen.add(metric)
            kept.append([label, " ".join(r["unit"])] + [" ".join(v) for v in r["vals"]])
        if not kept:
            continue
        header = ["Parameter", "Unit"] + [c["text"] for c in fy_cells]
        md = [header, ["---"] * len(header)] + kept
        tables.append("\n".join("| " + " | ".join(x.replace("|", "/") for x in r) + " |" for r in md))
    return tables


def _extract_images(doc: fitz.Document, page: fitz.Page, page_no: int) -> List[ImageRef]:
    """Extract embedded images from a page, filtering out junk."""
    from . import vision  # local import to avoid cycle / cost on import
    out: List[ImageRef] = []
    seen_xrefs: set[int] = set()
    try:
        for idx, info in enumerate(page.get_images(full=True)):
            xref = info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                pix = doc.extract_image(xref)
            except Exception:
                continue
            data = pix.get("image")
            ext  = pix.get("ext") or "png"
            w    = pix.get("width") or 0
            h    = pix.get("height") or 0
            if not data:
                continue
            if not vision.is_meaningful_image(w, h, len(data)):
                continue
            out.append(ImageRef(page=page_no, index=len(out),
                                bytes=data, ext=ext, width=w, height=h))
    except Exception:
        # PDFs with weird image streams can throw; not fatal.
        pass
    return out


def extract_pdf(pdf_path: str | Path, *, with_images: bool = True, doc_id: str = "") -> List[Page]:
    """Extract page-by-page text, tables, and (optionally) images from a PDF."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    pages: List[Page] = []
    doc = fitz.open(pdf_path)
    if os.environ.get("OCR_FALLBACK", "").strip().lower() in ("1", "true", "yes", "on"):
        # Opt-in: swap in a copy with an invisible OCR text layer on pages that
        # have none (vector-outline glyphs, scans). Off by default; see src/ocr.py.
        from . import ocr
        doc = ocr.maybe_ocr_document(pdf_path, doc)
    current_section = ""
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=True) or ""
            text = _clean(text)
            layout = _extract_layout(page)
            current_section = _guess_section(text, current_section)

            tables: List[str] = []
            try:
                tabs = page.find_tables()
                page_chars = _page_glyphs(page) if tabs.tables else []
                text_tables = None
                for t in tabs:
                    try:
                        rows = _glyph_table_rows(t, page_chars) or t.extract()
                        if _has_absorbed_rows(rows):
                            # Missing horizontal rules: data rows were swallowed
                            # into one cell. Re-detect rows from text alignment.
                            if text_tables is None:
                                text_tables = page.find_tables(horizontal_strategy="text").tables
                            alt = _best_overlap(t, text_tables)
                            alt_rows = _merge_continuation_rows(_glyph_table_rows(alt, page_chars)) if alt else []
                            if alt_rows and not _has_absorbed_rows(alt_rows):
                                rows = alt_rows
                    except Exception:
                        continue
                    md = _table_to_markdown(rows)
                    if md and len(md) > 30:
                        tables.append(md)
            except Exception:
                pass

            # --- Bounding-box table reconstruction fallback ---
            # Financial statement pages (P&L, Balance Sheet) often have
            # complex multi-column layouts that neither OpenDataLoader nor
            # PyMuPDF's find_tables() can detect.  When that happens the
            # numbers end up as flat text and lose their row-column
            # associations, producing wrong answers.  Use the spatial
            # positions of text blocks to reconstruct the table.
            if is_financial_results_page(text):
                try:
                    page_dict = page.get_text("dict", sort=True)
                    reconstructed = reconstruct_financial_table(page_dict, text)
                    if reconstructed and len(reconstructed) > 100:
                        # Replace any garbled PyMuPDF tables with the
                        # reconstructed one, which has correct column
                        # alignment.
                        tables = [reconstructed]
                except Exception:
                    pass  # keep whatever PyMuPDF found

            layout_tables: List[str] = []
            if _LAYOUT_ANCHOR_RE.search(text):
                try:
                    layout_tables = _layout_emission_tables(page)
                except Exception:
                    pass

            images = _extract_images(doc, page, i) if with_images else []
            pages.append(Page(
                page=i,
                text=text,
                tables=tables,
                images=images,
                doc_id=doc_id,
                section=current_section,
                layout=layout,
                layout_tables=layout_tables,
            ))
    finally:
        doc.close()
    return pages
