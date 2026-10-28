"""BRSR structure: section tracking and report metadata.

SEBI's Business Responsibility and Sustainability Report has a fixed layout:

  Section A   General Disclosures             (company identity, CIN, FY)
  Section B   Management and Process Disclosures
  Section C   Principle-wise Performance Disclosure, Principles 1-9

Principle 6 (Environment) holds the energy, Scope 1/2 emissions, water and waste
tables, so knowing that a chunk sits inside Principle 6 is what lets a bare
"Total Scope 1 emissions" row be read correctly and lets later stages pull every
emissions table from a report without searching for it.

Why a separate pass instead of extending the heading tracker in chunker.py:
  The chunker locks a page's section to its first heading, which is right for
  a sub-heading ("Essential Indicators") and wrong for a Principle that runs
  across twenty pages. assign_brsr_sections() walks chunks in reading order and
  carries the BRSR position forward across pages, independent of the per-page
  heading.

False positives it guards against:
  - The table of contents and Section B's policy matrix name every principle.
    A chunk that mentions three or more distinct principles or sections is
    treated as an overview and does not move the position.
  - Cross-references ("as disclosed under Principle 9") sit mid-sentence. Only a
    marker at the start of a line, or one of the fixed principle statements,
    counts as a heading.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

PRINCIPLE_NAMES: Dict[int, str] = {
    1: "Ethics, Transparency and Accountability",
    2: "Sustainable and Safe Goods and Services",
    3: "Employee Well-being",
    4: "Stakeholder Responsiveness",
    5: "Human Rights",
    6: "Environment",
    7: "Responsible Public Policy Advocacy",
    8: "Inclusive Growth and Equitable Development",
    9: "Consumer Responsibility",
}

SECTION_NAMES: Dict[str, str] = {
    "A": "General Disclosures",
    "B": "Management and Process Disclosures",
    "C": "Principle-wise Performance Disclosure",
}

# Distinctive fragments of the fixed NGRBC principle statements SEBI prescribes.
_PRINCIPLE_STATEMENTS: Dict[int, str] = {
    1: r"govern\s+themselves\s+with\s+integrity",
    2: r"provide\s+goods\s+and\s+services\s+in\s+a\s+manner\s+that\s+is\s+sustainable\s+and\s+safe",
    3: r"respect\s+and\s+promote\s+the\s+well[\s-]*being\s+of\s+all\s+employees",
    4: r"respect\s+the\s+interests\s+of\s+and\s+be\s+responsive\s+to\s+all\s+its\s+stakeholders",
    5: r"should\s+respect\s+and\s+promote\s+human\s+rights",
    6: r"protect\s+and\s+restore\s+the\s+environment",
    7: r"influencing\s+public\s+and\s+regulatory\s+policy",
    8: r"promote\s+inclusive\s+growth\s+and\s+equitable\s+development",
    9: r"provide\s+value\s+to\s+their\s+consumers\s+in\s+a\s+responsible\s+manner",
}
_STATEMENT_RES = {n: re.compile(p, re.IGNORECASE) for n, p in _PRINCIPLE_STATEMENTS.items()}

_LINE_PRINCIPLE_RE = re.compile(r"^\W{0,3}(?:\d{1,2}[.)]\s*)?principle\s*(?:no\.?\s*)?([1-9])\b", re.IGNORECASE | re.MULTILINE)
_LINE_SECTION_RE = re.compile(
    r"^\W{0,3}(?:\d{1,2}[.)]\s*)?section\s*([abc])\s*[:\-–—.]?\s*"
    r"(general\s+disclosures?|management\s+and\s+process|principle[\s-]*wise)",
    re.IGNORECASE | re.MULTILINE,
)
_ANY_PRINCIPLE_RE = re.compile(r"\bprinciple\s*([1-9])\b", re.IGNORECASE)
_ANY_SECTION_RE = re.compile(r"\bsection\s*([abc])\b\s*[:\-–—.]?\s*(?=general|management|principle)", re.IGNORECASE)

_BRSR_TITLE_RE = re.compile(r"business\s+responsibility\s*(?:&|and)\s*sustainability\s+report", re.IGNORECASE)
_CIN_RE = re.compile(r"\b([LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6})\b")
_ENTITY_NAME_RE = re.compile(
    r"name\s+of\s+(?:the\s+)?listed\s+entity\s*[:|\-]?\s*\|?\s*([^\n|]{3,120})", re.IGNORECASE,
)
_REPORTING_FY_RE = re.compile(
    # parsers split this label across table cells ("reporting is | being done")
    r"financial\s+year\s+for\s+which\s+reporting[^0-9]{0,60}?"
    r"((?:FY\s*)?\d{2,4}\s*[-–/]\s*\d{2,4}|FY\s*\d{2,4})",
    re.IGNORECASE,
)
# A single year names the year the FY ends: "FY24", "FY 2024", "FY-2024",
# "FY’23" (curly apostrophe), "F.Y. 2024", "Fiscal 2024" (Infosys and others).
_FY_RE = re.compile(
    r"(?:FY\s*)?((?:19|20)?\d{2})\s*[-–/]\s*((?:19|20)?\d{2})"
    r"|(?:\bF\.?Y\.?|\bfiscal(?:\s+year)?)\s*[-–'’‘:.]?\s*((?:19|20)?\d{2})\b",
    re.IGNORECASE,
)


def code_label(code: str) -> str:
    """Human-readable label for a position code: 'A', 'B', 'C', or 'C:P6'."""
    if code.startswith("C:P"):
        n = int(code[3:])
        return f"BRSR Section C — Principle {n}: {PRINCIPLE_NAMES[n]}"
    return f"BRSR Section {code} — {SECTION_NAMES[code]}"


def principle_of(code: str) -> Optional[int]:
    """Principle number for a 'C:Pn' code, else None."""
    return int(code[3:]) if code.startswith("C:P") else None


def _markers(text: str) -> List[Tuple[int, str]]:
    """Heading-like BRSR markers in `text` as (offset, code), in reading order."""
    found: List[Tuple[int, str]] = []
    for m in _LINE_SECTION_RE.finditer(text):
        found.append((m.start(), m.group(1).upper()))
    for m in _LINE_PRINCIPLE_RE.finditer(text):
        found.append((m.start(), f"C:P{m.group(1)}"))
    for n, rx in _STATEMENT_RES.items():
        m = rx.search(text)
        if m:
            found.append((m.start(), f"C:P{n}"))
    found.sort()
    return found


def _is_overview(text: str) -> bool:
    """A table of contents or principle matrix: names 3+ distinct parts."""
    mentioned = {f"P{m}" for m in _ANY_PRINCIPLE_RE.findall(text)}
    mentioned |= {s.upper() for s in _ANY_SECTION_RE.findall(text)}
    statements = sum(1 for rx in _STATEMENT_RES.values() if rx.search(text))
    return len(mentioned) >= 3 or statements >= 3


def is_brsr(texts: Iterable[str]) -> bool:
    """Whether the document identifies itself as a BRSR."""
    return any(_BRSR_TITLE_RE.search(t or "") for t in texts)


def assign_brsr_sections(chunks: list) -> int:
    """Stamp chunk.brsr_section and prefix chunk.section, in reading order.

    Chunks before the first marker are left alone (cover pages, annual-report
    content preceding an embedded BRSR). Returns how many chunks were stamped.
    Summary chunks are ignored; they inherit from their pages later.
    """
    ordered = sorted(
        (c for c in chunks if c.kind in ("text", "table", "image")),
        key=lambda c: (c.page, c.chunk_id),
    )
    current = ""
    stamped = 0
    for chunk in ordered:
        markers = [] if _is_overview(chunk.text) else _markers(chunk.text)
        if markers:
            # A marker near the top means this chunk belongs to the new part;
            # one further down means the chunk ends the previous part.
            first_offset, first_code = markers[0]
            chunk_code = first_code if first_offset < 200 or not current else current
            current = markers[-1][1]
        else:
            chunk_code = current
        if not chunk_code:
            continue
        chunk.brsr_section = chunk_code
        label = code_label(chunk_code)
        if not chunk.section.startswith("BRSR Section"):
            chunk.section = f"{label} > {chunk.section}" if chunk.section else label
        stamped += 1
    return stamped


def normalize_fiscal_year(raw: str) -> Optional[str]:
    """'FY 2023-24', '2023-2024', 'FY24', '23-24' -> '2023-24'. None if unparseable.

    Indian fiscal years run April to March and are named by both calendar
    years; a single year ("FY24") names the year in which the FY ends.
    """
    m = _FY_RE.search(raw or "")
    if not m:
        return None

    def full(y: str) -> int:
        y_int = int(y)
        return y_int + 2000 if y_int < 100 else y_int

    if m.group(3):
        end = full(m.group(3))
        return f"{end - 1}-{str(end)[2:]}"
    start, end = full(m.group(1)), full(m.group(2))
    if end != start + 1:
        return None
    return f"{start}-{str(end)[2:]}"


def shift_fiscal_year(fy: str, years: int) -> str:
    """'2023-24' shifted by -1 -> '2022-23'."""
    start = int(fy[:4]) + years
    return f"{start}-{str(start + 1)[2:]}"


def extract_report_metadata(texts: List[str]) -> Dict[str, Optional[str]]:
    """Identity fields from Section A: CIN, entity name, reporting FY, report type.

    Searches only the first 15 pages, where Section A lives; later pages quote
    other entities' CINs (subsidiaries, joint ventures).
    """
    head = "\n".join(texts[:15])
    cin = _CIN_RE.search(head)
    name = _ENTITY_NAME_RE.search(head)
    fy = _REPORTING_FY_RE.search(head)
    return {
        "report_type": "brsr" if is_brsr(texts[:15]) else None,
        "cin": cin.group(1) if cin else None,
        "company_name": re.sub(r"\s*\([^)]*\)\s*", " ", name.group(1)).strip(" .:|") if name else None,
        "fiscal_year": normalize_fiscal_year(fy.group(1)) if fy else None,
    }
