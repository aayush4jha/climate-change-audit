"""Fallbacks for BRSR Principle 6 GHG tables the main table parsers miss.

Each test mirrors a failure seen on a real report:
  - year headers spelt "FY-2024", "FY’23", "Fiscal 2024"           (Axis, ONGC, Infosys)
  - year header cells in a private font encoding ("ĤĢĤĤíĤĥ")        (Adani Ports)
  - tables on a /Rotate'd landscape page                           (Infosys)
  - tables with no ruling lines, so find_tables() sees nothing     (Bajaj Auto, Maruti)

Run from rag_app/:  python -m pytest tests/test_metric_fallbacks.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import brsr, climate  # noqa: E402
from src.chunker import Chunk  # noqa: E402
from src.ingest import _layout_emission_tables, extract_pdf  # noqa: E402


# ------------------------------------------------------------- fiscal-year headers

@pytest.mark.parametrize("raw,expected", [
    ("FY-2024", "2023-24"),
    ("FY’23", "2022-23"),
    ("FY'22", "2021-22"),
    ("F.Y. 2024", "2023-24"),
    ("Fiscal 2024", "2023-24"),
    ("Fiscal Year 2023", "2022-23"),
    ("FY 2023-24", "2023-24"),       # unchanged forms still work
    ("Specify unit", None),
    ("offset 2024", None),           # a bare year is not a fiscal year
])
def test_normalize_fiscal_year_variants(raw, expected):
    assert brsr.normalize_fiscal_year(raw) == expected


def test_fiscal_header_maps_columns():
    table = (
        "| Parameter | Unit | Fiscal 2024 | Fiscal 2023 |\n| --- | --- | --- | --- |\n"
        "| Total Scope 1 emissions | Metric tonnes of CO2 equivalent | 7,150 | 8,593 |"
    )
    rows = climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2023-24")
    assert {(r.fiscal_year, r.canonical_value) for r in rows} == {("2023-24", 7150.0), ("2022-23", 8593.0)}
    assert not any(r.fy_inferred for r in rows)


# ------------------------------------------------------------- unreadable year headers

_GARBLED = (
    "| Parameter | Unit | ĤĢĤĤíĤĥ | ĤĢĤģíĤĤ |\n| --- | --- | --- | --- |\n"
    "| Total Scope 1 emissions (Break-up of the GHG into CO2, CH4, N2O, HFCs, PFCs, SF6, NF3, if available) "
    "| Metric tonnes of CO2 equivalent | 1,21,102 | 1,29,438 |\n"
    "| Total Scope 2 emissions | Metric tonnes of CO2 equivalent | 2,61,951 | 1,93,063 |\n"
    "| Total Scope 1 and Scope 2 emission intensity (optional) |  | N/A | N/A |"
)


def test_garbled_year_header_uses_brsr_column_order():
    rows = climate.extract_metric_rows(_GARBLED, page=38, chunk_id=0, report_fy="2022-23")
    got = {(r.metric, r.fiscal_year): r.canonical_value for r in rows}
    assert got == {
        ("scope1_emissions", "2022-23"): 121102.0, ("scope1_emissions", "2021-22"): 129438.0,
        ("scope2_emissions", "2022-23"): 261951.0, ("scope2_emissions", "2021-22"): 193063.0,
    }
    assert all(r.fy_inferred for r in rows)


def test_garbled_header_needs_report_fy():
    assert climate.extract_metric_rows(_GARBLED, page=38, chunk_id=0, report_fy=None) == []


@pytest.mark.parametrize("h1,h2", [("Plant A", "Plant B"), ("Standalone", "Consolidated")])
def test_readable_non_year_header_is_not_reinterpreted(h1, h2):
    table = (
        f"| Parameter | Unit | {h1} | {h2} |\n| --- | --- | --- | --- |\n"
        "| Total Scope 1 emissions | tCO2e | 1,000 | 2,000 |"
    )
    assert climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2022-23") == []


def test_garbled_header_with_three_value_columns_is_skipped():
    table = (
        "| Parameter | Unit | ĤĢĤĤ | ĤĢĤģ | ĤĢĤĢ |\n| --- | --- | --- | --- | --- |\n"
        "| Total Scope 1 emissions | tCO2e | 1 | 2 | 3 |"
    )
    assert climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2022-23") == []


# ------------------------------------------------------------- rotated pages

def _rotated_ruled_table(path: Path) -> None:
    """A ruled GHG table on a /Rotate 90 page, drawn so it reads upright (like Infosys)."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.set_rotation(90)
    d = page.derotation_matrix
    rows = [["Parameter", "Unit", "FY 2023-24", "FY 2022-23"],
            ["Total Scope 1 emissions", "tCO2e", "7,150", "8,593"],
            ["Total Scope 2 emissions", "tCO2e", "55,881", "62,352"]]
    xs, ys = [50, 300, 420, 540, 660], [100, 130, 160, 190]
    shape = page.new_shape()
    for y in ys:
        shape.draw_line(fitz.Point(xs[0], y) * d, fitz.Point(xs[-1], y) * d)
    for x in xs:
        shape.draw_line(fitz.Point(x, ys[0]) * d, fitz.Point(x, ys[-1]) * d)
    shape.finish(color=(0, 0, 0))
    shape.commit()
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            page.insert_text(fitz.Point(xs[c] + 4, ys[r] + 19) * d, text, fontsize=9, rotate=90)
    doc.save(path)


def test_rotated_page_table_cells_rebuilt_from_glyphs(tmp_path):
    pdf = tmp_path / "rotated.pdf"
    _rotated_ruled_table(pdf)
    page = extract_pdf(pdf, with_images=False)[0]
    assert any("| Total Scope 1 emissions | tCO2e | 7,150 | 8,593 |" in t for t in page.tables)
    rows = climate.extract_metric_rows(page.tables[0], page=1, chunk_id=0, report_fy="2023-24")
    assert {(r.metric, r.fiscal_year, r.canonical_value) for r in rows} == {
        ("scope1_emissions", "2023-24", 7150.0), ("scope1_emissions", "2022-23", 8593.0),
        ("scope2_emissions", "2023-24", 55881.0), ("scope2_emissions", "2022-23", 62352.0),
    }


# ------------------------------------------------------------- tables without ruling lines

def _text_page(lines: list) -> fitz.Page:
    """A page with text placed at (x, y) and no drawn lines at all."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for x, y, text in lines:
        page.insert_text((x, y), text, fontsize=8)
    return page


_X_LABEL, _X_UNIT, _X_CY, _X_PY = 40, 300, 420, 500
_BAJAJ_LIKE = [
    (40, 80, "6 Provide details of greenhouse gas emissions (Scope 1 and Scope 2 emissions) & its intensity:"),
    (_X_LABEL, 110, "Parameter"), (_X_UNIT, 110, "Unit"), (_X_CY, 110, "FY 2022-23"), (_X_PY, 110, "FY 2021-22"),
    (_X_LABEL, 135, "Total Scope 1 emissions (Break-up of the GHG into"), (_X_UNIT, 135, "Metric tonnes of"),
    (_X_CY + 10, 135, "8,667"), (_X_PY + 10, 135, "7,853"),
    (_X_LABEL, 145, "CO2, CH4, N2O, HFCs, PFCs, SF6, NF3, if available)"), (_X_UNIT, 145, "CO2 equivalent"),
    (_X_LABEL, 165, "Total Scope 2 emissions (Break-up of the GHG into"), (_X_UNIT, 165, "Metric tonnes of"),
    (_X_CY + 5, 175, "72,002"), (_X_PY + 5, 175, "68,515"),            # values on the wrapped line
    (_X_LABEL, 175, "CO2, CH4, N2O, HFCs, PFCs, SF6, NF3, if available)"), (_X_UNIT, 175, "CO2 equivalent"),
    (_X_LABEL, 195, "Total Scope 1 and Scope 2 emissions per crore rupee of turnover"),
    (_X_UNIT, 195, "tCO2e / crore"), (_X_CY + 15, 195, "2.1"), (_X_PY + 15, 195, "2.2"),
    (40, 225, "Note: Indicate if any independent assessment has been carried out. No"),
    (_X_LABEL, 245, "Total Scope 1 emissions of the subsidiary"), (_X_CY, 245, "999"), (_X_PY, 245, "998"),
]


def test_layout_table_rebuilt_without_ruling_lines():
    page = _text_page(_BAJAJ_LIKE)
    tables = _layout_emission_tables(page)
    assert len(tables) == 1
    rows = climate.extract_metric_rows(tables[0], page=1, chunk_id=-1, report_fy="2022-23")
    got = {(r.metric, r.fiscal_year): (r.canonical_value, r.canonical_unit, r.unit_inferred) for r in rows}
    assert got == {
        ("scope1_emissions", "2022-23"): (8667.0, "tCO2e", False),
        ("scope1_emissions", "2021-22"): (7853.0, "tCO2e", False),
        ("scope2_emissions", "2022-23"): (72002.0, "tCO2e", False),
        ("scope2_emissions", "2021-22"): (68515.0, "tCO2e", False),
        ("scope1_2_intensity", "2022-23"): (2.1, "tCO2e/₹ crore", False),
        ("scope1_2_intensity", "2021-22"): (2.2, "tCO2e/₹ crore", False),
    }
    assert "999" not in tables[0]                   # stops at "Note:"


def test_layout_table_needs_a_year_header():
    lines = [l for l in _BAJAJ_LIKE if not l[2].startswith("FY ")]
    assert _layout_emission_tables(_text_page(lines)) == []


def test_layout_breakdown_cells_are_not_read_as_totals():
    """Axis Bank: a gas-by-gas break-up instead of a total must give no Scope 1 value."""
    page = _text_page([
        (_X_LABEL, 110, "Parameter"), (_X_UNIT, 110, "Unit"), (_X_CY, 110, "FY-2024"), (_X_PY, 110, "FY-2023"),
        (_X_LABEL, 135, "Total Scope 1 emissions"), (_X_UNIT, 135, "tCO2e"),
        (_X_CY, 135, "CO2- 7,376.48"), (_X_PY, 135, "CO2- 7,390.65"),
        (_X_CY, 145, "27.77"), (_X_PY, 145, "29.12"),
        (_X_LABEL, 165, "Scope 1 emissions from refrigerants"), (_X_UNIT, 165, "tCO2e"),
        (_X_CY, 165, "8,374.01"), (_X_PY, 165, "2,003.44"),
        (_X_LABEL, 185, "Total Scope 2 emissions"), (_X_UNIT, 185, "tCO2e"),
        (_X_CY, 185, "1,49,684.74"), (_X_PY, 185, "2,01,192.57"),
    ])
    rows = climate.extract_metric_rows(_layout_emission_tables(page)[0], page=1, chunk_id=-1, report_fy="2023-24")
    got = {(r.metric, r.fiscal_year): r.canonical_value for r in rows}
    assert got == {("scope2_emissions", "2023-24"): 149684.74, ("scope2_emissions", "2022-23"): 201192.57}


# ------------------------------------------------------------- document-level merge

def _page(n, layout_tables, text="", tables=()):
    from src.ingest import Page
    return Page(page=n, text=text, tables=list(tables), doc_id="d", layout_tables=layout_tables)


def _chunk(n, text, kind="table", section="C:P6"):
    c = Chunk(chunk_id=n * 10, page=n, text=text, kind=kind, doc_id="d")
    c.brsr_section = section
    return c


_LAYOUT = ("| Parameter | Unit | FY 2022-23 | FY 2021-22 |\n| --- | --- | --- | --- |\n"
           "| Total Scope 1 emissions | tCO2e | 8,667 | 7,853 |\n"
           "| Total Scope 2 emissions | tCO2e | 72,002 | 68,515 |")


def test_layout_rows_only_fill_missing_keys():
    table = ("| Parameter | Unit | FY 2022-23 | FY 2021-22 |\n| --- | --- | --- | --- |\n"
             "| Total Scope 1 emissions | tCO2e | 8,600 | 7,800 |")
    rows = climate.extract_document_metric_rows(
        [_chunk(5, table)], [_page(5, [_LAYOUT], tables=[table])], "2022-23")
    got = {(r["metric"], r["fiscal_year"]): (r["canonical_value"], r["chunk_id"]) for r in rows}
    assert got[("scope1_emissions", "2022-23")] == (8600.0, 50)      # the parsed table wins
    assert got[("scope2_emissions", "2022-23")] == (72002.0, -1)     # the rebuild fills the gap
    assert all(r["is_primary"] for r in rows)


def test_layout_rows_skipped_outside_principle_6():
    chunks = [_chunk(3, "highlights", kind="text", section="A"), _chunk(30, "p6 text", kind="text")]
    rows = climate.extract_document_metric_rows(chunks, [_page(3, [_LAYOUT]), _page(30, [])], "2022-23")
    assert rows == []


def test_layout_rows_without_unit_are_dropped():
    no_unit = _LAYOUT.replace("| tCO2e |", "|  |")
    rows = climate.extract_document_metric_rows([_chunk(5, "p6", kind="text")], [_page(5, [no_unit])], "2022-23")
    assert rows == []


# ------------------------------------------------------------- footnote markers glued to numbers

@pytest.mark.parametrize("cell,expected", [
    ("1,95,77724", None),            # "1,95,777" + footnote 24: not a grouping to trust
    ("123,45", None),
    ("12,34,56,789", 123456789.0),   # Indian grouping
    ("1,234,567", 1234567.0),        # Western grouping
    ("1,00,000.5", 100000.5),
])
def test_parse_number_rejects_broken_grouping(cell, expected):
    assert climate.parse_number(cell) == expected


def test_raised_footnote_marker_dropped_from_table_cell(tmp_path):
    """Cipla: a smaller, raised "24" after "1,95,777" must not join the number."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    xs, ys = [40, 300, 420, 540], [100, 130, 160]
    shape = page.new_shape()
    for y in ys:
        shape.draw_line((xs[0], y), (xs[-1], y))
    for x in xs:
        shape.draw_line((x, ys[0]), (x, ys[-1]))
    shape.finish(color=(0, 0, 0))
    shape.commit()
    for c, text in enumerate(["Parameter", "FY 2023-24", "FY 2022-23"]):
        page.insert_text((xs[c] + 4, 120), text, fontsize=9)
    page.insert_text((44, 150), "Total Scope 2 emissions (tCO2e)", fontsize=9)
    page.insert_text((304, 150), "2,07,238", fontsize=9)
    w = fitz.get_text_length("1,95,777", fontsize=9)
    page.insert_text((424, 150), "1,95,777", fontsize=9)
    page.insert_text((424 + w + 0.2, 146.5), "24", fontsize=5.2)        # raised, smaller
    path = tmp_path / "footnote.pdf"
    doc.save(path)
    table = extract_pdf(path, with_images=False)[0].tables[0]
    assert "| 1,95,777 |" in table
    rows = climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2023-24")
    assert {(r.fiscal_year, r.canonical_value) for r in rows} == {("2023-24", 207238.0), ("2022-23", 195777.0)}


def test_layout_skips_repeated_year_column_groups():
    """Tata Steel: Standalone | Consolidated groups both headed FY2023-24 | FY2022-23."""
    page = _text_page([
        (_X_CY, 100, "Standalone"), (_X_CY + 160, 100, "Consolidated"),
        (_X_LABEL, 110, "GHG Emissions"), (_X_UNIT - 60, 110, "UoM"),
        (_X_CY - 80, 110, "FY2023-24"), (_X_CY - 20, 110, "FY2022-23"),
        (_X_CY + 40, 110, "FY2023-24"), (_X_CY + 100, 110, "FY2022-23"),
        (_X_LABEL, 130, "Total Scope 1 emissions"), (_X_UNIT - 60, 130, "Million tonnes CO2e"),
        (_X_CY - 75, 130, "56"), (_X_CY - 15, 130, "55"), (_X_CY + 45, 130, "77"), (_X_CY + 105, 130, "76"),
    ])
    assert _layout_emission_tables(page) == []


# ------------------------------------------------------------- intensity units

def test_intensity_unit_column_denominator_wins_over_label():
    """NTPC: label says "per rupee of turnover", the unit column "/ (₹) Crore"."""
    table = (
        "| Parameter | Unit | FY 2022-23 | FY 2021-22 |\n| --- | --- | --- | --- |\n"
        "| Total Scope 1 and Scope 2 emissions per rupee of turnover | Million Metric tonnes of CO2 / (₹) Crore "
        "| 0.001 | 0.002 |"
    )
    rows = climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2022-23")
    got = {r.fiscal_year: (r.metric, r.canonical_value, r.canonical_unit) for r in rows}
    assert got["2022-23"] == ("scope1_2_intensity", pytest.approx(1000.0), "tCO2/₹ crore")


def test_million_tonnes_of_co2_without_e():
    u = climate.parse_unit("Million tonnes of CO2")
    assert (u.canonical, u.factor) == ("tCO2", 1e6)


@pytest.mark.parametrize("header,expected", [
    ("FY 2023 Jan 2023 to March 2024 (Current Financial Year)", "2023-24"),   # Nestlé, 15-month year
    ("FY 2022 Jan 2022 to Dec 2022 (Previous Financial Year)", "2022-23"),
    ("FY 2023-24 (Current Financial Year)", "2023-24"),
    ("FY 2022-23 (Current Financial Year)", "2022-23"),                         # explicit range is kept
    ("FY 2024", "2023-24"),
])
def test_column_fiscal_year_lone_year_vs_stated_label(header, expected):
    assert climate._column_fiscal_year(header, "2023-24") == expected


# ------------------------------------------------------------- implausible magnitudes

def test_mt_meaning_metric_tonnes_is_dropped_not_scaled():
    """HDFC Bank writes "MtCO2e" for metric tonnes; read as megatonnes it is 217 Gt."""
    table = (
        "| Parameter | Unit | FY23 | FY22 |\n| --- | --- | --- | --- |\n"
        "| Total Scope 1 emissions | MtCO2e | 2,17,272 | 547 |\n"
        "| Total Scope 2 emissions | MtCO2e | 7,42,732 | 11,44,641 |\n"
        "| Total Scope 1 and Scope 2 emissions per INR crore | MtCO2e/INR crore | 2.60 | 3.62 |"
    )
    assert climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2022-23") == []


def test_plausible_megatonnes_are_kept():
    table = (
        "| Parameter | Unit | FY2023-24 | FY2022-23 |\n| --- | --- | --- | --- |\n"
        "| Total Scope 1 emissions | MtCO2e | 56 | 55 |"
    )
    rows = climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2023-24")
    assert {r.canonical_value for r in rows} == {56e6, 55e6}
