"""Unit tests for Phase 0/2: BRSR sectioning, climate units, metric rows, citations.

Run from rag_app/:  python -m pytest tests/test_climate_ingestion.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import brsr, climate  # noqa: E402
from src.chunker import Chunk  # noqa: E402
from src.retriever import Hit, index_text  # noqa: E402


# ------------------------------------------------------------- fiscal years

@pytest.mark.parametrize("raw,expected", [
    ("FY 2023-24", "2023-24"),
    ("2023-2024", "2023-24"),
    ("FY24", "2023-24"),
    ("FY 2022-23 (Previous Financial Year)", "2022-23"),
    ("23-24", "2023-24"),
    ("2021-23", None),          # not a single fiscal year
    ("Parameter", None),
])
def test_normalize_fiscal_year(raw, expected):
    assert brsr.normalize_fiscal_year(raw) == expected


def test_shift_fiscal_year():
    assert brsr.shift_fiscal_year("2023-24", -1) == "2022-23"
    assert brsr.shift_fiscal_year("1999-00", 1) == "2000-01"


# ------------------------------------------------------------- numbers and units

@pytest.mark.parametrize("cell,expected", [
    ("1,20,345.67", 120345.67),
    ("12,345", 12345.0),
    ("(12.5)", -12.5),
    ("-3.2", -3.2),
    ("0.000034", 0.000034),
    ("1,234*", 1234.0),
    ("NA", None), ("-", None), ("Nil", None), ("Not Applicable", None),
    ("Metric tonnes", None),
])
def test_parse_number(cell, expected):
    assert climate.parse_number(cell) == expected


@pytest.mark.parametrize("text,canonical,factor", [
    ("Metric tonnes of CO2 equivalent", "tCO2e", 1.0),
    ("tCO2e", "tCO2e", 1.0),
    ("ktCO2e", "tCO2e", 1e3),
    ("MtCO2e", "tCO2e", 1e6),
    ("TJ", "GJ", 1e3),
    ("Giga Joules", "GJ", 1.0),
    ("MWh", "GJ", 3.6),
    ("kilolitres", "kL", 1.0),
    ("m3", "kL", 1.0),
    ("tCO2e per rupee of turnover", "tCO2e/₹ crore", 1e7),
    ("tCO2e / ₹ crore", "tCO2e/₹ crore", 1.0),
    ("GJ per ₹ lakh", "GJ/₹ crore", 100.0),
])
def test_parse_unit(text, canonical, factor):
    unit = climate.parse_unit(text)
    assert unit is not None
    assert unit.canonical == canonical
    assert unit.factor == pytest.approx(factor)


def test_parse_unit_flags_co2_without_e():
    unit = climate.parse_unit("tonnes of CO2")
    assert unit.canonical == "tCO2" and "not CO2e" in unit.note


def test_scope_baseline_target_parsing():
    text = "We aim to cut Scope 1 and 2 emissions by 40% by 2030 against a FY2019-20 baseline."
    assert climate.parse_scopes(text) == ["1", "2"]
    assert climate.parse_target_year(text) == 2030
    assert climate.parse_baseline_year(text) == 2019
    assert climate.parse_scopes("Scope I, II and III") == ["1", "2", "3"]


def test_extract_climate_facts_keeps_raw_and_canonical():
    facts = climate.extract_climate_facts("Energy use was 4.2 TJ and Scope 1 emissions 1,20,345 tCO2e.")
    assert "4.2 TJ [=4,200 GJ]" in facts
    assert "1,20,345 tCO2e" in facts
    assert "Scopes: 1" in facts


# ------------------------------------------------------------- metric rows

GHG_TABLE = """| Parameter | Unit | FY 2023-24 (Current Financial Year) | FY 2022-23 (Previous Financial Year) |
| --- | --- | --- | --- |
| Total Scope 1 emissions (Break-up of the GHG into CO2, CH4, N2O, HFCs, PFCs, SF6, NF3, if available) | Metric tonnes of CO2 equivalent | 1,20,345 | 1,31,002 |
| Total Scope 2 emissions (Break-up of the GHG into CO2, CH4, N2O, HFCs, PFCs, SF6, NF3, if available) | Metric tonnes of CO2 equivalent | 45,210.5 | 47,800 |
| Total Scope 1 and Scope 2 emissions per rupee of turnover | tCO2e / ₹ | 0.0000034 | 0.0000041 |
| Total Scope 1 and Scope 2 emission intensity in terms of physical output | tCO2e / tonne | NA | NA |"""


def test_ghg_table_rows():
    rows = climate.extract_metric_rows(GHG_TABLE, page=42, chunk_id=118, report_fy="2023-24")
    by_key = {(r.metric, r.fiscal_year): r for r in rows}

    s1 = by_key[("scope1_emissions", "2023-24")]
    assert s1.value == 120345 and s1.canonical_unit == "tCO2e" and s1.scope == ["1"]
    assert not s1.unit_inferred and s1.page == 42 and s1.chunk_id == 118
    assert by_key[("scope1_emissions", "2022-23")].value == 131002
    assert by_key[("scope2_emissions", "2023-24")].value == 45210.5

    intensity = by_key[("scope1_2_intensity", "2023-24")]
    assert intensity.canonical_unit == "tCO2e/₹ crore"
    assert intensity.canonical_value == pytest.approx(34.0)
    assert "x1e+07" in intensity.conversion
    # NA cells produce no rows rather than zeros
    assert all(r.value is not None for r in rows)


def test_current_previous_columns_need_report_fy():
    table = """| Parameter | Current Financial Year | Previous Financial Year |
| --- | --- | --- |
| Total Scope 1 emissions (tCO2e) | 500 | 600 |"""
    assert climate.extract_metric_rows(table, page=1, chunk_id=0) == []
    rows = climate.extract_metric_rows(table, page=1, chunk_id=0, report_fy="2024-25")
    assert {(r.fiscal_year, r.value) for r in rows} == {("2024-25", 500.0), ("2023-24", 600.0)}


def test_unit_default_is_marked_inferred_and_context_dimension_checked():
    table = """| Parameter | FY 2023-24 |
| --- | --- |
| Total Scope 2 emissions | 900 |"""
    # A water unit in the page context must not attach to an emissions row.
    rows = climate.extract_metric_rows(table, page=1, chunk_id=0, context="Water withdrawal (in kilolitres)")
    assert rows[0].canonical_unit == "tCO2e" and rows[0].unit_inferred


def test_energy_and_water_rows_normalise():
    table = """| Parameter | FY 2023-24 | FY 2022-23 |
| --- | --- | --- |
| Total energy consumption (A+B+C+D+E+F) (in TJ) | 12.5 | 11 |
| Total volume of water withdrawal (in kilolitres) | 3,40,000 | 3,10,000 |"""
    rows = {(r.metric, r.fiscal_year): r for r in climate.extract_metric_rows(table, page=5, chunk_id=3)}
    assert rows[("total_energy", "2023-24")].canonical_value == pytest.approx(12500.0)
    assert rows[("water_withdrawal", "2022-23")].canonical_value == 310000.0


# ------------------------------------------------------------- BRSR sections

def _chunk(cid, page, text, kind="text"):
    return Chunk(chunk_id=cid, page=page, text=text, kind=kind)


def test_assign_brsr_sections_tracks_principles_across_pages():
    chunks = [
        _chunk(0, 1, "Contents\nSection A: General Disclosures\nSection B: Management and Process Disclosures\n"
                     "Principle 1 ... 12\nPrinciple 6 ... 40\nPrinciple 9 ... 60"),
        _chunk(1, 2, "SECTION A: GENERAL DISCLOSURES\nCorporate Identity Number (CIN) of the Listed Entity"),
        _chunk(2, 9, "PRINCIPLE 5\nBusinesses should respect and promote human rights"),
        _chunk(3, 20, "PRINCIPLE 6: Businesses should respect and make efforts to protect and restore the environment"),
        _chunk(4, 21, GHG_TABLE, kind="table"),
        _chunk(5, 22, "Water usage is reported as disclosed under Principle 9 of this report."),
    ]
    stamped = brsr.assign_brsr_sections(chunks)
    codes = [c.brsr_section for c in chunks]
    assert codes == ["", "A", "C:P5", "C:P6", "C:P6", "C:P6"]
    assert stamped == 5
    assert chunks[4].section.startswith("BRSR Section C — Principle 6: Environment")


def test_extract_report_metadata():
    page = ("Business Responsibility & Sustainability Report\nSECTION A: GENERAL DISCLOSURES\n"
            "1. Corporate Identity Number (CIN) of the Listed Entity | L27100MH1907PLC000260\n"
            "2. Name of the Listed Entity | Tata Steel Limited\n"
            "7. Financial year for which reporting is being done | FY 2023-24\n")
    meta = brsr.extract_report_metadata([page])
    assert meta == {"report_type": "brsr", "cin": "L27100MH1907PLC000260",
                    "company_name": "Tata Steel Limited", "fiscal_year": "2023-24"}


# ------------------------------------------------------------- retrieval text

def test_index_text_prefix_and_ablation():
    chunk = Chunk(chunk_id=1, page=3, kind="table",
                  section="BRSR Section C — Principle 6: Environment",
                  text="Content Type: table\n\nSection: BRSR Section C — Principle 6: Environment\n\n| a | b |")
    on = index_text(chunk, section_prefix=True)
    off = index_text(chunk, section_prefix=False)
    assert on.startswith("BRSR Section C — Principle 6") and on.count("Principle 6") == 1
    assert "Principle 6" not in off
    assert chunk.text.count("Section:") == 1    # display text untouched


# ------------------------------------------------------------- citations

def test_repair_citations_drops_unmatched():
    from src.intelligence import DocumentIntelligenceRAG
    from src.hierarchical import MultiDocumentRetriever

    hit = Hit(chunk=Chunk(chunk_id=7, page=2, text="x", doc_id="docA"), score=1, dense_score=1, sparse_score=1)
    rag = DocumentIntelligenceRAG(retriever=MultiDocumentRetriever([]))
    out = rag._repair_citations("Revenue rose [wrong:p2:c7]. Invented [docA:p9:c99].", [hit])
    assert "[docA:p2:c7]" in out
    assert "p9:c99" not in out


# ------------------------------------------------------------- end to end (PDF)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "synthetic_brsr.pdf"


@pytest.mark.skipif(not FIXTURE.exists(), reason="run tests/fixtures/make_synthetic_brsr.py first")
def test_synthetic_brsr_pdf_end_to_end():
    """Real parser path: extract -> chunk -> metadata -> sections -> metric rows."""
    from src.chunker import chunk_pdf
    from src.climate import extract_document_metric_rows
    from src.ingest import extract_pdf

    pages = extract_pdf(FIXTURE, with_images=False, doc_id="synth")
    chunks = chunk_pdf(FIXTURE, pages)
    meta = brsr.extract_report_metadata([p.text for p in pages])
    assert meta["report_type"] == "brsr"
    assert meta["cin"] == "L99999MH1990PLC012345"
    assert meta["fiscal_year"] == "2023-24"

    assert brsr.assign_brsr_sections(chunks) > 0
    tables = [c for c in chunks if c.kind == "table" and "Scope 1" in c.text]
    assert tables and all(c.brsr_section == "C:P6" for c in tables)

    rows = extract_document_metric_rows(chunks, pages, meta["fiscal_year"])
    got = {(r["metric"], r["fiscal_year"]): r["canonical_value"] for r in rows}
    assert got[("scope1_emissions", "2023-24")] == 120345
    assert got[("scope1_emissions", "2022-23")] == 131002
    assert got[("scope2_emissions", "2023-24")] == 45210
    assert got[("scope1_2_intensity", "2023-24")] == pytest.approx(34.0)


@pytest.mark.skipif(not FIXTURE.exists(), reason="run tests/fixtures/make_synthetic_brsr.py first")
def test_service_indexing_writes_provenance_and_metric_rows(tmp_path, monkeypatch):
    """service._do_index end to end, with a stub embedder so no model is needed."""
    import json

    import numpy as np

    from src import companies, retriever, service

    def fake_embed(texts):
        rng = np.random.default_rng(0)
        v = rng.normal(size=(len(texts), 8)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    csv_path = tmp_path / "companies.csv"
    csv_path.write_text("name,nse_symbol,isin,cin,sector,aliases\n"
                        "Example Cement Limited,EXCEM,INE000X01011,L99999MH1990PLC012345,cement,\n")
    monkeypatch.setattr(service, "STORAGE", tmp_path / "storage")
    monkeypatch.setattr(retriever, "embed_documents", fake_embed)
    monkeypatch.setattr(service._vision, "is_enabled", lambda: False)
    monkeypatch.setattr(companies, "COMPANIES_CSV", csv_path)

    doc_id = "synthetic-brsr"
    doc_dir = tmp_path / "storage" / doc_id
    doc_dir.mkdir(parents=True)
    (doc_dir / "source.pdf").write_bytes(FIXTURE.read_bytes())
    service._write_meta(service.DocMeta(id=doc_id, name="synthetic_brsr.pdf"))
    service._do_index(doc_id)

    meta = service.get_document(doc_id)
    assert meta.status == "ready", meta.error
    assert (meta.company_id, meta.fiscal_year, meta.report_type) == ("INE000X01011", "2023-24", "brsr")
    assert meta.brsr_chunks > 0 and meta.metric_rows >= 6

    rows = service.get_metric_rows(doc_id)
    assert all(r["company_id"] == "INE000X01011" for r in rows)
    chunks = json.loads((doc_dir / "chunks.json").read_text())
    assert all(c["company_id"] == "INE000X01011" and c["fiscal_year"] == "2023-24" for c in chunks)
    assert any(c["brsr_section"] == "C:P6" for c in chunks)


# ------------------------------------------------------------- real-BRSR regressions (JK Cement FY24)

@pytest.mark.parametrize("text,canonical,factor", [
    ("Metric tonnes of CO2 equivalent /INR Lacs", "tCO2e/₹ crore", 100.0),   # "Lacs" spelling
    ("Kl/INRLacs", "kL/₹ crore", 100.0),                                     # spaces stripped
    ("MT of CO2 / INR. Cr", "tCO2/₹ crore", 1.0),                            # "INR." spelling
    ("MTCO2e", "tCO2e", 1.0),                                                # MT = metric tonnes
    ("MtCO2e", "tCO2e", 1e6),                                                # Mt = megatonnes
    ("Metric tonnes of CO 2 equivalent", "tCO2e", 1.0),                      # subscript spacing
    ("MT", "t", 1.0),
])
def test_indian_report_unit_spellings(text, canonical, factor):
    unit = climate.parse_unit(text)
    assert (unit.canonical, unit.factor) == (canonical, pytest.approx(factor))


@pytest.mark.parametrize("label,metric", [
    ("Total Scope 1 and Scope 2 emission intensity per rupee of turnover adjusted for Purchasing Power Parity (PPP)",
     "scope1_2_intensity_ppp"),
    ("Total Scope 1 and Scope 2 emission intensity in terms of physical output", "scope1_2_intensity_physical"),
    ("Total Scope 1 and Scope 2 emissions intensity per rupee of turnover", "scope1_2_intensity"),
    ("TotalScope1emissions(Break-up of the GHG)", "scope1_emissions"),       # spaces stripped by parser
    ("Totalvolumeofwaterwithdrawal(Inkilolitres)", "water_withdrawal"),
])
def test_intensity_kinds_and_squashed_labels(label, metric):
    assert climate.classify_metric(label) == metric


def test_glyph_cell_rebuild_keeps_decimals():
    """ingest._glyph_table_rows: decimal glyph stays with its number, no neighbour bleed."""
    from src.ingest import _glyph_table_rows

    class Row:
        def __init__(self, cells): self.cells = cells

    class Table:
        bbox = (0, 0, 200, 40)
        rows = [Row([(0, 0, 100, 20), (100, 0, 200, 20)]), Row([(0, 20, 100, 40), (100, 20, 200, 40)])]

    def glyphs(text, x, y, line):
        return [(x + 4 * i, y, ch, line) for i, ch in enumerate(text)]
    g = (glyphs("Scope 1", 5, 10, (0, 0)) + glyphs("7985999.42", 110, 10, (0, 1))
         + glyphs("Scope 2", 5, 30, (0, 2)) + glyphs("419202", 110, 30, (0, 3)))
    assert _glyph_table_rows(Table(), g) == [["Scope 1", "7985999.42"], ["Scope 2", "419202"]]


def test_multirow_header_stops_at_plain_numbers():
    """Rows of plain numbers (no thousands separators) are data, not header."""
    from src.ingest import _merge_multirow_header

    header, body = _merge_multirow_header([["Airport", "Passengers (In Mn)", "", ""],
                                           ["", "Q2-25", "Q2-26", "H1-25"],
                                           ["Ahmedabad", "3.0", "3.1", "6.2"]])
    assert body == [["Ahmedabad", "3.0", "3.1", "6.2"]] and header[1] == "Passengers (In Mn) Q2-25"
    header, body = _merge_multirow_header([["Parameter", "Unit", "FY 2023-24"],
                                           ["Total Scope 3 emissions", "tCO2e", "2529576"]])
    assert body == [["Total Scope 3 emissions", "tCO2e", "2529576"]]
    header, body = _merge_multirow_header([["Name", "Amount"], ["1", "2"], ["Adani", "500"]])
    assert header == ["Name 1", "Amount 2"] and body == [["Adani", "500"]]


# ------------------------------------------------------------- real-BRSR regressions (Grasim FY24)

def test_grasim_variants():
    from src.companies import normalize_name
    assert normalize_name("Grasim Industries Limited (‘Grasim’)") == normalize_name("Grasim Industries Ltd.")
    assert climate.parse_unit("Million tCO2e").factor == 1e6
    u = climate.parse_unit("tCO2e/million USD")
    assert u.canonical == "tCO2e/million USD" and u.dimension == "intensity"
    # header row cut off by the parser: first row is data
    table = """| Total Scope 1 emissions (Break-up of the GHG) Million tCO2e | 5.31 | 4.72 |
| --- | --- | --- |
| Total Scope 2 emissions (Break-up of the GHG) Million tCO2e | 1.19 | 1.62 |
| Total Scope 1 and Scope 2 emission intensity in terms of physical output tCO2e/MT | 2.14 | 2.23 |"""
    rows = {(r.metric, r.fiscal_year): r for r in climate.extract_metric_rows(table, page=31, chunk_id=1, report_fy="2023-24")}
    s1 = rows[("scope1_emissions", "2023-24")]
    assert s1.canonical_value == pytest.approx(5.31e6) and s1.fy_inferred
    assert rows[("scope2_emissions", "2022-23")].canonical_value == pytest.approx(1.62e6)
    assert rows[("scope1_2_intensity_physical", "2023-24")].canonical_unit == "tCO2e/MT"
    # without the report FY nothing can be inferred
    assert climate.extract_metric_rows(table, page=31, chunk_id=1) == []
