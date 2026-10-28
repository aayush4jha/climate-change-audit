"""Render a small BRSR-shaped PDF for parser tests. Values are invented.

Usage (from rag_app/): python tests/fixtures/make_synthetic_brsr.py
"""
from pathlib import Path

import pymupdf

PAGES = [
    """<h1>Business Responsibility &amp; Sustainability Report</h1>
    <h2>SECTION A: GENERAL DISCLOSURES</h2>
    <table border="1"><tr><td>1. Corporate Identity Number (CIN) of the Listed Entity</td><td>L99999MH1990PLC012345</td></tr>
    <tr><td>2. Name of the Listed Entity</td><td>Example Cement Limited</td></tr>
    <tr><td>7. Financial year for which reporting is being done</td><td>2023-24</td></tr></table>""",
    """<h2>SECTION C: PRINCIPLE WISE PERFORMANCE DISCLOSURE</h2>
    <h3>PRINCIPLE 5</h3><p>Businesses should respect and promote human rights.</p>
    <p>Our human rights policy covers all permanent employees and contract workers across plants.</p>""",
    """<h3>PRINCIPLE 6</h3><p>Businesses should respect and make efforts to protect and restore the environment.</p>
    <p>We target a 30% reduction in Scope 1 and 2 emission intensity by 2030 against a FY2019-20 baseline.</p>
    <p>7. Details of greenhouse gas emissions (Scope 1 and Scope 2 emissions) &amp; its intensity:</p>""",
]

# Drawn as text runs on a ruled grid, the way real report PDFs encode tables;
# insert_htmlbox places glyphs individually and garbles extraction.
GHG_TABLE = [
    ["Parameter", "Unit", "FY 2023-24 (Current FY)", "FY 2022-23 (Previous FY)"],
    ["Total Scope 1 emissions", "Metric tonnes of CO2e", "1,20,345", "1,31,002"],
    ["Total Scope 2 emissions", "Metric tonnes of CO2e", "45,210", "47,800"],
    ["Total Scope 1 and Scope 2 emissions per rupee of turnover", "tCO2e / Rs", "0.0000034", "0.0000041"],
]
COL_X = [40, 250, 370, 470, 570]


def draw_table(page, rows, top):
    row_h = 40
    for r, row in enumerate(rows):
        y0 = top + r * row_h
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(COL_X[c], y0, COL_X[c + 1], y0 + row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.6)
            page.insert_textbox(rect + (3, 3, -3, -3), cell, fontsize=8, fontname="helv")


out = Path(__file__).with_name("synthetic_brsr.pdf")
doc = pymupdf.open()
for i, html in enumerate(PAGES):
    page = doc.new_page()
    page.insert_htmlbox(page.rect + (40, 40, -40, -40), html,
                        css="* {font-family: sans-serif; font-size: 10pt} td, th {padding: 3px}")
    if i == len(PAGES) - 1:
        draw_table(page, GHG_TABLE, top=260)
doc.save(out)
print(out)
