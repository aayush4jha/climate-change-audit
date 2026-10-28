"""Reported figures as evidence: the report's parsed Principle 6 rows, as one deterministic item.

Retrieval can miss the one table row that settles a claim (error analysis: "renewable energy rose" is
confirmed by the P6 energy table, which the bundle did not contain). Guideline §5.1 ranks reported table
figures as the strongest evidence, and stage 1 already parsed them into metric_rows.json, so every
energy or emissions claim gets them directly:

    report:<doc_id>:p6-figures   "Total energy consumed from renewable sources (A+B+C) (GJ) (p.10):
                                  FY2023-24 3214222; FY2022-23 2037016 ..."

Only energy and emissions rows of the claim's own report are listed, values as printed with the row
label (which carries the unit), current and previous year. The item is typed as a table, so it counts
as independent evidence for the restatement guard (control 12).
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import List, Optional

from .records import Evidence

CLIMATE_METRICS = [
    "scope1_emissions", "scope2_emissions", "scope1_2_emissions", "scope3_emissions",
    "scope1_2_intensity", "scope1_2_intensity_ppp", "scope1_2_intensity_physical",
    "total_energy", "renewable_energy", "nonrenewable_energy",
    "energy_intensity", "energy_intensity_ppp", "energy_intensity_physical",
]
_TOPIC = re.compile(
    r"\b(?:energy|renewable|re\b|solar|wind|power|electricity|emission|carbon|ghg|scope|intensity|co2|"
    r"fuel|coal|diesel|net[- ]?zero|decarboni|green|clean|efficien|kwh|mwh|gj|tco2)", re.IGNORECASE)


def table_evidence(claim, rows: List[dict]) -> Optional[Evidence]:
    """The P6 energy/emissions figures of the claim's report, or None if off-topic or not parsed."""
    if not _TOPIC.search(f"{claim.verbatim_span} {claim.metric or ''}"):
        return None
    rows = [r for r in rows if r.get("metric") in CLIMATE_METRICS and r.get("doc_id") == claim.doc_id
            and r.get("is_primary", True) and r.get("value") is not None]
    if not rows:
        return None
    by_label = defaultdict(list)
    for r in rows:
        by_label[(CLIMATE_METRICS.index(r["metric"]), r["row_label"], r["page"])].append(r)
    lines = []
    for (_, label, page), rs in sorted(by_label.items()):
        unit = f" {rs[0]['unit'].strip()}" if rs[0].get("unit") else ""
        vals = "; ".join(f"FY{r['fiscal_year']} {r.get('value_raw') or r['value']}{unit}"
                         for r in sorted(rs, key=lambda r: r["fiscal_year"], reverse=True))
        lines.append(f"{' '.join(label.split())} (p.{page}): {vals}")
    pages = sorted({r["page"] for r in rows})
    return Evidence(
        evidence_id=f"report:{claim.doc_id}:p6-figures", source_type="report", company_id=claim.company_id,
        text="Reported figures parsed from this report's Principle 6 tables (values as printed):\n" + "\n".join(lines),
        url_or_citation=f"{claim.doc_id} pages {', '.join(map(str, pages))}", date=claim.fiscal_year,
        meta={"section": "C:P6 parsed rows", "kind": "table"})
