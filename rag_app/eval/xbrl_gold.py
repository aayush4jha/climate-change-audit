"""Turn BRSR XBRL filings into gold values for the extraction benchmark.

Two steps, because the mapping from XBRL element names to our metric names must
be confirmed by a person once, against real filings, not guessed:

  1. inspect — list the numeric facts in a filing whose element name matches a
     keyword, with their period and unit:

        python -m eval.xbrl_gold inspect data/raw/xbrl/TATASTEEL_2023-24.xml --grep scope

  2. build — apply a confirmed mapping (data/xbrl_mapping.json) to every filing
     listed in a manifest and write gold JSONL:

        python -m eval.xbrl_gold build --manifest data/raw/xbrl/manifest.csv \\
            --mapping data/xbrl_mapping.json --out data/processed/xbrl_gold.jsonl

     mapping:   {"<element local name>": {"metric": "scope1_emissions", "unit": "tCO2e"}}
     manifest:  path,company_id,fiscal_year   (one row per XBRL instance file)

Each fact's fiscal year comes from its context period (the April–March year
whose end date it falls on), so a filing's previous-year comparatives become
gold for the previous year too, tagged with source_fiscal_year.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _fiscal_year_of(end: str) -> Optional[str]:
    """Indian FY containing a period end date: 2024-03-31 -> '2023-24'."""
    try:
        d = date.fromisoformat(end[:10])
    except ValueError:
        return None
    start = d.year - 1 if d.month <= 3 else d.year
    return f"{start}-{str(start + 1)[2:]}"


def parse_facts(path: Path) -> List[Dict]:
    """Every numeric fact: element, context, period end, fiscal year, unit, value."""
    root = ET.parse(path).getroot()
    periods: Dict[str, str] = {}
    for ctx in root.iter():
        if _local(ctx.tag) != "context":
            continue
        end = None
        for el in ctx.iter():
            if _local(el.tag) in ("endDate", "instant"):
                end = (el.text or "").strip()
        if end:
            periods[ctx.get("id", "")] = end
    units: Dict[str, str] = {}
    for u in root.iter():
        if _local(u.tag) == "unit":
            measures = [(m.text or "").split(":")[-1] for m in u.iter() if _local(m.tag) == "measure"]
            units[u.get("id", "")] = "/".join(measures)

    facts = []
    for el in root.iter():
        ctx = el.get("contextRef")
        if not ctx or el.text is None:
            continue
        try:
            value = float(el.text.strip())
        except ValueError:
            continue
        end = periods.get(ctx, "")
        facts.append({
            "element": _local(el.tag),
            "context": ctx,
            "period_end": end,
            "fiscal_year": _fiscal_year_of(end) if end else None,
            "unit": units.get(el.get("unitRef", ""), ""),
            "decimals": el.get("decimals"),
            "value": value,
        })
    return facts


def cmd_inspect(args) -> int:
    rx = re.compile(args.grep, re.IGNORECASE) if args.grep else None
    for f in parse_facts(Path(args.xbrl)):
        if rx and not rx.search(f["element"]):
            continue
        print(f"{f['element']:<70} {f['fiscal_year'] or '?':<8} {f['unit']:<20} {f['value']:>18,.4f}  ctx={f['context']}")
    return 0


def cmd_build(args) -> int:
    mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8"))
    base = Path(args.manifest).parent
    out_rows = []
    with open(args.manifest, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            path = Path(row["path"])
            path = path if path.is_absolute() else base / path
            for f in parse_facts(path):
                m = mapping.get(f["element"])
                # Dimensional contexts (per-plant, per-gas breakdowns) would
                # duplicate the total; only contexts named in the mapping's
                # optional "context_regex" are kept when one is given.
                if not m or not f["fiscal_year"]:
                    continue
                if m.get("context_regex") and not re.search(m["context_regex"], f["context"]):
                    continue
                out_rows.append({
                    "company_id": row["company_id"],
                    "fiscal_year": f["fiscal_year"],
                    "source_fiscal_year": row["fiscal_year"],
                    "metric": m["metric"],
                    "value": f["value"],
                    "unit": m.get("unit", f["unit"]),
                    "xbrl_element": f["element"],
                    "xbrl_context": f["context"],
                    "source_file": path.name,
                })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out_rows)} gold values -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect")
    a.add_argument("xbrl")
    a.add_argument("--grep", default="")
    b = sub.add_parser("build")
    b.add_argument("--manifest", required=True)
    b.add_argument("--mapping", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    return cmd_inspect(args) if args.cmd == "inspect" else cmd_build(args)


if __name__ == "__main__":
    sys.exit(main())
