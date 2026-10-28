"""Build data/companies.csv for the BRSR corpus from NSE's official lists.

    python -m scripts.build_companies

ISINs and names come only from NSE files downloaded into data/raw/nse/
(ind_nifty50list.csv and EQUITY_L.csv) — never typed by hand, because a wrong
ISIN silently joins one company's evidence to another's claims. CINs are left
empty here; they are read from each report's Section A at indexing time and
can be added later. Existing rows (e.g. hand-checked CINs) are preserved.

The corpus is sector-balanced (plan Phase 1): high-emission sectors (cement,
steel, power, oil & gas, autos, transport) and low-emission ones (IT, banking,
FMCG, pharma). The emission group is written to data/corpus_companies.csv.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NSE = ROOT / "data" / "raw" / "nse"

CORPUS = {
    "high": ["ULTRACEMCO", "GRASIM", "JKCEMENT", "TATASTEEL", "JSWSTEEL", "HINDALCO", "NTPC", "POWERGRID",
             "COALINDIA", "ONGC", "RELIANCE", "MARUTI", "M&M", "BAJAJ-AUTO", "ADANIPORTS", "INDIGO", "LT",
             "ASIANPAINT"],
    "low": ["INFY", "TCS", "HCLTECH", "TECHM", "HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK",
            "HINDUNILVR", "ITC", "NESTLEIND", "BHARTIARTL", "SUNPHARMA", "CIPLA", "DRREDDY", "TITAN"],
}
FIELDS = ["name", "nse_symbol", "isin", "cin", "sector", "aliases", "group_aliases"]


def short_name(name: str) -> str:
    """'Tata Steel Ltd.' -> 'Tata Steel' (an alias; companies.normalize_name also strips suffixes)."""
    return re.sub(r"\s+(?:ltd|limited)\.?$", "", name.strip(), flags=re.IGNORECASE)


def main() -> int:
    nifty = {r["Symbol"]: r for r in csv.DictReader(open(NSE / "ind_nifty50list.csv" if (NSE / "ind_nifty50list.csv").exists()
                                                          else NSE / "nifty50.csv", encoding="utf-8"))}
    equity = {r["SYMBOL"]: r for r in csv.DictReader(open(NSE / "EQUITY_L.csv", encoding="utf-8"))}
    out_path = ROOT / "data" / "companies.csv"
    existing = {}
    if out_path.exists():
        existing = {r["nse_symbol"]: r for r in csv.DictReader(open(out_path, encoding="utf-8")) if r.get("nse_symbol")}

    rows, groups, missing = [], [], []
    for group, symbols in CORPUS.items():
        for sym in symbols:
            if sym in existing:
                row = existing[sym]
            elif sym in nifty:
                n = nifty[sym]
                row = {"name": n["Company Name"], "nse_symbol": sym, "isin": n["ISIN Code"], "cin": "",
                       "sector": n["Industry"], "aliases": short_name(n["Company Name"])}
            elif sym in equity:
                e = equity[sym]
                row = {"name": e["NAME OF COMPANY"], "nse_symbol": sym, "isin": e[" ISIN NUMBER"].strip(),
                       "cin": "", "sector": "", "aliases": short_name(e["NAME OF COMPANY"])}
            else:
                missing.append(sym)
                continue
            rows.append(row)
            groups.append({"nse_symbol": sym, "isin": row["isin"], "emission_group": group})

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(ROOT / "data" / "corpus_companies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["nse_symbol", "isin", "emission_group"])
        w.writeheader()
        w.writerows(groups)
    print(f"{len(rows)} companies -> {out_path}" + (f"; NOT FOUND in NSE lists: {missing}" if missing else ""))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
