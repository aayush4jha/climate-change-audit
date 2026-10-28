"""Download dated registry snapshots into data/registry/ (plan Phase 1, task 3).

    python -m scripts.snapshot_registries                 # SBTi + Climate TRACE
    python -m scripts.snapshot_registries --only sbti

Registries change daily, so every file carries its download date and the
verification stage cites the snapshot date with each evidence item:

  data/registry/sbti/companies-excel_<date>.xlsx
      SBTi Target Dashboard export (all companies; public file)
  data/registry/climatetrace/assets_IND_<date>.jsonl
      Climate TRACE v6 API: Indian assets in emission-heavy subsectors, one
      line per (asset, year) with owners and total CO2e (100-yr GWP).
      Climate TRACE years are calendar years, not Indian fiscal years — the
      registry layer records them as such and never relabels them.

  data/registry/nzt/companies_IND_<date>.jsonl
      Net Zero Tracker (zerotracker.net, CC BY 4.0): the company records the
      public site ships to every visitor, Indian companies only — end target
      (net zero / carbon neutral / ...), interim target, status, source URL.
      The site has no API; the records are read from its page bundle.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "data" / "registry"
UA = "Mozilla/5.0 (research; climate-audit dataset snapshot)"

SBTI_URL = "https://files.sciencebasedtargets.org/production/files/companies-excel.xlsx"
CT_API = "https://api.climatetrace.org/v6/assets"
CT_SUBSECTORS = ["cement", "iron-and-steel", "aluminum", "other-metals", "electricity-generation",
                 "coal-mining", "oil-and-gas-production", "oil-and-gas-refining", "oil-and-gas-transport",
                 "petrochemical-steam-cracking", "chemicals", "domestic-aviation", "glass", "lime",
                 "other-manufacturing", "pulp-and-paper", "food-beverage-tobacco", "textiles-leather-apparel"]
CT_YEARS = [2022, 2023, 2024]


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def snapshot_sbti(today: str) -> Path:
    out = REGISTRY / "sbti" / f"companies-excel_{today}.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_get(SBTI_URL))
    print(f"sbti -> {out} ({out.stat().st_size:,} bytes)")
    return out


def snapshot_climatetrace(today: str, page: int = 100, pause: float = 0.5) -> Path:
    out = REGISTRY / "climatetrace" / f"assets_IND_{today}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        for sub in CT_SUBSECTORS:
            for year in CT_YEARS:
                offset = 0
                while True:
                    q = urllib.parse.urlencode({"countries": "IND", "subsectors": sub, "year": year,
                                                "limit": page, "offset": offset})
                    assets = json.loads(_get(f"{CT_API}?{q}")).get("assets") or []
                    for a in assets:
                        summary = next((s for s in a.get("EmissionsSummary") or [] if s.get("Gas") == "co2e_100yr"), {})
                        owners = sorted({o.get("CompanyName") for o in a.get("Owners") or [] if o.get("CompanyName")})
                        fh.write(json.dumps({
                            "asset_id": a.get("Id"), "name": a.get("Name"), "subsector": a.get("Sector") or sub,
                            "queried_subsector": sub, "year": year, "owners": owners,
                            "co2e_100yr_t": summary.get("EmissionsQuantity"),
                            "reporting_entity": a.get("ReportingEntity"), "snapshot_date": today,
                        }, ensure_ascii=False) + "\n")
                        n += 1
                    time.sleep(pause)
                    if len(assets) < page:
                        break
                    offset += page
            print(f"  climatetrace {sub}: done ({n} rows so far)", flush=True)
    print(f"climatetrace -> {out} ({n} rows)")
    return out


NZT_SITE = "https://zerotracker.net"


def _js_string(src: str, start: int) -> str:
    """The JavaScript single-quoted string literal that begins at src[start] (after the quote), unescaped."""
    end = start
    while src[end] != "'":
        end += 2 if src[end] == "\\" else 1
    escapes = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}

    def unescape(m: "re.Match") -> str:
        e = m.group(1)
        return chr(int(e[1:], 16)) if e[0] in "ux" and len(e) > 1 else escapes.get(e, e)
    return re.sub(r"\\(u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)", unescape, src[start:end], flags=re.S)


def snapshot_nzt(today: str) -> Path:
    out = REGISTRY / "nzt" / f"companies_IND_{today}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    html = _get(NZT_SITE + "/").decode("utf-8", "replace")
    records = None
    for chunk in sorted(set(re.findall(r'/_next/static/[^"]+?\.js', html))):
        js = _get(NZT_SITE + chunk).decode("utf-8", "replace")
        for m in re.finditer(r"JSON\.parse\('", js):
            if js.startswith('[{"last_updated"', m.end()):
                records = json.loads(_js_string(js, m.end()))
                break
        if records:
            break
    if not records:
        raise RuntimeError("Net Zero Tracker records not found in the site bundle; the site layout changed")
    india = [r for r in records if r.get("actor_type") == "Company" and r.get("country") == "IND"]
    with open(out, "w", encoding="utf-8") as f:
        for r in india:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"nzt -> {out} ({len(india)} Indian companies of {len(records)} actors)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["sbti", "climatetrace", "nzt"], default=None)
    args = ap.parse_args()
    today = date.today().isoformat()
    if args.only in (None, "sbti"):
        snapshot_sbti(today)
    if args.only in (None, "climatetrace"):
        snapshot_climatetrace(today)
    if args.only in (None, "nzt"):
        snapshot_nzt(today)
    return 0


if __name__ == "__main__":
    sys.exit(main())
