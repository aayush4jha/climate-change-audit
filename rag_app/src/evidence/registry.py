"""Registry evidence (pipeline stage 4b): exact lookups by ISIN, not embeddings.

Registry data is already structured; embedding its rows would only add
retrieval error. Each lookup returns Evidence items with a stable id and the
snapshot date, so a verdict can always say *which* version of a registry it
relied on.

Sources (dated snapshots written by scripts/snapshot_registries.py):

  SBTi Target Dashboard   data/registry/sbti/companies-excel_<date>.xlsx
      near-term / long-term / net-zero status, target classification and
      year, full target language, status reason ("Expired commitment" …).
  Climate TRACE           data/registry/climatetrace/assets_IND_<date>.jsonl
      independent, model-based plant-level CO2e for Indian assets with owner
      names; summed per company and CALENDAR year (Climate TRACE does not use
      Indian fiscal years — never compare the two without saying so). Owner
      shares are not in the snapshot, so a plant with several owners counts
      fully toward each; the evidence text says how many assets were summed.

Company matching: SBTi rows by ISIN when present, else by name; Climate TRACE
owners by name. Names go through companies.lookup(), which matches exact
normalised names and hand-maintained aliases only — never fuzzy.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from .. import companies
from .records import Evidence

REGISTRY = Path(__file__).resolve().parents[2] / "data" / "registry"


def _latest(pattern: str, folder: Path) -> Optional[Path]:
    files = sorted(folder.glob(pattern))
    return files[-1] if files else None


def _snapshot_date(path: Path) -> str:
    return path.stem.rsplit("_", 1)[-1]


def _clean(v):
    """NaN / NaT -> None, timestamps -> ISO dates, floats that are whole -> int."""
    try:
        import pandas as pd
        if v is None or (not isinstance(v, (list, dict, str)) and pd.isna(v)):
            return None
        if isinstance(v, pd.Timestamp):
            return v.date().isoformat()
    except Exception:
        pass
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


# ------------------------------------------------------------------ SBTi

@lru_cache(maxsize=2)
def _sbti(path: Optional[str]) -> Dict[str, dict]:
    """ISIN -> SBTi row, for companies in data/companies.csv."""
    if not path:
        return {}
    import pandas as pd
    df = pd.read_excel(path, sheet_name=0)
    out: Dict[str, dict] = {}
    for row in df.to_dict("records"):
        row = {k: _clean(v) for k, v in row.items()}
        company = companies.lookup(isin=row.get("isin")) if row.get("isin") else None
        company = company or companies.lookup(name=row.get("company_name") or "")
        if company and company.isin not in out:
            out[company.isin] = {**row, "_matched_by": "isin" if row.get("isin") else "name"}
    return out


def sbti_path() -> Optional[Path]:
    return _latest("companies-excel_*.xlsx", REGISTRY / "sbti")


def sbti_status(company_id: str) -> Optional[dict]:
    """The company's SBTi record, or None if it is not in the dashboard."""
    p = sbti_path()
    return _sbti(str(p) if p else None).get(company_id)


def sbti_evidence(company_id: str) -> List[Evidence]:
    p = sbti_path()
    if p is None:
        return []
    row = sbti_status(company_id)
    date = _snapshot_date(p)
    cite = f"SBTi Target Dashboard export, snapshot {date}"
    if row is None:
        return [Evidence(evidence_id=f"registry:sbti:{company_id}", source_type="registry", company_id=company_id,
                         text=f"The listed company (ISIN {company_id}) does not appear under its own name or ISIN "
                              f"in the SBTi Target Dashboard (snapshot {date}). Parent or group entities may be "
                              f"listed separately; this is not evidence that no group-level target exists.",
                         url_or_citation=cite, date=date, meta={"registry": "sbti", "found": False})]
    parts = [f"SBTi Target Dashboard (snapshot {date}) lists {row.get('company_name')}"]
    if row.get("near_term_status"):
        parts.append(f"near-term status: {row['near_term_status']}")
        if row.get("near_term_target_classification") or row.get("near_term_target_year"):
            parts.append(f"near-term classification {row.get('near_term_target_classification') or 'n/a'}, "
                         f"target year {row.get('near_term_target_year') or 'n/a'}")
    if row.get("long_term_status"):
        parts.append(f"long-term status: {row['long_term_status']}")
    if row.get("net_zero_status"):
        parts.append(f"net-zero status: {row['net_zero_status']}"
                     + (f", net-zero year {row['net_zero_year']}" if row.get("net_zero_year") else ""))
    if row.get("status_reason"):
        parts.append(f"status reason: {row['status_reason']}")
    if row.get("full_target_language"):
        parts.append(f"target language: {str(row['full_target_language'])[:1200]}")
    return [Evidence(evidence_id=f"registry:sbti:{company_id}", source_type="registry", company_id=company_id,
                     text="; ".join(parts) + ".", url_or_citation=cite, date=date,
                     meta={"registry": "sbti", "found": True, "matched_by": row["_matched_by"],
                           "date_updated": row.get("date_updated")})]


# ------------------------------------------------------------------ Climate TRACE

@lru_cache(maxsize=2)
def _climatetrace(path: Optional[str]) -> Dict[str, Dict[int, dict]]:
    """ISIN -> calendar year -> {total_t, assets: [...]}, for registered companies."""
    if not path:
        return {}
    out: Dict[str, Dict[int, dict]] = {}
    seen = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            a = json.loads(line)
            if a.get("co2e_100yr_t") is None:
                continue
            for owner in a.get("owners") or []:
                company = companies.lookup(name=owner, include_group=True)
                if not company:
                    continue
                via_group = companies.lookup(name=owner) is None
                key = (company.isin, a["year"], a["asset_id"])
                if key in seen:                     # an asset can appear under two queried subsectors
                    continue
                seen.add(key)
                y = out.setdefault(company.isin, {}).setdefault(a["year"], {"total_t": 0.0, "assets": [],
                                                                             "subsidiaries": set()})
                y["total_t"] += float(a["co2e_100yr_t"])
                y["assets"].append({"name": a["name"], "subsector": a["subsector"], "t": a["co2e_100yr_t"],
                                    "owner": owner})
                if via_group:
                    y["subsidiaries"].add(owner)
    return out


def climatetrace_path() -> Optional[Path]:
    return _latest("assets_IND_*.jsonl", REGISTRY / "climatetrace")


def climate_trace_emissions(company_id: str) -> Dict[int, dict]:
    p = climatetrace_path()
    return _climatetrace(str(p) if p else None).get(company_id, {})


def climatetrace_evidence(company_id: str) -> List[Evidence]:
    p = climatetrace_path()
    if p is None:
        return []
    date = _snapshot_date(p)
    out = []
    for year, d in sorted(climate_trace_emissions(company_id).items()):
        top = sorted(d["assets"], key=lambda a: -(a["t"] or 0))[:3]
        out.append(Evidence(
            evidence_id=f"registry:climatetrace:{company_id}:{year}", source_type="registry", company_id=company_id,
            text=(f"Climate TRACE (independent satellite/model-based estimate, snapshot {date}) attributes "
                  f"{d['total_t']:,.0f} tCO2e to {len(d['assets'])} Indian assets owned by the company in calendar "
                  f"year {year} (largest: " + "; ".join(f"{a['name']} {a['t']:,.0f} t" for a in top) + "). "
                  f"Calendar year, not fiscal year; plants with several owners are counted in full."
                  + (f" Includes wholly-owned subsidiaries: {', '.join(sorted(d['subsidiaries']))}."
                     if d["subsidiaries"] else "")),
            url_or_citation=f"Climate TRACE API v6, assets?countries=IND, snapshot {date}", date=date,
            meta={"registry": "climatetrace", "year": year, "total_t": d["total_t"], "n_assets": len(d["assets"]),
                  "subsidiaries": sorted(d["subsidiaries"])}))
    return out


# ------------------------------------------------------------------ Net Zero Tracker

@lru_cache(maxsize=2)
def _nzt(path: Optional[str]) -> Dict[str, dict]:
    """ISIN -> Net Zero Tracker record. Exact ISIN first; otherwise the same issuer's
    equity ISIN (first 9 characters: country, issuer code, security type), which
    covers a share-class or re-issued ISIN such as Tata Steel's partly-paid line."""
    if not path:
        return {}
    out: Dict[str, dict] = {}
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for row in rows:
        isin = (row.get("isin_id") or "").upper()
        company = companies.lookup(isin=isin) if isin else None
        if company:
            out[company.isin] = {**row, "_matched_by": "isin"}
    for row in rows:
        isin = (row.get("isin_id") or "").upper()
        if len(isin) == 12 and not companies.lookup(isin=isin):
            for c in companies.all_companies():
                if c.isin[:9] == isin[:9] and c.isin not in out:
                    out[c.isin] = {**row, "_matched_by": "issuer_isin"}
    return out


def nzt_path() -> Optional[Path]:
    return _latest("companies_IND_*.jsonl", REGISTRY / "nzt")


def nzt_evidence(company_id: str) -> List[Evidence]:
    p = nzt_path()
    if p is None:
        return []
    row = _nzt(str(p)).get(company_id)
    date = _snapshot_date(p)
    cite = f"Net Zero Tracker (zerotracker.net, CC BY 4.0), snapshot {date}"
    if row is None:
        return [Evidence(evidence_id=f"registry:nzt:{company_id}", source_type="registry", company_id=company_id,
                         text=f"The listed company (ISIN {company_id}) is not covered by Net Zero Tracker (snapshot "
                              f"{date}), which tracks the largest listed companies; absence is not evidence of no target.",
                         url_or_citation=cite, date=date, meta={"registry": "nzt", "found": False})]
    parts = [f"Net Zero Tracker (snapshot {date}; record updated {str(row.get('last_updated') or 'n/a')[:10]}) "
             f"records for {row.get('name')}: end target {row.get('end_target') or 'none'}"]
    if row.get("end_target_year"):
        parts.append(f"target year {row['end_target_year']}")
    if row.get("end_target_baseline_year") or row.get("end_target_percentage_reduction"):
        parts.append(f"baseline {row.get('end_target_baseline_year') or 'n/a'}, "
                     f"reduction {row.get('end_target_percentage_reduction') or 'n/a'}")
    if row.get("end_target_status"):
        parts.append(f"status: {row['end_target_status']}")
    if row.get("interim_target") and row.get("interim_target") != "No target":
        parts.append(f"interim target ({row['interim_target']}) year {row.get('interim_target_year') or 'n/a'}"
                     + (f", reduction {row['interim_target_percentage_reduction']}"
                        if row.get("interim_target_percentage_reduction") else ""))
    for k, label in (("scope_1_coverage", "Scope 1 coverage"), ("scope_2_coverage", "Scope 2 coverage"),
                     ("scope_3_coverage", "Scope 3 coverage"), ("has_plan", "published plan"),
                     ("reporting_mechanism", "reporting"), ("carbon_credits", "use of carbon credits"),
                     ("offset_conditions", "offset conditions")):
        if row.get(k):
            parts.append(f"{label}: {row[k]}")
    if row.get("end_target_text"):
        parts.append(f"target text: {' '.join(str(row['end_target_text']).split())[:600]}")
    return [Evidence(evidence_id=f"registry:nzt:{company_id}", source_type="registry", company_id=company_id,
                     text="; ".join(parts) + ".", url_or_citation=row.get("source_url") or cite, date=date,
                     meta={"registry": "nzt", "found": True, "matched_by": row["_matched_by"], "citation": cite})]


def registry_evidence(company_id: str) -> List[Evidence]:
    """Every registry fact about a company, as evidence items."""
    return sbti_evidence(company_id) + climatetrace_evidence(company_id) + nzt_evidence(company_id)
