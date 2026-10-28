"""Deterministic numeric checking of target claims (pipeline stage 5, control 4).

All arithmetic happens here, in Python — never in the LLM (RQ3). The judge
receives this module's output as a fact.

check_target(claim, rows) — for a reduction target such as "cut Scope 1+2
emissions 21.7% from FY2019-20 to FY2029-30", using the report's metric rows
(climate.extract_document_metric_rows, primary rows only):

  baseline_value       emissions in the baseline fiscal year
  latest_value / year  most recent reported emissions
  change_to_date       (latest - baseline) / baseline
  required_annual      compound annual rate needed: (1 - target)^(1/years) - 1
  observed_annual      compound annual rate so far
  projected_change     least-squares linear trend over every reported year,
                       extrapolated to the target year, relative to baseline
  status               on_track | off_track | insufficient_data

  Absolute targets use absolute emissions (Scope 1 + Scope 2 summed when no
  combined row exists); claims whose metric or span mentions intensity use the
  physical-output intensity series, else the per-turnover one.

  insufficient_data is returned — with whatever was computable, e.g. the
  year-on-year trend — when the baseline year is not reported, fewer than two
  years exist, or the claim is not a quantified reduction target. It is never
  guessed around.

cross_year_flags(claims) — the same company's target claims across reports:
  baseline_year_changed, baseline_value_changed (> 1%), target_year_moved,
  target_value_changed.

Years follow the claim schema: a fiscal year is identified by its start year
(2019 = FY2019-20), matching metric rows' "2019-20".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

ON_TRACK, OFF_TRACK, INSUFFICIENT = "on_track", "off_track", "insufficient_data"


def fy_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def fy_start(label: str) -> int:
    return int(label[:4])


@dataclass
class NumericCheck:
    claim_id: str
    status: str
    reason: str
    series: str = ""
    unit: Optional[str] = None
    target_reduction: Optional[float] = None       # 0.217 for "21.7%"
    baseline_year: Optional[int] = None
    target_year: Optional[int] = None
    baseline_value: Optional[float] = None
    latest_year: Optional[int] = None
    latest_value: Optional[float] = None
    change_to_date: Optional[float] = None
    required_annual: Optional[float] = None
    observed_annual: Optional[float] = None
    projected_change: Optional[float] = None
    yoy_change: Optional[float] = None            # last two reported years, when nothing else is computable
    values: Dict[int, float] = field(default_factory=dict)
    sources: List[dict] = field(default_factory=list)   # page / doc of every number used

    def to_dict(self) -> dict:
        return asdict(self)


def _series(rows: Sequence[dict], claim) -> tuple:
    """(name, unit, {start_year: value}, sources) for the claim's metric."""
    text = f"{claim.metric or ''} {claim.verbatim_span}".lower()
    primary = [r for r in rows if r.get("is_primary", True) and r.get("canonical_value") is not None]

    def pick(metric):
        out, src, unit = {}, {}, None
        for r in primary:
            if r["metric"] == metric:
                y = fy_start(r["fiscal_year"])
                out[y] = float(r["canonical_value"])
                src[y] = {"metric": metric, "fiscal_year": r["fiscal_year"], "page": r["page"], "doc_id": r["doc_id"]}
                unit = r.get("canonical_unit")
        return out, src, unit

    if "intensity" in text or claim.claim_type == "intensity":
        for metric in ("scope1_2_intensity_physical", "scope1_2_intensity"):
            vals, src, unit = pick(metric)
            if vals:
                return metric, unit, vals, src
        return "scope1_2_intensity", None, {}, {}

    scopes = set(claim.scope or ["1", "2"])
    if scopes == {"1", "2"}:
        vals, src, unit = pick("scope1_2_emissions")
        if vals:
            return "scope1_2_emissions", unit, vals, src
        s1, src1, unit = pick("scope1_emissions")
        s2, src2, _ = pick("scope2_emissions")
        years = sorted(set(s1) & set(s2))
        return ("scope1+scope2_emissions", unit, {y: s1[y] + s2[y] for y in years},
                {y: [src1[y], src2[y]] for y in years})
    metric = {frozenset({"1"}): "scope1_emissions", frozenset({"2"}): "scope2_emissions",
              frozenset({"3"}): "scope3_emissions"}.get(frozenset(scopes), "scope1_2_emissions")
    vals, src, unit = pick(metric)
    return metric, unit, vals, src


def _trend_projection(values: Dict[int, float], year: int) -> Optional[float]:
    """Least-squares straight line through all reported years, evaluated at `year`."""
    if len(values) < 2:
        return None
    xs, ys = list(values), [values[x] for x in values]
    n, mx, my = len(xs), sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my + slope * (year - mx)


def check_target(claim, rows: Sequence[dict]) -> NumericCheck:
    """Progress of one reduction target against reported emissions (see module doc)."""
    out = NumericCheck(claim_id=claim.claim_id, status=INSUFFICIENT, reason="",
                       baseline_year=claim.baseline_year, target_year=claim.target_year)
    if claim.claim_type not in ("pct_reduction", "intensity") or claim.value is None or (claim.unit or "").strip() != "%":
        out.reason = "not a quantified percentage reduction target"
        return out
    out.target_reduction = abs(float(claim.value)) / 100.0
    name, unit, values, sources = _series(rows, claim)
    out.series, out.unit, out.values = name, unit, dict(sorted(values.items()))
    out.sources = [s for y in sorted(sources) for s in (sources[y] if isinstance(sources[y], list) else [sources[y]])]

    years = sorted(values)
    if len(years) >= 2:
        out.yoy_change = values[years[-1]] / values[years[-2]] - 1 if values[years[-2]] else None
    if years:
        out.latest_year, out.latest_value = years[-1], values[years[-1]]
    if claim.baseline_year is None or claim.target_year is None:
        out.reason = "baseline or target year not stated"
        return out
    if claim.baseline_year not in values:
        out.reason = (f"baseline FY{fy_label(claim.baseline_year)} not reported "
                      f"(reported: {', '.join('FY' + fy_label(y) for y in years) or 'none'})")
        return out
    base = values[claim.baseline_year]
    if not years or years[-1] <= claim.baseline_year or base <= 0:
        out.reason = "no reported year after the baseline"
        out.baseline_value = base
        return out

    span_target = claim.target_year - claim.baseline_year
    span_so_far = years[-1] - claim.baseline_year
    out.baseline_value = base
    out.change_to_date = out.latest_value / base - 1
    out.required_annual = (1 - out.target_reduction) ** (1 / span_target) - 1 if span_target > 0 else None
    out.observed_annual = (out.latest_value / base) ** (1 / span_so_far) - 1 if out.latest_value > 0 else None
    projected = _trend_projection(values, claim.target_year)
    out.projected_change = projected / base - 1 if projected is not None else None

    reached = out.change_to_date <= -out.target_reduction
    on_pace = (out.projected_change is not None and out.projected_change <= -out.target_reduction) or \
              (out.observed_annual is not None and out.required_annual is not None
               and out.observed_annual <= out.required_annual)
    out.status = ON_TRACK if reached or on_pace else OFF_TRACK
    out.reason = ("target already met" if reached else
                  "observed reduction pace meets the required pace" if on_pace else
                  "observed pace and trend projection fall short of the target")
    return out


def cross_year_flags(claims: Sequence) -> List[dict]:
    """Changes to the same company's target between reports of different years.

    Targets are matched by (company, claim_type, scope). Compared field by
    field between consecutive report years.
    """
    groups: Dict[tuple, list] = {}
    for c in claims:
        if c.claim_type in ("pct_reduction", "net_zero", "intensity", "renewable_share") and c.target_year:
            groups.setdefault((c.company_id, c.claim_type, tuple(c.scope or ())), []).append(c)
    flags = []
    for (company, ctype, scope), cs in groups.items():
        by_fy: Dict[str, object] = {}
        for c in sorted(cs, key=lambda c: c.fiscal_year):
            by_fy.setdefault(c.fiscal_year, c)
        ordered = list(by_fy.values())
        for prev, cur in zip(ordered, ordered[1:]):
            base = {"company_id": company, "claim_type": ctype, "scope": list(scope),
                    "from_fy": prev.fiscal_year, "to_fy": cur.fiscal_year,
                    "claim_ids": [prev.claim_id, cur.claim_id]}
            if prev.baseline_year and cur.baseline_year and prev.baseline_year != cur.baseline_year:
                flags.append({**base, "flag": "baseline_year_changed", "before": prev.baseline_year, "after": cur.baseline_year})
            if prev.target_year != cur.target_year:
                flags.append({**base, "flag": "target_year_moved", "before": prev.target_year, "after": cur.target_year})
            if prev.value is not None and cur.value is not None and prev.value != cur.value:
                flags.append({**base, "flag": "target_value_changed", "before": prev.value, "after": cur.value})
    return flags


def baseline_value_flags(rows_by_report: Dict[str, Sequence[dict]], metric: str = "scope1_emissions",
                         tolerance: float = 0.01) -> List[dict]:
    """The same fiscal year's figure reported differently by two reports (restatement).

    rows_by_report maps report fiscal year -> that report's metric rows. A value
    for one FY that differs by more than `tolerance` between reports is flagged.
    """
    seen: Dict[str, tuple] = {}
    flags = []
    for report_fy in sorted(rows_by_report):
        for r in rows_by_report[report_fy]:
            if r["metric"] != metric or not r.get("is_primary", True) or r.get("canonical_value") is None:
                continue
            fy, v = r["fiscal_year"], float(r["canonical_value"])
            if fy in seen:
                prev_fy, prev_v = seen[fy]
                if prev_v and abs(v - prev_v) / abs(prev_v) > tolerance:
                    flags.append({"flag": "baseline_value_changed", "metric": metric, "fiscal_year": fy,
                                  "reported_in": [prev_fy, report_fy], "before": prev_v, "after": v,
                                  "relative_change": v / prev_v - 1})
            else:
                seen[fy] = (report_fy, v)
    return flags
