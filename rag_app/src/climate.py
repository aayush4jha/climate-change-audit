"""Climate quantities: units, normalisation, scope labels and metric rows.

Two jobs, both deterministic (regex and arithmetic, no model calls):

1. Text facts for enrichment — find every climate quantity in a chunk
   ("1,20,345 tCO2e", "4.2 TJ", "Scope 1 and 2", "by 2030 from a 2019
   baseline") so enrichment.py can surface them next to the source text.

2. Structured metric rows — turn a BRSR Principle 6 table into rows

     {fiscal_year, metric, scope, value, unit, canonical_value,
      canonical_unit, conversion, page, chunk_id, row_label}

   that the numeric checker (Phase 7) computes on and the XBRL benchmark
   scores. Every conversion is recorded next to the converted number, so a
   reviewer can always get back to the figure as printed.

Canonical units:
    emissions   tCO2e        (kgCO2e, ktCO2e, MtCO2e; tCO2 is kept as CO2e and flagged)
    energy      GJ           (MJ, TJ, PJ, kWh, MWh, GWh)
    water       kL           (litres, m3, ML)
    intensity   <base>/₹ crore  (per rupee and per lakh are rescaled)

Indian digit grouping ("1,20,345.67") is handled by stripping separators, never
by assuming groups of three.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from . import brsr


# ---------------------------------------------------------------- units

# (pattern, canonical unit, factor to canonical, dimension). Order matters:
# longer and more specific spellings come first.
# "CO2" is matched as co\s*2 because subscripts extract as "CO 2". "Mt" (mega)
# is matched case-sensitively: in Indian reports "MT" / "MTCO2e" means METRIC
# tonnes, and reading it as megatonnes would be a 10^6 error.
_UNIT_TABLE: List[Tuple[str, str, float, str]] = [
    (r"(?-i:Mt)\s*co\s*2\s*-?\s*e(?:q)?|million\s+(?:metric\s+)?(?:tonnes?\s+(?:of\s+)?|t\s*)co\s*2\s*-?\s*(?:e|eq|equivalent)", "tCO2e", 1e6, "emissions"),
    (r"million\s+(?:metric\s+)?(?:tonnes?\s+(?:of\s+)?|t\s*)co\s*2\b", "tCO2", 1e6, "emissions"),
    (r"kt\s*co\s*2\s*-?\s*e(?:q)?|thousand\s+(?:metric\s+)?(?:tonnes?\s+(?:of\s+)?|t\s*)co\s*2\s*-?\s*(?:e|eq|equivalent)", "tCO2e", 1e3, "emissions"),
    (r"kg\s*(?:of\s+)?co\s*2\s*-?\s*(?:e(?:q)?|equivalent)", "tCO2e", 1e-3, "emissions"),
    (r"(?:metric\s+)?(?:tonnes?|tons?|mt)\s+(?:of\s+)?co\s*2\s*-?\s*(?:e\b|eq|equivalent)|t\s*co\s*2\s*-?\s*e(?:q)?|mt\s*co\s*2\s*-?\s*e(?:q)?", "tCO2e", 1.0, "emissions"),
    (r"(?:metric\s+)?(?:tonnes?|tons?|mt)\s+(?:of\s+)?co\s*2\b|t\s*co\s*2\b", "tCO2", 1.0, "emissions"),
    (r"peta\s*joules?|\bpj\b", "GJ", 1e6, "energy"),
    (r"tera\s*joules?|\btj\b", "GJ", 1e3, "energy"),
    (r"giga\s*joules?|\bgj\b", "GJ", 1.0, "energy"),
    (r"mega\s*joules?|\bmj\b", "GJ", 1e-3, "energy"),
    (r"\bgwh\b", "GJ", 3600.0, "energy"),
    (r"\bmwh\b", "GJ", 3.6, "energy"),
    (r"\bkwh\b", "GJ", 0.0036, "energy"),
    (r"mega\s*litres?|\bml\b", "kL", 1e3, "water"),
    (r"kilo\s*-?\s*lit(?:re|er)s?|\bkl\b", "kL", 1.0, "water"),
    (r"cubic\s+met(?:re|er)s?|\bm3\b|\bm³", "kL", 1.0, "water"),
    (r"\blit(?:re|er)s?\b", "kL", 1e-3, "water"),
    (r"%|per\s*cent", "%", 1.0, "share"),
    (r"(?:metric\s+)?tonnes?\b|\bmt\b|\btons?\b", "t", 1.0, "mass"),
]
_UNIT_RES = [(re.compile(p, re.IGNORECASE), unit, factor, dim) for p, unit, factor, dim in _UNIT_TABLE]

# Turnover denominators for intensity metrics, rescaled to "per ₹ crore".
_PER_RUPEE_RE = re.compile(
    r"(?:per|/)\s*\(?\s*(?:₹|rs\.?|inr\.?|rupees?)\s*\)?\s*(crores?|cr\.?|lakhs?|lacs?|million|mn)?(?![a-z])|"
    r"(?:per|/)\s*(crores?|cr\.?|lakhs?|lacs?)\s*(?:of\s+)?(?:₹|rs\.?|inr\.?|rupees?)?|"
    r"per\s+rupee",
    re.IGNORECASE,
)
_DENOMINATOR_TO_CRORE = {None: 1e7, "crore": 1.0, "crores": 1.0, "cr": 1.0, "lakh": 100.0, "lakhs": 100.0,
                         "lac": 100.0, "lacs": 100.0, "million": 10.0, "mn": 10.0}


@dataclass
class Unit:
    raw: str
    canonical: str
    factor: float
    dimension: str
    note: str = ""


def parse_unit(text: str) -> Optional[Unit]:
    """Identify the unit in a cell, header or label. None when there is none.

    An intensity ("tCO2e per rupee of turnover") becomes canonical
    "tCO2e/₹ crore" with the denominator rescale folded into `factor`.
    """
    if not text:
        return None
    base = None
    for rx, unit, factor, dim in _UNIT_RES:
        m = rx.search(text)
        if m:
            base = Unit(raw=m.group(0), canonical=unit, factor=factor, dimension=dim)
            break
    # The LAST denominator wins: labels often describe the metric first ("per
    # rupee of turnover adjusted for PPP") and state the unit at the end
    # ("(GJ/Crore)"), and the stated unit is what the number is in.
    pers = list(_PER_RUPEE_RE.finditer(text))
    per = pers[-1] if pers else None
    if per and base is not None and base.dimension != "share":
        word = (per.group(1) or per.group(2) or "").lower().rstrip(".") or None
        if word == "cr":
            word = "crore"
        scale = _DENOMINATOR_TO_CRORE.get(word, 1e7)
        return Unit(
            raw=f"{base.raw} {per.group(0)}",
            canonical=f"{base.canonical}/₹ crore",
            factor=base.factor * scale,
            dimension="intensity",
            note=f"per {word or 'rupee'} -> per crore x{scale:g}" if scale != 1 else "",
        )
    usd = re.search(r"(?:per|/)\s*(million|mn|thousand)?\s*(?:usd|us\$|\$)", text, re.IGNORECASE)
    if usd and base is not None and base.dimension != "share":
        scale = {"million": 1.0, "mn": 1.0, "thousand": 1e3}.get((usd.group(1) or "").lower(), 1e6)
        return Unit(raw=f"{base.raw} {usd.group(0)}", canonical=f"{base.canonical}/million USD",
                    factor=base.factor * scale, dimension="intensity",
                    note="per USD (PPP), not convertible to rupees")
    if base and base.canonical == "tCO2":
        base.note = "reported as CO2, not CO2e"
    return base


_NUMBER_CELL_RE = re.compile(r"^\(?-?\s*[\d,]*\.?\d+\)?$")
# Thousands grouping, Indian ("12,34,567") or Western ("1,234,567").
_GROUPED_RE = re.compile(r"^\d{1,3}(?:(?:,\d{2})*,\d{3}|(?:,\d{3})+)$")


def parse_number(cell: str) -> Optional[float]:
    """'1,20,345.67' -> 120345.67; '(12.5)' -> -12.5; 'NA', '-', 'Nil' -> None.

    Footnote markers and stray unit text are stripped first; anything that still
    is not a single number returns None rather than a guess.
    """
    if cell is None:
        return None
    s = str(cell).strip()
    s = re.sub(r"[*#†‡^]+|\[\d+\]|\(\d\)$", "", s).strip()
    s = re.sub(r"(?i)\s*(tco2e?|gj|kl|mwh|%|crore|cr)\.?$", "", s).strip()
    if not s or s.lower() in {"-", "–", "—", "na", "n/a", "nil", "not applicable", "nr"}:
        return None
    if not _NUMBER_CELL_RE.match(s.replace(" ", "")):
        return None
    negative = s.startswith("(") and s.endswith(")") or s.lstrip("(").startswith("-")
    integer = re.sub(r"[^\d,.]", "", s).split(".")[0]
    if "," in integer and not _GROUPED_RE.match(integer):
        # "1,95,77724": a footnote marker glued to "1,95,777". Neither Indian
        # (1,95,777) nor Western (195,777) grouping, so not a number to trust.
        return None
    digits = re.sub(r"[^\d.]", "", s)
    if not digits or digits.count(".") > 1:
        return None
    value = float(digits)
    return -value if negative else value


# ---------------------------------------------------------------- text facts

_QUANTITY_RE = re.compile(
    r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*"
    r"((?:million|thousand|mn|lakh|crore)\s+)?"
    r"(m?t\s*co2\s*-?\s*e(?:q)?|kt\s*co2e?|kg\s*co2e?|t\s*co2|(?:metric\s+)?tonnes?\s+(?:of\s+)?co2(?:\s*(?:e|eq|equivalent))?"
    r"|[pgtm]j|giga\s*joules?|tera\s*joules?|[kmg]wh|kilo\s*-?\s*lit(?:re|er)s?|kl|m3|%)"
    r"(?![A-Za-z])",
    re.IGNORECASE,
)
_SCOPE_RE = re.compile(
    r"\bscope[\s-]*(1|2|3|i{1,3})\b(?:\s*(?:,|and|&|\+|/)\s*(?:scope\s*)?(1|2|3|i{1,3})\b)?"
    r"(?:\s*(?:,|and|&|\+|/)\s*(?:scope\s*)?(1|2|3|i{1,3})\b)?",
    re.IGNORECASE,
)
_ROMAN = {"i": "1", "ii": "2", "iii": "3"}
_BASELINE_RE = re.compile(
    r"(?:base(?:line)?\s*(?:year)?\s*(?:of|:)?\s*((?:FY\s*)?(?:19|20)\d{2}(?:\s*-\s*\d{2,4})?|FY\s*\d{2}(?!\d))"
    r"|(?:from|against|compared\s+(?:to|with)|vs\.?)\s+(?:a\s+|the\s+)?((?:FY\s*)?(?:19|20)\d{2}(?:\s*-\s*\d{2,4})?|FY\s*\d{2}(?!\d))\s*(?:base(?:line)?|levels?|base\s*year))",
    re.IGNORECASE,
)
_TARGET_RE = re.compile(r"\b(?:by|before|until|till|target\s+year)\s+(?:FY\s*|CY\s*)?((?:20)\d{2})\b", re.IGNORECASE)


def parse_scopes(text: str) -> List[str]:
    """Every scope number mentioned, e.g. 'Scope 1 and 2' -> ['1', '2']."""
    out: List[str] = []
    for m in _SCOPE_RE.finditer(text or ""):
        for g in m.groups():
            if g:
                n = _ROMAN.get(g.lower(), g)
                if n not in out:
                    out.append(n)
    return sorted(out)


def _year_of(raw: Optional[str]) -> Optional[int]:
    """Calendar year for a stated year; fiscal years map to their START year.

    '2019' -> 2019; 'FY2019-20' and '2019-20' -> 2019; Indian 'FY2020' / 'FY20'
    name the year ending March 2020, i.e. FY2019-20 -> 2019.
    """
    if not raw:
        return None
    if "-" in raw or raw.strip().upper().startswith("FY"):
        fy = brsr.normalize_fiscal_year(raw)
        if fy:
            return int(fy[:4])
    m = re.search(r"(?:19|20)\d{2}", raw)
    return int(m.group(0)) if m else None


def parse_baseline_year(text: str) -> Optional[int]:
    """First baseline year stated in the text ('vs FY2019 baseline' -> 2019)."""
    m = _BASELINE_RE.search(text or "")
    return _year_of(m.group(1) or m.group(2)) if m else None


def parse_target_year(text: str) -> Optional[int]:
    """First target year stated in the text ('net zero by 2040' -> 2040)."""
    m = _TARGET_RE.search(text or "")
    return int(m.group(1)) if m else None


def extract_climate_facts(text: str, limit: int = 16) -> List[str]:
    """Climate quantities in a chunk, each with its canonical form.

    e.g. "1,20,345 tCO2e [=120345 tCO2e]", "4.2 TJ [=4200 GJ]", plus one
    "Scopes: 1, 2" / "Baseline year" / "Target year" line when present.
    """
    facts: List[str] = []
    for m in _QUANTITY_RE.finditer(text or ""):
        value = parse_number(m.group(1))
        unit = parse_unit(m.group(3))
        if value is None or unit is None:
            continue
        multiplier = {"million": 1e6, "mn": 1e6, "thousand": 1e3, "lakh": 1e5, "crore": 1e7}.get(
            (m.group(2) or "").strip().lower(), 1.0)
        canonical = value * multiplier * unit.factor
        printed = m.group(0).strip()
        if unit.canonical == "%" or (multiplier == 1.0 and unit.factor == 1.0):
            facts.append(printed)
        else:
            facts.append(f"{printed} [={canonical:,.4g} {unit.canonical}]")
    scopes = parse_scopes(text)
    if scopes:
        facts.append("Scopes: " + ", ".join(scopes))
    baseline = parse_baseline_year(text)
    if baseline:
        facts.append(f"Baseline year: {baseline}")
    target = parse_target_year(text)
    if target:
        facts.append(f"Target year: {target}")
    seen: set = set()
    return [f for f in facts if not (f in seen or seen.add(f))][:limit]


# ---------------------------------------------------------------- metric rows

# (metric name, pattern on the row label). First match wins, so combined and
# intensity rows are tested before their single-scope counterparts.
# BRSR reports up to three intensities per quantity: per rupee of turnover,
# per rupee adjusted for purchasing power parity (BRSR Core) and per unit of
# physical output. They are different numbers and must not collapse into one.
_PPP = r"(?=.*(?:purchasing\s+power\s+parity|\bppp\b))"
_PHYSICAL = r"(?=.*physical\s+output)"
_METRIC_PATTERNS: List[Tuple[str, re.Pattern]] = [(name, re.compile(p, re.IGNORECASE)) for name, p in [
    ("scope1_2_intensity_ppp", _PPP + r".*scope\s*1\s*(?:and|&|\+|,)\s*(?:scope\s*)?2"),
    ("scope1_2_intensity_physical", _PHYSICAL + r".*scope\s*1\s*(?:and|&|\+|,)\s*(?:scope\s*)?2"),
    ("scope3_intensity_ppp", _PPP + r".*scope\s*3"),
    ("scope3_intensity_physical", _PHYSICAL + r".*scope\s*3"),
    ("energy_intensity_ppp", _PPP + r".*energy"),
    ("energy_intensity_physical", _PHYSICAL + r".*energy"),
    ("water_intensity_ppp", _PPP + r".*water"),
    ("water_intensity_physical", _PHYSICAL + r".*water"),
    ("scope1_2_intensity", r"scope\s*1\s*(?:and|&|\+|,)\s*(?:scope\s*)?2.*(?:per\s|intensity|/\s*₹|turnover)|"
                           r"(?:intensity).*scope\s*1\s*(?:and|&|\+)\s*(?:scope\s*)?2"),
    ("scope1_2_emissions", r"scope\s*1\s*(?:and|&|\+|,)\s*(?:scope\s*)?2"),
    ("scope3_intensity", r"scope\s*3.*(?:per\s|intensity|turnover)"),
    ("scope3_emissions", r"scope\s*3"),
    ("scope1_emissions", r"scope\s*1\b(?!\s*(?:and|&|\+)\s*(?:scope\s*)?2)"),
    ("scope2_emissions", r"scope\s*2\b"),
    ("energy_intensity", r"energy\s+intensity|energy.*per\s+rupee|energy.*turnover"),
    ("renewable_energy", r"total\s+energy\s+consumed\s+from\s+renewable|total\s+energy\s+consumption\s+from\s+renewable|from\s+renewable\s+sources"),
    ("nonrenewable_energy", r"from\s+non[\s-]*renewable\s+sources"),
    ("total_energy", r"total\s+energy\s+consum"),
    ("water_intensity", r"water\s+intensity|water.*per\s+rupee|water.*turnover"),
    ("water_withdrawal", r"total\s+(?:volume\s+of\s+)?water\s+withdrawal"),
    ("water_consumption", r"total\s+(?:volume\s+of\s+)?water\s+consumption"),
    ("water_discharge", r"total\s+water\s+discharged?"),
    ("total_waste", r"total\s+(?:waste\s+generated|\(a\s*\+\s*b)"),
]]

_DEFAULT_UNITS = {
    "scope1_emissions": "tCO2e", "scope2_emissions": "tCO2e",
    "scope1_2_emissions": "tCO2e", "scope3_emissions": "tCO2e",
}
_METRIC_SCOPES = {
    "scope1_emissions": ["1"], "scope2_emissions": ["2"], "scope3_emissions": ["3"],
    "scope1_2_emissions": ["1", "2"], "scope1_2_intensity": ["1", "2"], "scope3_intensity": ["3"],
    "scope1_2_intensity_ppp": ["1", "2"], "scope1_2_intensity_physical": ["1", "2"],
    "scope3_intensity_ppp": ["3"], "scope3_intensity_physical": ["3"],
}
_METRIC_DIMENSION = {
    "scope1_emissions": "emissions", "scope2_emissions": "emissions",
    "scope1_2_emissions": "emissions", "scope3_emissions": "emissions",
    "scope1_2_intensity": "intensity", "scope3_intensity": "intensity",
    "energy_intensity": "intensity", "water_intensity": "intensity",
    "scope1_2_intensity_ppp": "intensity", "scope3_intensity_ppp": "intensity",
    "energy_intensity_ppp": "intensity", "water_intensity_ppp": "intensity",
    "scope1_2_intensity_physical": "physical", "scope3_intensity_physical": "physical",
    "energy_intensity_physical": "physical", "water_intensity_physical": "physical",
    "total_waste": "mass",
    "total_energy": "energy", "renewable_energy": "energy", "nonrenewable_energy": "energy",
    "water_withdrawal": "water", "water_consumption": "water", "water_discharge": "water",
}
_CURRENT_FY_RE = re.compile(r"current\s+(?:financial\s+)?year|\bCY\b", re.IGNORECASE)
_PREVIOUS_FY_RE = re.compile(r"previous\s+(?:financial\s+)?year|\bPY\b", re.IGNORECASE)
_FY_RANGE_RE = re.compile(r"(?:19|20)?\d{2}\s*[-–/]\s*(?:19|20)?\d{2}")


@dataclass
class MetricRow:
    """One reported value from a climate table, as printed and normalised."""
    doc_id: str
    company_id: str
    report_fiscal_year: str
    fiscal_year: str
    metric: str
    scope: Optional[List[str]]
    value: float
    unit: Optional[str]
    canonical_value: Optional[float]
    canonical_unit: Optional[str]
    conversion: str
    unit_inferred: bool
    page: int
    chunk_id: int
    row_label: str
    value_raw: str
    brsr_section: str = ""
    # First occurrence of (metric, fiscal_year) in reading order. BRSR puts
    # entity-level Essential Indicators before facility-level Leadership
    # Indicators (e.g. per-plant water in areas of water stress), so later
    # repeats are usually facility figures, not the company total.
    is_primary: bool = False
    fy_inferred: bool = False            # FY from BRSR's fixed "current | previous" column order

    def to_dict(self) -> dict:
        return asdict(self)


# The same patterns for labels whose word spaces the parser dropped
# ("TotalScope1emissions"): whitespace becomes optional and word boundaries are
# removed, and the label is matched with its whitespace stripped.
_METRIC_PATTERNS_NOSPACE: List[Tuple[str, re.Pattern]] = [
    (name, re.compile(rx.pattern.replace(r"\s+", "").replace(r"\s*", "").replace(r"\s", "").replace(r"\b", ""),
                      re.IGNORECASE))
    for name, rx in _METRIC_PATTERNS
]


def classify_metric(label: str) -> Optional[str]:
    """Canonical metric name for a table row label, or None."""
    for name, rx in _METRIC_PATTERNS:
        if rx.search(label):
            return name
    squashed = re.sub(r"\s+", "", label)
    for name, rx in _METRIC_PATTERNS_NOSPACE:
        if rx.search(squashed):
            return name
    return None


def _column_fiscal_year(header: str, report_fy: Optional[str]) -> Optional[str]:
    """Which FY a value column reports. 'Current/Previous Financial Year' needs report_fy."""
    fy = brsr.normalize_fiscal_year(header)
    stated = None
    if report_fy and _CURRENT_FY_RE.search(header):
        stated = report_fy
    elif report_fy and _PREVIOUS_FY_RE.search(header):
        stated = brsr.shift_fiscal_year(report_fy, -1)
    if fy and stated and fy != stated and not _FY_RANGE_RE.search(header):
        # A lone year is ambiguous (calendar or fiscal): Nestlé's "FY 2023 Jan
        # 2023 to March 2024 (Current Financial Year)" is FY 2023-24. The
        # BRSR "Current/Previous Financial Year" label is not.
        return stated
    return fy or stated


def extract_metric_rows(
    table_markdown: str,
    *,
    page: int,
    chunk_id: int,
    doc_id: str = "",
    company_id: str = "",
    report_fy: Optional[str] = None,
    context: str = "",
    brsr_section: str = "",
) -> List[MetricRow]:
    """Structured climate rows from one markdown table.

    A row is kept when its label classifies as a known metric and at least one
    value column maps to a fiscal year. The unit comes from, in order: a
    "Unit" column, the row label, the column header, the surrounding `context`
    (table title), and finally the BRSR-mandated default (tCO2e for emissions),
    which is marked unit_inferred=True.
    """
    from .enrichment import _parse_markdown_table

    header, body = _parse_markdown_table(table_markdown)
    if not header or not body:
        return []
    fy_cols = {i: fy for i, h in enumerate(header) if (fy := _column_fiscal_year(h, report_fy))}
    fy_inferred = False
    if not fy_cols and report_fy and classify_metric(header[0]):
        # The parser cut the header row off and the "header" is really a data
        # row. BRSR prescribes the column order Current FY | Previous FY, so two
        # numeric value columns map to (report FY, report FY - 1), flagged.
        value_cols = [i for i, c in enumerate(header) if parse_number(c) is not None]
        if len(value_cols) == 2:
            fy_cols = {value_cols[0]: report_fy, value_cols[1]: brsr.shift_fiscal_year(report_fy, -1)}
            body = [header] + body
            header = [""] * len(header)
            fy_inferred = True
    if not fy_cols and report_fy:
        # The header row is there but its year cells are unreadable: fonts with
        # a private glyph encoding extract "2022-23" as "ĤĢĤĤíĤĥ" (Adani Ports).
        # Same BRSR column order applies, but only when the numbers of every
        # metric row sit in exactly the table's last two columns and both
        # header cells hold no ASCII letter or digit — a readable header
        # ("Plant A", "Standalone") is never re-interpreted.
        value_cols = sorted({i for cells in body
                             if classify_metric(" ".join(c for c in cells if parse_number(c) is None))
                             for i, c in enumerate(cells) if i > 0 and parse_number(c) is not None})
        if (value_cols == [len(header) - 2, len(header) - 1]
                and all(header[i].strip() and not re.search(r"[A-Za-z0-9]", header[i]) for i in value_cols)):
            fy_cols = {value_cols[0]: report_fy, value_cols[1]: brsr.shift_fiscal_year(report_fy, -1)}
            fy_inferred = True
    if not fy_cols:
        return []
    unit_col = next((i for i, h in enumerate(header) if re.fullmatch(r"\s*units?\s*(?:of\s+measure(?:ment)?)?\s*", h, re.I)), None)
    context_unit = parse_unit(context)

    rows: List[MetricRow] = []
    for cells in body:
        label = " ".join(c for i, c in enumerate(cells) if i not in fy_cols and i != unit_col and parse_number(c) is None)
        metric = classify_metric(label)
        if not metric:
            continue
        expected = _METRIC_DIMENSION.get(metric)
        row_unit = cells[unit_col] if unit_col is not None and unit_col < len(cells) else ""
        for col, fy in fy_cols.items():
            if col >= len(cells):
                continue
            value = parse_number(cells[col])
            if value is None:
                continue
            # First candidate whose dimension fits the metric; a "kL" in the
            # page title must not become the unit of an emissions row.
            candidates = [parse_unit(row_unit), parse_unit(label), parse_unit(header[col]), context_unit]
            if expected == "intensity":
                # "tCO2e" in the unit column, "per rupee of turnover" in the label
                # Label first: the last denominator wins, and the one in the
                # unit column is what the number is in.
                candidates.insert(1, parse_unit(f"{label} {row_unit}"))
            col_unit = next((u for u in candidates if u and (expected is None or u.dimension == expected)), None)
            if expected == "physical":
                # Per tonne of product etc.: no common denominator to rescale to,
                # so the unit is kept exactly as reported.
                raw_unit = " ".join((row_unit or "").split())
                if not raw_unit:
                    # No unit column: the unit is the label's last bracket,
                    # "(KL/tonne of Cementitious Material)".
                    brackets = re.findall(r"\(([^()]*/[^()]*)\)", label)
                    trailing = re.search(r"(\S+/\S+)\s*$", label)       # "... physical output tCO2e/MT"
                    raw_unit = brackets[-1].strip() if brackets else (trailing.group(1) if trailing else "")
                col_unit = Unit(raw=raw_unit, canonical=raw_unit or None, factor=1.0, dimension="physical",
                                note="physical-output intensity, not normalised")
            inferred = False
            if col_unit is None and metric in _DEFAULT_UNITS:
                col_unit = parse_unit(_DEFAULT_UNITS[metric])
                inferred = True
            canonical = value * col_unit.factor if col_unit else None
            conversion = ""
            if col_unit and col_unit.factor != 1.0:
                conversion = f"{col_unit.raw} -> {col_unit.canonical} x{col_unit.factor:g}"
            if col_unit and col_unit.note:
                conversion = "; ".join(filter(None, [conversion, col_unit.note]))
            rows.append(MetricRow(
                doc_id=doc_id,
                company_id=company_id,
                report_fiscal_year=report_fy or "",
                fiscal_year=fy,
                metric=metric,
                scope=_METRIC_SCOPES.get(metric),
                value=value,
                unit=col_unit.raw if col_unit else None,
                canonical_value=canonical,
                canonical_unit=col_unit.canonical if col_unit else None,
                conversion=conversion,
                unit_inferred=inferred,
                page=page,
                chunk_id=chunk_id,
                row_label=" ".join(label.split())[:200],
                value_raw=cells[col].strip(),
                brsr_section=brsr_section,
                fy_inferred=fy_inferred,
            ))
    # A magnitude no company reports means the unit was misread, and every
    # other number read with that unit in this table is suspect too. The
    # usual cause: "MtCO2e" written for METRIC tonnes (HDFC Bank: "2,17,272
    # MtCO2e" would be 217 Gt). Those rows are dropped rather than guessed.
    bad_units = {r.unit for r in rows if _implausible(r)}
    if bad_units:
        rows = [r for r in rows if r.unit not in bad_units and not (_MEGA_ABBREV_RE.search(r.unit or "")
                                                                    and any(_MEGA_ABBREV_RE.search(u or "") for u in bad_units))]
    return rows


# Upper bounds for one company's reported figures, in canonical units. India's
# largest emitter (NTPC) reports ~0.34 GtCO2e Scope 1; a few tonnes per rupee
# crore is typical intensity, 10^5 is beyond any sector.
_MAX_CANONICAL = {"emissions": 2e9, "intensity": 1e5}
_MEGA_ABBREV_RE = re.compile(r"(?-i:Mt)\s*co", re.IGNORECASE)


def _implausible(row: "MetricRow") -> bool:
    if row.canonical_value is None or not row.canonical_unit:
        return False
    if row.canonical_unit in ("tCO2e", "tCO2"):
        limit = _MAX_CANONICAL["emissions"] * (5 if row.metric == "scope3_emissions" else 1)
    elif row.canonical_unit in ("tCO2e/₹ crore", "tCO2/₹ crore"):
        limit = _MAX_CANONICAL["intensity"]
    else:
        return False
    return abs(row.canonical_value) > limit


def extract_document_metric_rows(chunks: list, pages: list, report_fy: Optional[str], company_id: str = "") -> List[Dict]:
    """Metric rows from every table chunk of a document, de-duplicated.

    Runs on the raw table text, so it must be called before enrich_chunks()
    rewrites chunk.text. Page text is passed as context so a unit stated only in
    the table title ("in tCO2e") is still found.

    Two parsers produce table chunks for the same page: OpenDataLoader, and
    PyMuPDF's find_tables with cells rebuilt from glyphs (ingest.py). On real
    BRSR PDFs OpenDataLoader can merge rows into the header and split decimal
    points off numbers, so chunks matching a PyMuPDF table are read first and
    OpenDataLoader only fills (metric, fiscal_year, page) keys still missing.
    Tables rebuilt from word positions (Page.layout_tables) come last; their
    rows carry chunk_id -1, as they are not chunks of the index.
    """
    from .chunker import normalize_pdf_text

    page_text = {p.page: p.text for p in pages}
    glyph_tables = {(p.page, normalize_pdf_text(t)) for p in pages for t in p.tables}
    tables = [c for c in chunks if c.kind == "table"]
    tables.sort(key=lambda c: (c.page, normalize_pdf_text(c.text)) not in glyph_tables)   # stable
    seen: set = set()
    out: List[Dict] = []
    for chunk in tables:
        for row in extract_metric_rows(
            chunk.text,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            company_id=company_id,
            report_fy=report_fy,
            context=page_text.get(chunk.page, "")[:600],
            brsr_section=getattr(chunk, "brsr_section", ""),
        ):
            key = (row.metric, row.fiscal_year, row.page)
            if key in seen:
                continue
            seen.add(key)
            out.append(row.to_dict())
    # Last resort: GHG tables rebuilt from word positions (ingest.py) on pages
    # where neither parser produced a usable table. They only fill keys still
    # missing, and only on Principle 6 pages when the document has any, so a
    # results-highlights page earlier in an integrated report cannot become
    # the primary figure.
    sections: Dict[int, set] = {}
    for c in chunks:
        sections.setdefault(c.page, set()).add(getattr(c, "brsr_section", "") or "")
    any_p6 = any(s.startswith("C:P6") for secs in sections.values() for s in secs)
    for p in pages:
        if not getattr(p, "layout_tables", None):
            continue
        p6 = sorted(s for s in sections.get(p.page, ()) if s.startswith("C:P6"))
        if any_p6 and not p6:
            continue
        for table in p.layout_tables:
            for row in extract_metric_rows(
                table, page=p.page, chunk_id=-1, doc_id=p.doc_id, company_id=company_id,
                report_fy=report_fy, brsr_section=p6[0] if p6 else "",
            ):
                key = (row.metric, row.fiscal_year, row.page)
                # No unit on the row itself: the scale may sit in a title the
                # rebuild does not see ("in '000 tCO2e"), so do not default.
                if key in seen or row.unit_inferred:
                    continue
                seen.add(key)
                out.append(row.to_dict())
    out.sort(key=lambda r: (r["page"], r["chunk_id"]))
    primary: set = set()
    for r in out:
        k = (r["metric"], r["fiscal_year"])
        r["is_primary"] = k not in primary
        primary.add(k)
    return out
