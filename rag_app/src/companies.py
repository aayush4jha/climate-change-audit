"""Company registry: ISIN is the join key across report, registry and news.

Names disagree across sources ("Tata Steel Ltd" / "Tata Steel Limited" / a
subsidiary), so nothing downstream joins on a name. data/companies.csv maps every
identifier we might see to the ISIN:

    name,nse_symbol,isin,cin,sector,aliases
    Tata Steel Limited,TATASTEEL,INE081A01020,L27100MH1907PLC000260,steel,Tata Steel|TISCO

`aliases` is pipe-separated: other names of the listed entity itself.
`group_aliases` (optional, pipe-separated) names wholly-owned subsidiaries
that hold the operations — e.g. Coal India's coalfield companies. They are
matched only when a caller asks for group matching (lookup(include_group=True),
used for Climate TRACE plant ownership), and evidence built that way says so.
Joint ventures are never listed. Matching is exact after normalisation (case,
punctuation and legal suffixes such as "Limited" removed) — never fuzzy, because a
wrong match silently attaches another company's evidence to a claim. Unmatched
names return None and should be added to the alias column by hand.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

COMPANIES_CSV = Path(__file__).resolve().parent.parent / "data" / "companies.csv"

_SUFFIX_RE = re.compile(r"\b(limited|ltd|private|pvt|plc|inc|corporation|corp|company|co)\b\.?", re.IGNORECASE)


@dataclass
class Company:
    name: str
    isin: str
    nse_symbol: str = ""
    cin: str = ""
    sector: str = ""
    aliases: List[str] = field(default_factory=list)
    group_aliases: List[str] = field(default_factory=list)


def normalize_name(name: str) -> str:
    """'Tata Steel Ltd.' -> 'tata steel'; "Grasim Industries Limited ('Grasim')" -> 'grasim industries'."""
    name = re.sub(r"\([^)]*\)", " ", name or "")          # parenthetical short names
    name = _SUFFIX_RE.sub(" ", name)
    name = re.sub(r"[^a-z0-9& ]+", " ", name.lower())
    return " ".join(name.split())


@lru_cache(maxsize=4)
def _load(path: str) -> Dict[str, Company]:
    """Index every identifier and alias -> Company. Empty when the file is absent."""
    p = Path(path)
    index: Dict[str, Company] = {}
    if not p.exists():
        return index
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            isin = (row.get("isin") or "").strip()
            if not isin:
                continue
            company = Company(
                name=(row.get("name") or "").strip(),
                isin=isin,
                nse_symbol=(row.get("nse_symbol") or "").strip(),
                cin=(row.get("cin") or "").strip().upper(),
                sector=(row.get("sector") or "").strip(),
                aliases=[a.strip() for a in (row.get("aliases") or "").split("|") if a.strip()],
                group_aliases=[a.strip() for a in (row.get("group_aliases") or "").split("|") if a.strip()],
            )
            keys = [f"isin:{isin.upper()}"]
            if company.cin:
                keys.append(f"cin:{company.cin}")
            if company.nse_symbol:
                keys.append(f"nse:{company.nse_symbol.upper()}")
            for name in [company.name, *company.aliases]:
                if normalize_name(name):
                    keys.append(f"name:{normalize_name(name)}")
            for name in company.group_aliases:
                if normalize_name(name):
                    keys.append(f"group:{normalize_name(name)}")
            for key in keys:
                index.setdefault(key, company)
    return index


def lookup(
    *,
    isin: Optional[str] = None,
    cin: Optional[str] = None,
    nse_symbol: Optional[str] = None,
    name: Optional[str] = None,
    path: Optional[Path] = None,
    include_group: bool = False,
) -> Optional[Company]:
    """Resolve whichever identifier is available, strongest first."""
    index = _load(str(path or COMPANIES_CSV))
    for key in (
        f"isin:{isin.upper()}" if isin else None,
        f"cin:{cin.upper()}" if cin else None,
        f"nse:{nse_symbol.upper()}" if nse_symbol else None,
        f"name:{normalize_name(name)}" if name else None,
        f"group:{normalize_name(name)}" if name and include_group else None,
    ):
        if key and key in index:
            return index[key]
    return None


def all_companies(path: Optional[Path] = None) -> List[Company]:
    """Every company in the registry, once each."""
    seen: Dict[str, Company] = {}
    for company in _load(str(path or COMPANIES_CSV)).values():
        seen.setdefault(company.isin, company)
    return list(seen.values())
