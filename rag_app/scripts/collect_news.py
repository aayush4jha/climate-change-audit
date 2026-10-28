"""Collect news for the corpus companies from the GDELT DOC 2.0 API (plan Phase 1, task 4).

    python -m scripts.collect_news                    # every company in data/companies.csv
    python -m scripts.collect_news --symbols TATASTEEL NTPC

For each company one query is sent per window (default: one window covering
FY2022-23 to FY2024-25; per-claim windows are applied later from publication dates):
"<company short name>" AND (climate / environment terms). Results — title,
URL, publication date, source domain — go to
data/news/gdelt_<date>.jsonl, one article per line, tagged with company_id and
window. GDELT returns metadata, not article bodies, so news evidence is the
headline; this limitation is recorded in the evidence metadata.

GDELT asks for at most one request every 5 seconds. This script waits 10 s
between requests and backs off further when the API returns its rate-limit
notice; GDELT throttling varies, so a full run can take one to several hours.
The script is resumable: rerun it and finished companies are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import companies  # noqa: E402

API = "https://api.gdeltproject.org/api/v2/doc/doc"
TERMS = ('(emissions OR pollution OR greenwashing OR "net zero" OR "carbon" OR "climate" OR '
         '"renewable" OR "environmental" OR "green tribunal")')
WINDOWS = {"2022-25": ("20220401000000", "20250331235959"),     # default: one query per company
           "2022-23": ("20220401000000", "20230331235959"),
           "2023-24": ("20230401000000", "20240331235959"),
           "2024-25": ("20240401000000", "20250331235959")}
UA = "Mozilla/5.0 (research; climate-audit news collection)"


def query_gdelt(query: str, start: str, end: str, max_records: int = 250, pause: float = 10.0) -> list:
    params = urllib.parse.urlencode({"query": query, "mode": "ArtList", "format": "json", "maxrecords": max_records,
                                     "startdatetime": start, "enddatetime": end, "sourcelang": "english",
                                     "sort": "DateDesc"})
    wait = pause
    for _ in range(6):
        time.sleep(wait)
        req = urllib.request.Request(f"{API}?{params}", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = resp.read().decode("utf-8", "replace")
        except Exception as exc:
            print(f"    request failed ({type(exc).__name__}); retrying", flush=True)
            wait = min(wait * 2, 120)
            continue
        if body.lstrip().startswith("Please limit"):
            wait = min(wait * 2, 120)
            continue
        if not body.strip():
            return []
        try:
            return json.loads(body).get("articles", [])
        except json.JSONDecodeError:
            return []
    raise RuntimeError("GDELT kept rate-limiting; try again later")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None)
    # One query spanning FY2022-23..2024-25 by default: GDELT throttles hard, and the
    # per-claim time window is applied later from each article's publication date.
    ap.add_argument("--windows", nargs="*", default=["2022-25"])
    ap.add_argument("--pause", type=float, default=10.0, help="seconds between GDELT requests")
    args = ap.parse_args()

    out = ROOT / "data" / "news" / f"gdelt_{date.today().isoformat()}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():                                   # resumable
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["company_id"], r["window"]))

    cs = [c for c in companies.all_companies() if not args.symbols or c.nse_symbol in args.symbols]
    with open(out, "a", encoding="utf-8") as fh:
        for c in cs:
            name = (c.aliases[0] if c.aliases else c.name).strip()
            for window in args.windows:
                if (c.isin, window) in done:
                    continue
                query = f'"{name}" {TERMS}'
                articles = query_gdelt(query, *WINDOWS[window], pause=args.pause)
                for a in articles:
                    fh.write(json.dumps({
                        "news_id": hashlib.sha1(a.get("url", "").encode()).hexdigest()[:12],
                        "company_id": c.isin, "nse_symbol": c.nse_symbol, "window": window,
                        "title": a.get("title", ""), "url": a.get("url", ""), "published": a.get("seendate", ""),
                        "domain": a.get("domain", ""), "language": a.get("language", ""), "query": query,
                    }, ensure_ascii=False) + "\n")
                if not articles:                     # remember empty windows too, so resume skips them
                    fh.write(json.dumps({"news_id": None, "company_id": c.isin, "nse_symbol": c.nse_symbol,
                                         "window": window, "query": query, "empty": True}) + "\n")
                fh.flush()
                print(f"  {c.nse_symbol:<12} {window}: {len(articles)} articles", flush=True)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
