# Registry ↔ company matching notes (hand-checked)

Snapshot: SBTi Target Dashboard export `sbti/companies-excel_2026-10-27.xlsx` (15,842 companies, 609 in India).

Matching rule (`src/evidence/registry.py`): ISIN first, then exact normalised name / alias from
`data/companies.csv`. No fuzzy matching.

## Result for the 35-company corpus
- **11 matched, all by ISIN**: ADANIPORTS, BHARTIARTL, DRREDDY, HCLTECH, HINDALCO, INFY, JKCEMENT, M&M, TCS,
  TECHM, ULTRACEMCO.
- **24 not listed under their own name or ISIN.** A name search over all SBTi rows (keywords per company)
  found no missed listing of the listed entity itself, but these group-level entries exist and are
  deliberately **not** attributed to the listed company:
  - NESTLEIND — parent *Nestlé* (Switzerland, CH0038863350) has validated targets.
  - RELIANCE — subsidiary *Reliance Jio Infocomm Limited* has validated targets.
  - LT — *Larsen & Toubro Infotech Ltd.* (now LTIMindtree) — commitment removed.
  - JSWSTEEL — sister companies *JSW Cement* (validated) and *JSW Energy* (commitment removed).
  - HINDUNILVR — parent Unilever not checked by this keyword search; verify manually.

Evidence text for a non-listed company therefore says it is absent *under its own name/ISIN* and that
group entities may be listed separately — it is never phrased as "the company has no target".

## Net Zero Tracker (snapshot 2026-10-28)

26 of 35 corpus companies are covered. 23 match on exact ISIN. 3 match on the
same issuer's older equity ISIN (first 9 characters equal), hand-checked as the
pre-split ISIN of the same company:
HDFC Bank INE040A01026 -> INE040A01034, Kotak Mahindra Bank INE237A01028 ->
INE237A01036, Tata Steel INE081A01012 -> INE081A01020. Evidence items record
`matched_by` (isin / issuer_isin). Not covered (tracks the ~2,000 largest
listed companies only): the other 9 corpus companies; the evidence item says
absence is not evidence of no target.
