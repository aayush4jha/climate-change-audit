# Datasets

Every dataset used by the climate-audit pipeline: source, version, licence, size and status.
Raw files live in `data/raw/`, `data/registry/` and `data/news/` (git-ignored where large); this file,
the manifests and the matching notes are versioned. Snapshot dates are ISO dates of download.

## Component and end-to-end benchmarks

| Dataset | Stage | Source | Version / snapshot | Licence | Size | Status |
|---|---|---|---|---|---|---|
| climatebert/environmental_claims | Claim detection | Hugging Face | HF default revision, cached 2026-10-26 | CC BY-NC-SA 4.0 (per dataset card — verify) | 2,117 / 265 / 265 | **used** |
| climatebert/netzero_reduction_data | Claim type | Hugging Face | cached 2026-10-27 | see dataset card | 3,441 (train only; seeded 150-item sample) | **used** |
| climatebert/climate_specificity | Vagueness feature | Hugging Face | cached 2026-10-27 | see dataset card | 1,000 / 320 | **used** |
| climatebert/climate_commitments_actions | Vagueness feature | Hugging Face | cached 2026-10-27 | see dataset card | 1,000 / 320 | downloaded |
| ClimRetrieve (report-level V1 + expert base) | Retrieval, RQ1 | github.com/tobischimanski/ClimRetrieve | commit `82d4891972ffc119eb53b86af90669f56e16db55` | see repository | 32 reports, 16 core questions, 47,941 paragraph labels (1.3 GB with PDFs) | **used** |
| geoka/EmeraldData | End-to-end verdicts | Hugging Face | cached 2026-10-27 | see dataset card | 620 claims (225 greenwashing), 28 companies | **used** (seeded 100-claim sample) |
| tdiggelm/climate_fever | Verifier sanity check | Hugging Face | cached 2026-10-27 | CC BY-SA 4.0 (per card — verify) | 1,535 claims | downloaded |
| GHG emission extraction gold set | Number extraction (optional) | PMC12391291 | — | — | 139 reports | not downloaded |

EmeraldMind's evidence store (EmeraldDB / EmeraldGraph) is not publicly released, so verdict settings on
EmeraldData use our evidence (SBTi registry, GDELT news) and are not directly comparable with EmeraldMind's
published numbers.

## Indian BRSR corpus (our contribution)

| Item | Source | Snapshot | Size | Status |
|---|---|---|---|---|
| Company list + ISINs | NSE `ind_nifty50list.csv`, `EQUITY_L.csv` (`data/raw/nse/`) | 2026-10-27 | 35 companies (18 high-, 17 low-emission; `data/corpus_companies.csv`) | **built** (`scripts/build_companies.py`) |
| BRSR PDFs FY2023-24 | NSE / BSE filings, company sites (`data/raw/brsr/SOURCES.csv`) | 2026-10-27 | 34 of 35 (M&M not available as PDF); 3 cut from annual reports, SBI cut from its sustainability report (`scripts/crop_brsr.py`) | **collected** |
| BRSR PDFs FY2022-23 | same | 2026-10-27 | 29 of 35 (not found: ULTRACEMCO, JSWSTEEL, M&M, NESTLEIND — Nestlé India changed FY; blocked: INFY, KOTAKBANK) | **collected** |
| BRSR XBRL filings | NSE / BSE | — | — | **not collected** — needed for the extraction benchmark |
| Claim annotations | two annotators, guideline + κ pilot | — | target ~300 claims | **not started** (sheets exported to `data/annotation/`) |

All 63 PDFs passed a check that they open, identify as a BRSR, and report the target fiscal year; wrong-company
search hits were caught by CIN and discarded (see `SOURCES.csv` notes). 214 MB total.

## Evidence sources (dated snapshots)

| Source | File | Snapshot | Coverage of the 35 companies | Status |
|---|---|---|---|---|
| SBTi Target Dashboard | `data/registry/sbti/companies-excel_2026-10-27.xlsx` | 2026-10-27 | 11 listed by ISIN; group-level entries noted in `data/registry/MATCHING_NOTES.md` | **collected** |
| Climate TRACE (API v6) | `data/registry/climatetrace/assets_IND_2026-10-27.jsonl` | 2026-10-27 | 10,023 Indian asset-years (18 subsectors, 2022-2024); 11 companies own tracked assets (Coal India via 8 subsidiaries) | **collected** |
| Net Zero Tracker | `data/registry/nzt/companies_IND_2026-10-28.jsonl` | zerotracker.net company records (CC BY 4.0), read from the public site bundle by `scripts/snapshot_registries.py --only nzt` | 2026-10-28 | **51 Indian companies; 26/35 corpus companies** (23 exact ISIN, 3 same-issuer older ISIN: HDFC Bank, Kotak, Tata Steel — hand-checked) |
| GDELT DOC 2.0 news | `data/news/gdelt_<date>.jsonl` | 2026-10-27 | 1 company so far (UltraTech, 140 headlines) | **partial** — GDELT rate-limited this IP; `scripts/collect_news.py` is resumable |

## Layout

```
data/
  companies.csv            name,nse_symbol,isin,cin,sector,aliases,group_aliases  (ISIN = join key)
  corpus_companies.csv     nse_symbol,isin,emission_group
  benchmarks/emerald_company_map.json   EmeraldData company -> SBTi name (hand-checked)
  raw/nse/                 NSE master lists
  raw/brsr/                <SYMBOL>/BRSR_<FY>.pdf, manifest.csv, SOURCES.csv
  raw/benchmarks/          ClimRetrieve clone
  registry/                sbti/, climatetrace/, MATCHING_NOTES.md
  news/                    GDELT headline snapshots
  annotation/              claims_handcheck_v1.csv, vagueness_v1.csv
  models/                  vagueness_lr.json once trained
```
