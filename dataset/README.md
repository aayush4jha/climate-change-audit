# dataset/

All data used by the AIFS climate-audit project lives here: the BRSR report
corpus, external benchmark repositories, registry snapshots, GDELT news dumps,
annotation files, trained classifier weights, OCR caches, the vector store,
and sample PDFs for ad-hoc tests.

Everything the application reads or writes is under this folder. The
`rag_app/` tree still contains symlinks at the historical paths
(`rag_app/data/...`, `rag_app/storage`, project-root `testing_files`) so the
existing scripts and code paths continue to work unchanged.

## Layout

```
dataset/
├── README.md                   # this file
├── DATASETS.md                 # provenance notes for the corpus
├── companies.csv               # company roster (ISIN, NSE symbol, sector, …)
├── corpus_companies.csv        # subset used as the paper corpus
│
├── brsr/                       # BRSR annual reports, one subdir per NSE symbol
│   ├── ADANIPORTS/BRSR_2022-23.pdf, BRSR_2023-24.pdf
│   ├── …34 companies…
│   ├── manifest.csv            # (report_id, company, path, fy, …)
│   ├── manifest_indexed.csv
│   ├── manifest_ocr.csv
│   ├── manifest_ocr_indexed.csv
│   ├── check_corpus.csv
│   └── SOURCES.csv             # upstream URLs for each PDF
│
├── benchmarks/                 # external benchmark repos + lookups
│   ├── ClimRetrieve/           # Expert-annotated retrieval benchmark (upstream repo)
│   ├── hf_download.log
│   └── emerald_company_map.json
│
├── registry/                   # dated registry snapshots
│   ├── sbti/companies-excel_<date>.xlsx
│   ├── climatetrace/assets_IND_<date>.jsonl
│   ├── nzt/companies_IND_<date>.jsonl
│   └── MATCHING_NOTES.md
│
├── nse/                        # NSE equity lists (EQUITY_L.csv, nifty50.csv)
├── xbrl/                       # XBRL filings + manifest
├── news/                       # GDELT dumps (emerald_gdelt_<date>.jsonl, gdelt_<date>.jsonl)
│
├── annotation/                 # gold / silver human annotations
│   ├── claims_handcheck_v1.csv
│   ├── pilot_v1.csv
│   ├── vagueness_v1.csv
│   ├── guidelines.md
│   └── silver/                 # silver labels for vagueness, verdicts, errors
│
├── models/                     # trained vagueness classifiers (JSON weights)
├── ocr/                        # OCR'd PDF cache + text layers (regenerable)
├── processed/                  # processed artifacts (xbrl_gold.jsonl etc.)
├── storage/                    # vector store, one subdir per report hash
└── samples/                    # sample PDFs for ad-hoc tests (ex-testing_files/)
```

## Where things came from

| New path                         | Previous path                                    |
|----------------------------------|--------------------------------------------------|
| `dataset/brsr/`                  | `rag_app/data/raw/brsr/`                         |
| `dataset/nse/`                   | `rag_app/data/raw/nse/`                          |
| `dataset/xbrl/`                  | `rag_app/data/raw/xbrl/`                         |
| `dataset/benchmarks/ClimRetrieve/` | `rag_app/data/raw/benchmarks/ClimRetrieve/`    |
| `dataset/benchmarks/emerald_company_map.json` | `rag_app/data/benchmarks/emerald_company_map.json` |
| `dataset/news/`                  | `rag_app/data/news/`                             |
| `dataset/ocr/`                   | `rag_app/data/ocr/`                              |
| `dataset/annotation/`            | `rag_app/data/annotation/`                       |
| `dataset/registry/`              | `rag_app/data/registry/`                         |
| `dataset/models/`                | `rag_app/data/models/`                           |
| `dataset/processed/`             | `rag_app/data/processed/`                        |
| `dataset/companies.csv`          | `rag_app/data/companies.csv`                     |
| `dataset/corpus_companies.csv`   | `rag_app/data/corpus_companies.csv`              |
| `dataset/DATASETS.md`            | `rag_app/data/DATASETS.md`                       |
| `dataset/storage/`               | `rag_app/storage/`                               |
| `dataset/samples/`               | `testing_files/` (project root)                  |

## What is tracked by git

Tracked (small, versioned):
- `companies.csv`, `corpus_companies.csv`, `DATASETS.md`, this `README.md`
- `annotation/**`
- `registry/**`
- `models/**`
- `benchmarks/emerald_company_map.json`
- `brsr/manifest*.csv`, `brsr/SOURCES.csv`, `brsr/check_corpus.csv`
- `samples/*.pdf`

Not tracked (large, regenerable, or external — see `.gitignore`):
- `brsr/<COMPANY>/*.pdf` (download via scripts in `rag_app/scripts/`)
- `nse/`, `xbrl/`
- `benchmarks/ClimRetrieve/` (clone from upstream)
- `news/` (GDELT snapshots)
- `ocr/` (regenerable cache)
- `storage/` (vector store, rebuilt by `scripts/index_corpus.py`)
