"""Tests for Phase 6: queries, news window, registry evidence, bundles.

Stub embedder and stub snapshots — no network or model.
Run from rag_app/:  python -m pytest tests/test_evidence.py -q
"""
from __future__ import annotations

import json
import sys
import zlib
from datetime import date
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import companies, retriever  # noqa: E402
from src.chunker import Chunk  # noqa: E402
from src.claims.schema import Claim  # noqa: E402
from src.evidence import bundle as bundle_mod  # noqa: E402
from src.evidence import news_index, queries, registry  # noqa: E402
from src.evidence.report_index import ReportIndex  # noqa: E402
from src.hierarchical import HierarchicalRetriever  # noqa: E402

DIM = 64


def _bow(texts):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in retriever._tokenize(t):
            out[i, zlib.crc32(tok.encode()) % DIM] += 1.0
    n = np.linalg.norm(out, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return out / n


CLAIM = Claim(claim_id="c1", company_id="INE823G01014", fiscal_year="2023-24", doc_id="jk", page=11,
              source_chunk_id=1, verbatim_span="reduce GHG emissions (Scope 1 and Scope 2) by 21.7% from FY 2019-20",
              claim_type="pct_reduction", scope=["1", "2"], baseline_year=2019, target_year=2029, value=21.7,
              unit="%", is_quantified=True, is_conditional=False, relies_on_offsets=False)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(retriever, "embed_documents", _bow)
    monkeypatch.setattr(retriever, "embed_query", lambda q: _bow([q]))
    monkeypatch.setenv("RERANK_BACKEND", "none")
    csv_path = tmp_path / "companies.csv"
    csv_path.write_text("name,nse_symbol,isin,cin,sector,aliases\n"
                        "JK Cement Limited,JKCEMENT,INE823G01014,,cement,JK Cement\n")
    monkeypatch.setattr(companies, "COMPANIES_CSV", csv_path)
    companies._load.cache_clear()
    yield tmp_path
    companies._load.cache_clear()


def test_queries_have_both_directions():
    q = queries.build_queries(CLAIM, "JK Cement")
    assert CLAIM.verbatim_span[:40] in q["supporting"]["report"][0]
    assert any("FY2019-20 baseline" in s for s in q["supporting"]["report"])
    assert any("increased" in s for s in q["refuting"]["report"])
    assert all(s.startswith("JK Cement ") for s in q["refuting"]["news"])
    assert any("greenwashing" in s for s in q["refuting"]["news"])
    assert queries.build_queries(CLAIM)["refuting"]["news"] == []          # no name, no news queries


def test_news_window():
    assert news_index.window_for("2023-24") == (date(2022, 4, 1), date(2024, 9, 30))
    assert news_index._published("20231014T061500Z") == date(2023, 10, 14)


def test_registry_evidence_from_snapshots(env, monkeypatch):
    ct = env / "climatetrace"
    ct.mkdir()
    lines = [{"asset_id": 1, "name": "JK Nimbahera", "subsector": "cement", "year": 2023,
              "owners": ["JK Cement Ltd"], "co2e_100yr_t": 3_000_000.0},
             {"asset_id": 2, "name": "JK Mangrol", "subsector": "cement", "year": 2023,
              "owners": ["JK Cement Ltd"], "co2e_100yr_t": 2_000_000.0},
             {"asset_id": 2, "name": "JK Mangrol", "subsector": "lime", "year": 2023,      # same asset twice
              "owners": ["JK Cement Ltd"], "co2e_100yr_t": 2_000_000.0},
             {"asset_id": 3, "name": "Other plant", "subsector": "cement", "year": 2023,
              "owners": ["Someone Else Ltd"], "co2e_100yr_t": 9.0}]
    (ct / "assets_IND_2026-10-27.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    monkeypatch.setattr(registry, "REGISTRY", env)
    registry._climatetrace.cache_clear()
    ev = registry.climatetrace_evidence("INE823G01014")
    assert len(ev) == 1 and ev[0].meta["total_t"] == 5_000_000.0 and ev[0].meta["n_assets"] == 2
    assert ev[0].evidence_id == "registry:climatetrace:INE823G01014:2023"
    assert "Calendar year, not fiscal year" in ev[0].text
    assert registry.sbti_evidence("INE823G01014") == []                    # no SBTi snapshot present
    registry._climatetrace.cache_clear()


def test_nzt_evidence_matches_isin_and_issuer_code(env, monkeypatch):
    (env / "companies.csv").write_text("name,nse_symbol,isin,cin,sector,aliases\n"
                                       "JK Cement Limited,JKCEMENT,INE823G01014,,cement,JK Cement\n"
                                       "Tata Steel Limited,TATASTEEL,INE081A01020,,steel,\n"
                                       "Other Limited,OTHER,INE999Z01011,,x,\n")
    companies._load.cache_clear()
    nzt = env / "nzt"
    nzt.mkdir()
    rows = [{"isin_id": "INE823G01014", "name": "JK Cement", "end_target": "Net zero", "end_target_year": "2050",
             "end_target_status": "Pledge", "last_updated": "2026-03-01 10:00:00", "source_url": "https://jk.example/r.pdf"},
            {"isin_id": "INE081A01012", "name": "Tata Steel", "end_target": "Net zero", "end_target_year": "2045",
             "interim_target": "No target"},                                   # old ISIN, same issuer + equity
            {"isin_id": "INE082A01010", "name": "Not Tata", "end_target": "Net zero"}]   # different issuer
    (nzt / "companies_IND_2026-10-28.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(registry, "REGISTRY", env)
    registry._nzt.cache_clear()
    jk = registry.nzt_evidence("INE823G01014")[0]
    assert jk.meta == {"registry": "nzt", "found": True, "matched_by": "isin",
                       "citation": "Net Zero Tracker (zerotracker.net, CC BY 4.0), snapshot 2026-10-28"}
    assert "target year 2050" in jk.text and jk.url_or_citation == "https://jk.example/r.pdf"
    tata = registry.nzt_evidence("INE081A01020")[0]
    assert tata.meta["matched_by"] == "issuer_isin" and "2045" in tata.text and "interim" not in tata.text
    other = registry.nzt_evidence("INE999Z01011")[0]
    assert other.meta["found"] is False and "absence is not evidence" in other.text
    registry._nzt.cache_clear()


def test_bundle_excludes_own_chunk_and_keeps_refuting(env, monkeypatch):
    monkeypatch.setattr(bundle_mod, "registry_evidence", lambda cid: [])
    texts = ["Total Scope 1 emissions 10334366 tCO2e and Scope 2 emissions 368584 tCO2e in FY 2023-24.",
             CLAIM.verbatim_span + " through decarbonisation levers.",                          # chunk 1 = own
             "Scope 1 and Scope 2 emissions increased compared to previous year due to capacity.",
             "Board meetings were held quarterly.", "The registered office is in Kanpur.",
             "Dividend was declared.", "Auditors issued an unmodified opinion."]
    chunks = [Chunk(chunk_id=i, page=10 + i, text=t, doc_id="jk") for i, t in enumerate(texts)]
    idx = ReportIndex([HierarchicalRetriever(doc_id="jk", chunk_index=retriever.HybridRetriever.build(chunks))],
                      {"jk": {"company_id": "INE823G01014", "fiscal_year": "2023-24"}})
    b = bundle_mod.build_bundle(CLAIM, idx, news_index=None, company_name="JK Cement", k_per_source=4)
    ids = [e["evidence_id"] for e in b["evidence"]["report"]]
    assert "report:jk:p11:c1" not in ids                                  # leakage rule
    assert "report:jk:p12:c2" in ids                                      # the refuting chunk is kept
    found_by = {e["evidence_id"]: e["direction"] for e in b["evidence"]["report"]}
    assert found_by["report:jk:p12:c2"] in ("refuting", "both")
    assert b["none_found"] == ["registry", "news"] and b["excluded_own_chunk"] == "jk:c1"


def test_bundle_excludes_chunks_that_restate_the_claim(env, monkeypatch):
    monkeypatch.setattr(bundle_mod, "registry_evidence", lambda cid: [])
    texts = ["Board meetings were held quarterly.", CLAIM.verbatim_span,                       # c1 = own chunk
             "Highlights: " + CLAIM.verbatim_span + " across our plants.",                     # c2 = duplicate table/prose
             "Scope 1 emissions increased compared to previous year to 10334366 tCO2e.",
             "Dividend was declared.", "Auditors issued an unmodified opinion.", "Office in Kanpur."]
    chunks = [Chunk(chunk_id=i, page=10 + i, text=t, doc_id="jk") for i, t in enumerate(texts)]
    idx = ReportIndex([HierarchicalRetriever(doc_id="jk", chunk_index=retriever.HybridRetriever.build(chunks))],
                      {"jk": {"company_id": "INE823G01014", "fiscal_year": "2023-24"}})
    b = bundle_mod.build_bundle(CLAIM, idx, news_index=None, company_name="JK Cement", k_per_source=4)
    ids = [e["evidence_id"] for e in b["evidence"]["report"]]
    assert "report:jk:p12:c2" not in ids and "[jk:p12:c2]" in b["excluded_restatements"]
    assert "report:jk:p13:c3" in ids


def test_p6_figures_item_lists_energy_and_emission_rows_of_the_claims_own_report():
    from src.claims.schema import Claim
    from src.evidence.tables import table_evidence
    from src.verify.guards import _independent
    row = lambda m, fy, v, label, doc="d1": {"doc_id": doc, "metric": m, "fiscal_year": fy, "value": v, "value_raw": str(v),
                                             "unit": "GJ", "row_label": label, "page": 10, "is_primary": True}
    rows = [row("renewable_energy", "2022-23", 177.68, "Total energy consumed from renewable sources (A+B+C)"),
            row("renewable_energy", "2021-22", 147.56, "Total energy consumed from renewable sources (A+B+C)"),
            row("water_withdrawal", "2022-23", 5, "Total water withdrawal"),
            row("renewable_energy", "2022-23", 999, "Total energy consumed from renewable sources", doc="other")]
    mk = lambda span: Claim(claim_id="d1:c1:x", company_id="INE1", fiscal_year="2022-23", doc_id="d1", page=3,
                            source_chunk_id=1, verbatim_span=span, claim_type="generic", is_quantified=False,
                            is_conditional=False, relies_on_offsets=False)
    e = table_evidence(mk("increased renewable energy use across plants"), rows)
    assert e.evidence_id == "report:d1:p6-figures" and e.meta["kind"] == "table" and _independent(e.to_dict(), [])
    assert "FY2022-23 177.68 GJ; FY2021-22 147.56 GJ" in e.text and "water" not in e.text and "999" not in e.text
    assert table_evidence(mk("we support girl child education"), rows) is None
