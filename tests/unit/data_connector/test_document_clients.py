"""Unit tests for PiT document ingestion clients in pyalloq-data-connector."""

from __future__ import annotations

import datetime as dt
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from pyalloq_core.documents import DocumentCorpus, TextDocument
from pyalloq_data_connector import (
    AlphaVantageNewsClient,
    CompositeDocumentClient,
    DocumentCorpusStore,
    FinnhubNewsClient,
    LocalDocumentClient,
    RSSDocumentClient,
    SECEdgarDocumentClient,
    load_corpus_csv,
    load_corpus_jsonl,
    load_corpus_parquet,
    save_corpus_csv,
    save_corpus_jsonl,
    save_corpus_parquet,
)


class _FakeResponse:
    def __init__(
        self, *, json_data: Any = None, text: str = "", status_code: int = 200
    ) -> None:
        self._json = json_data
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


class _FakeSession:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: int = 20,
    ) -> _FakeResponse:
        self.calls.append((url, params))
        return self._handler(url, params, headers)


def test_local_document_loaders_and_sqlite_store(tmp_path: Path) -> None:
    d1 = TextDocument(
        doc_id="LOC_1",
        published_at=dt.datetime(2024, 5, 1, 13, 30, tzinfo=dt.UTC),
        source="wire",
        title="AAPL Q2 beat",
        body="Revenue grew strongly.",
        tickers=("AAPL",),
        metadata={"sentiment": 0.8},
    )
    d2 = TextDocument(
        doc_id="LOC_2",
        published_at=dt.datetime(2024, 5, 10, 18, 0, tzinfo=dt.UTC),
        source="wire",
        title="MSFT cloud expansion",
        body="Azure accelerated.",
        tickers=("MSFT",),
    )
    corpus = DocumentCorpus([d1, d2])

    # JSONL
    jsonl_p = save_corpus_jsonl(corpus, tmp_path / "docs.jsonl")
    assert len(load_corpus_jsonl(jsonl_p)) == 2
    loaded_jsonl = LocalDocumentClient(jsonl_p).get_corpus(
        ["AAPL"], "2024-05-01T00:00:00Z", "2024-05-05T00:00:00Z"
    )
    assert [d.doc_id for d in loaded_jsonl] == ["LOC_1"]

    # CSV
    csv_p = save_corpus_csv(corpus, tmp_path / "docs.csv")
    assert len(load_corpus_csv(csv_p)) == 2
    loaded_csv = LocalDocumentClient(csv_p).get_corpus(
        ["MSFT"], "2024-05-01T00:00:00Z", "2024-05-15T00:00:00Z"
    )
    assert [d.doc_id for d in loaded_csv] == ["LOC_2"]

    # SQLite WAL Store
    db_p = tmp_path / "corpus.sqlite"
    with DocumentCorpusStore(db_p) as store:
        assert store.upsert(corpus) == 2
        q_res = store.query(tickers=["AAPL"], end="2024-05-05T00:00:00Z")
        assert [d.doc_id for d in q_res] == ["LOC_1"]
    loaded_sql = LocalDocumentClient(db_p).get_corpus(
        ["AAPL", "MSFT"], "2024-04-01T00:00:00Z", "2024-06-01T00:00:00Z"
    )
    assert len(loaded_sql) == 2

    # Missing timestamp strict error
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        '{"doc_id": "BAD", "title": "no ts", "body": "x"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing published_at"):
        load_corpus_jsonl(bad_jsonl, strict_timestamps=True)
    assert len(load_corpus_jsonl(bad_jsonl, strict_timestamps=False)) == 0


def test_parquet_roundtrip_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    doc = TextDocument(
        doc_id="PQ_1",
        published_at=dt.datetime(2024, 6, 1, 12, 0, tzinfo=dt.UTC),
        source="pq",
        title="NVDA AI cycle",
        body="Data center demand rises.",
        tickers=("NVDA",),
    )
    p = save_corpus_parquet(DocumentCorpus([doc]), tmp_path / "docs.parquet")
    loaded = load_corpus_parquet(p)
    assert [d.doc_id for d in loaded] == ["PQ_1"]


def test_sec_edgar_requests_and_edgartools_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="User-Agent"):
        SECEdgarDocumentClient(user_agent="")

    def _sec_handler(url: str, params: Any, headers: Any) -> _FakeResponse:
        assert "User-Agent" in (headers or {})
        if "company_tickers.json" in url:
            return _FakeResponse(json_data={"0": {"ticker": "AAPL", "cik_str": 320193}})
        if "submissions/CIK0000320193.json" in url:
            return _FakeResponse(
                json_data={
                    "filings": {
                        "recent": {
                            "form": ["8-K", "4"],
                            "accessionNumber": [
                                "0000320193-24-000010",
                                "0000320193-24-000011",
                            ],
                            "acceptanceDateTime": [
                                "2024-05-02T20:31:00.000Z",
                                "2024-05-03T12:00:00.000Z",
                            ],
                            "primaryDocument": ["d8k.htm", "d4.htm"],
                            "items": [["2.02"], []],
                        }
                    }
                }
            )
        return _FakeResponse(
            text="<html><body><p>Apple Q2 earnings release.</p></body></html>"
        )

    req_client = SECEdgarDocumentClient(
        user_agent="PyAlloqTest/1.0 test@alloq.example",
        backend="requests",
        rate_limit_seconds=0.0,
        session=_FakeSession(_sec_handler),  # type: ignore[arg-type]
    )
    corpus = req_client.get_corpus(
        ["AAPL"], "2024-05-01T00:00:00Z", "2024-05-05T00:00:00Z"
    )
    assert len(corpus) == 1
    d0 = corpus.documents[0]
    assert d0.published_at == dt.datetime(2024, 5, 2, 20, 31, tzinfo=dt.UTC)
    assert "Apple Q2 earnings release" in d0.body
    assert d0.metadata["backend"] == "requests"

    # Explicit edgartools missing raises clear ImportError; auto falls back to requests
    monkeypatch.setitem(sys.modules, "edgar", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match="pyalloq-data-connector\\[edgar\\]"):
        SECEdgarDocumentClient(
            user_agent="PyAlloqTest/1.0 test@alloq.example",
            backend="edgartools",
        ).fetch_raw_documents(
            ["AAPL"],
            dt.datetime(2024, 5, 1, tzinfo=dt.UTC),
            dt.datetime(2024, 5, 5, tzinfo=dt.UTC),
        )

    auto_client = SECEdgarDocumentClient(
        user_agent="PyAlloqTest/1.0 test@alloq.example",
        backend="auto",
        rate_limit_seconds=0.0,
        session=_FakeSession(_sec_handler),  # type: ignore[arg-type]
    )
    assert len(auto_client.get_corpus(["AAPL"], "2024-05-01", "2024-05-05")) == 1

    # Duck-typed fake edgar package verifies backend="edgartools"
    fake_edgar = types.ModuleType("edgar")
    identities: list[str] = []

    class _FakeTenK:
        def __getitem__(self, item: str) -> str:
            if item == "Item 1A":
                return "Supply chain concentration risks."
            if item == "Item 7":
                return "Revenue grew 14% year over year."
            raise KeyError(item)

    class _FakeFiling:
        form = "10-K"
        accession_no = "0000320193-24-000099"
        acceptance_datetime = dt.datetime(2024, 5, 3, 21, 5, tzinfo=dt.UTC)

        def obj(self) -> _FakeTenK:
            return _FakeTenK()

    class _FakeCompany:
        def __init__(self, ticker: str) -> None:
            self.ticker = ticker

        def get_filings(self, form: Any = None) -> list[_FakeFiling]:
            return [_FakeFiling()]

    fake_edgar.set_identity = lambda ua: identities.append(ua)  # type: ignore[attr-defined]
    fake_edgar.Company = _FakeCompany  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edgar", fake_edgar)

    ed_client = SECEdgarDocumentClient(
        user_agent="PyAlloqTest/1.0 test@alloq.example",
        backend="edgartools",
    )
    ed_corpus = ed_client.get_corpus(["AAPL"], "2024-05-01", "2024-05-05")
    assert len(ed_corpus) == 1
    assert "Item 1A" in ed_corpus.documents[0].body
    assert "Item 7" in ed_corpus.documents[0].body
    assert ed_corpus.documents[0].metadata["backend"] == "edgartools"
    assert identities == ["PyAlloqTest/1.0 test@alloq.example"]


def test_finnhub_alphavantage_rss_and_composite_dedup_cache(tmp_path: Path) -> None:
    def _fh_handler(url: str, params: Any, headers: Any) -> _FakeResponse:
        return _FakeResponse(
            json_data=[
                {
                    "id": 101,
                    "datetime": 1714651200,  # 2024-05-02T12:00:00Z
                    "source": "Reuters",
                    "headline": "AAPL launches buyback program",
                    "summary": "Board approved $110B share repurchase.",
                    "related": "AAPL,MSFT",
                },
                {
                    "id": 102,
                    "datetime": 1714651200,
                    "source": "Reuters",
                    "headline": "AAPL launches   buyback program",  # near-dup title
                    "summary": "Repeated syndication.",
                    "related": "AAPL",
                },
            ]
        )

    fh = FinnhubNewsClient(
        api_key="test-key-not-secret",  # pragma: allowlist secret
        rate_limit_seconds=0.0,
        session=_FakeSession(_fh_handler),  # type: ignore[arg-type]
    )
    fh_corpus = fh.get_corpus(["AAPL"], "2024-05-01T00:00:00Z", "2024-05-05T00:00:00Z")
    assert len(fh_corpus) == 1

    def _av_handler(url: str, params: Any, headers: Any) -> _FakeResponse:
        return _FakeResponse(
            json_data={
                "feed": [
                    {
                        "time_published": "20240502T140000",
                        "source": "WSJ",
                        "title": "AAPL services revenue hits record",
                        "summary": "Services growth beat consensus.",
                        "ticker_sentiment": [
                            {"ticker": "AAPL", "relevance_score": "0.85"}
                        ],
                    },
                    {
                        "time_published": "20240502T150000",
                        "source": "Blog",
                        "title": "Low relevance mention",
                        "summary": "Filtered out.",
                        "ticker_sentiment": [
                            {"ticker": "AAPL", "relevance_score": "0.05"}
                        ],
                    },
                ]
            }
        )

    av = AlphaVantageNewsClient(
        api_key="test-key-not-secret",  # pragma: allowlist secret
        min_ticker_relevance=0.2,
        rate_limit_seconds=0.0,
        session=_FakeSession(_av_handler),  # type: ignore[arg-type]
    )
    av_corpus = av.get_corpus(["AAPL"], "2024-05-01T00:00:00Z", "2024-05-05T00:00:00Z")
    assert len(av_corpus) == 1
    assert av_corpus.documents[0].published_at == dt.datetime(
        2024, 5, 2, 14, 0, tzinfo=dt.UTC
    )

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Market Feed</title>
      <item>
        <guid>rss-1</guid>
        <title>Apple AAPL expands silicon roadmap</title>
        <description>&lt;p&gt;Custom M-series chips.&lt;/p&gt;</description>
        <pubDate>Thu, 02 May 2024 16:00:00 +0000</pubDate>
      </item>
    </channel></rss>
    """
    rss = RSSDocumentClient(
        ["https://example.com/feed.xml"],
        session=_FakeSession(lambda u, p, h: _FakeResponse(text=rss_xml)),  # type: ignore[arg-type]
    )
    rss_corpus = rss.get_corpus(
        ["AAPL"], "2024-05-01T00:00:00Z", "2024-05-05T00:00:00Z"
    )
    assert len(rss_corpus) == 1
    assert "Custom M-series chips." in rss_corpus.documents[0].body

    # Composite merger + SQLite WAL caching + replay_only verification
    store = DocumentCorpusStore(tmp_path / "merged.sqlite")
    comp = CompositeDocumentClient(
        [fh, av, rss], store=store, cache_mode="read_through"
    )
    merged = comp.get_corpus(["AAPL"], "2024-05-01T00:00:00Z", "2024-05-05T00:00:00Z")
    assert len(merged) == 3

    comp_replay = CompositeDocumentClient([], store=store, cache_mode="replay_only")
    replayed = comp_replay.get_corpus(
        ["AAPL"], "2024-05-01T00:00:00Z", "2024-05-05T00:00:00Z"
    )
    assert len(replayed) == 3
    store.close()
