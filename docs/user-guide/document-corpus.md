# Point-in-Time Document Corpus Ingestion

Quantitative text, filing, and news strategies require strict **Point-in-Time (PiT) causality**: a document may only enter a decision context once it has actually been published or accepted (e.g., an SEC EDGAR filing's `acceptanceDateTime`), never by backfill or period-end label.

`pyalloq-core` defines the zero-LLM document contracts (`TextDocument`, `DocumentCorpus`, `CausalityClock`), and `pyalloq-data-connector` provides vendor-agnostic clients that ingest, normalize to UTC, and persist corpora ready for `PiTContextGate` and `AgentMarketData`.

---

## Core Document Contracts (`pyalloq_core.documents`)

```python
from datetime import datetime, timezone
from pyalloq_core.documents import DocumentCorpus, TextDocument

doc = TextDocument(
    doc_id="sec-0000320193-10q",
    published_at=datetime(2024, 5, 3, 20, 30, tzinfo=timezone.utc),  # SEC acceptanceDateTime in UTC
    source="sec_edgar",
    title="Form 10-Q Q2 FY24",
    body="Services revenue reached a new quarterly record...",
    tickers=("AAPL",),
    metadata={"form": "10-Q"},
)

corpus = DocumentCorpus([doc])
pit_slice = corpus.filter_before(
    datetime(2024, 5, 4, 14, 0, tzinfo=timezone.utc),
    tickers={"AAPL"},
)
```

`DocumentCorpus.filter_before(cutoff, tickers=..., lookback_days=...)` enforces `doc.published_at + availability_lag <= cutoff` in UTC so future text can never leak into a walk-forward rebalance window.

---

## Local Files & SQLite WAL Storage

### JSONL, CSV, and Parquet (`LocalDocumentClient`)

```python
from pyalloq_data_connector.documents import LocalDocumentClient, save_corpus_jsonl

# Reads .jsonl, .csv, or .parquet (requires pyalloq-data-connector[parquet])
client = LocalDocumentClient("data/filings.jsonl")
corpus = client.get_corpus(
    tickers=["AAPL", "MSFT"],
    start="2024-01-01",
    end="2024-06-30",
)

# Round-trip save helper (save_corpus_jsonl / save_corpus_csv / save_corpus_parquet)
save_corpus_jsonl(corpus, "data/exported.jsonl")
```

### Persistent Cache (`DocumentCorpusStore`)

For multi-run backtests, store deduplicated PiT documents inside an indexed SQLite WAL database:

```python
from datetime import datetime, timezone
from pyalloq_data_connector.documents import DocumentCorpusStore

with DocumentCorpusStore("artifacts/pit_corpus.sqlite3") as store:
    inserted = store.upsert(corpus)
    recent = store.query(
        end=datetime(2024, 6, 1, tzinfo=timezone.utc),
        tickers=["AAPL"],
    )
```

---

## SEC EDGAR Client (`SECEdgarDocumentClient`)

SEC filings are timestamped using the true UTC **`acceptanceDateTime`** rather than the filing date or fiscal period end, preventing intraday/after-hours lookahead.

```python
from pyalloq_data_connector.documents import SECEdgarDocumentClient

edgar = SECEdgarDocumentClient(
    user_agent="ResearchDesk research@example.com",  # Required by SEC Fair Access policy
    forms=("10-K", "10-Q", "8-K"),
    backend="auto",  # "auto" | "requests" | "edgartools"
    cik_map={"AAPL": "0000320193", "MSFT": "0000789019"},
)
```

* **`backend="requests"`**: lightweight built-in client calling `data.sec.gov/submissions/CIK{cik}.json` directly with rate limiting and SEC-compliant `User-Agent`.
* **`backend="edgartools"`**: uses the optional `edgartools` library (`pip install "pyalloq-data-connector[edgar]"`) for rich filing extraction while preserving SEC acceptance timestamps.
* **`backend="auto"`**: uses `edgartools` when installed, transparently falling back to `requests`.

---

## Multi-Source Aggregation (`CompositeDocumentClient`)

Combine SEC filings, financial news APIs (`FinnhubNewsClient`, `AlphaVantageNewsClient`), RSS feeds (`RSSDocumentClient`), and local archives behind a single `BaseDocumentClient` interface with automatic SHA-256 deduplication and optional read-through SQLite caching:

```python
from pyalloq_data_connector.documents import (
    CompositeDocumentClient,
    DocumentCorpusStore,
    LocalDocumentClient,
    RSSDocumentClient,
    SECEdgarDocumentClient,
)

store = DocumentCorpusStore("artifacts/pit_corpus.sqlite3")
composite = CompositeDocumentClient(
    clients=[
        LocalDocumentClient("data/local_events.jsonl"),
        RSSDocumentClient(["https://example.com/market-feed.xml"]),
        SECEdgarDocumentClient(user_agent="ResearchDesk research@example.com"),
    ],
    store=store,
    cache_mode="read_through",
)

pit_corpus = composite.get_corpus(
    tickers=["AAPL", "MSFT", "NVDA"],
    start="2024-01-01",
    end="2024-06-30",
)
```

See also the runnable offline example at `scripts/agents/run_document_corpus.py`.
