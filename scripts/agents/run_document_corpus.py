"""Offline example: PiT document corpus ingestion via Local JSONL, SQLite WAL, and Composite clients."""

from __future__ import annotations

import datetime as dt
import tempfile
from pathlib import Path

from pyalloq_core.documents import DocumentCorpus, TextDocument
from pyalloq_data_connector.documents import (
    CompositeDocumentClient,
    DocumentCorpusStore,
    LocalDocumentClient,
    save_corpus_jsonl,
)


def main() -> None:
    seed_docs = [
        TextDocument(
            doc_id="sec-aapl-10q-q1",
            published_at=dt.datetime(2024, 2, 2, 21, 15, tzinfo=dt.UTC),
            source="sec_edgar",
            title="Form 10-Q Q1 FY24",
            body="Services gross margin expanded while iPhone installed base hit an all-time high.",
            tickers=("AAPL",),
            metadata={"form": "10-Q"},
        ),
        TextDocument(
            doc_id="news-msft-cloud",
            published_at=dt.datetime(2024, 3, 18, 13, 30, tzinfo=dt.UTC),
            source="finnhub_news",
            title="Azure Enterprise AI Demand Update",
            body="Commercial bookings accelerated 19% year over year driven by cloud infrastructure.",
            tickers=("MSFT",),
        ),
        TextDocument(
            doc_id="sec-aapl-10q-q2-future",
            published_at=dt.datetime(2024, 5, 3, 20, 30, tzinfo=dt.UTC),
            source="sec_edgar",
            title="Form 10-Q Q2 FY24",
            body="Share repurchase authorization increased alongside steady services revenue.",
            tickers=("AAPL",),
            metadata={"form": "10-Q"},
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="pyalloq_docs_demo_") as tmp_str:
        tmp = Path(tmp_str)
        jsonl_path = tmp / "filings.jsonl"
        db_path = tmp / "pit_store.sqlite3"

        seed_corpus = DocumentCorpus(seed_docs)
        save_corpus_jsonl(seed_corpus, jsonl_path)

        local_client = LocalDocumentClient(jsonl_path)
        store = DocumentCorpusStore(db_path)
        composite = CompositeDocumentClient(
            [local_client], store=store, cache_mode="read_through"
        )
        fetched = composite.get_corpus(
            tickers=["AAPL", "MSFT"],
            start="2024-01-01",
            end="2024-06-01",
        )

        cutoff = dt.datetime(2024, 4, 1, 0, 0, tzinfo=dt.UTC)
        pit_corpus = store.query(end=cutoff, tickers=["AAPL", "MSFT"])
        print(f"Total fetched documents : {len(fetched.documents)}")
        print(
            f"PiT docs <= {cutoff.date()}: {[d.doc_id for d in pit_corpus.documents]}"
        )
        store.close()


if __name__ == "__main__":
    main()
