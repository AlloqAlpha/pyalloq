"""Local file (JSONL, CSV, Parquet) & SQLite WAL PiT document loaders and cache."""

from __future__ import annotations

import csv
import datetime as dt
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import pandas as pd
from pyalloq_core.documents import DocumentCorpus, TextDocument

from pyalloq_data_connector.documents.base import (
    BaseDocumentClient,
    normalize_utc_datetime,
)


def _doc_to_dict(doc: TextDocument) -> dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "published_at": doc.published_at.astimezone(dt.UTC).isoformat(),
        "source": doc.source,
        "title": doc.title,
        "body": doc.body,
        "tickers": list(doc.tickers),
        "metadata": dict(doc.metadata),
    }


def _dict_to_doc(
    row: dict[str, Any], *, strict_timestamps: bool = True
) -> TextDocument | None:
    raw_ts = row.get("published_at")
    if raw_ts is None or str(raw_ts).strip() == "":
        if strict_timestamps:
            raise ValueError(
                f"Document {row.get('doc_id', '<unknown>')} is missing published_at."
            )
        return None
    raw_tickers = row.get("tickers", ())
    if isinstance(raw_tickers, str):
        stripped = raw_tickers.strip()
        if stripped.startswith("["):
            tickers = tuple(str(x) for x in json.loads(stripped))
        else:
            tickers = tuple(t.strip() for t in stripped.split(",") if t.strip())
    else:
        tickers = tuple(str(t) for t in (raw_tickers or ()))

    raw_meta = row.get("metadata", {})
    if isinstance(raw_meta, str):
        meta = json.loads(raw_meta) if raw_meta.strip() else {}
    elif isinstance(raw_meta, dict):
        meta = dict(raw_meta)
    else:
        meta = {}

    return TextDocument(
        doc_id=str(row["doc_id"]),
        published_at=normalize_utc_datetime(raw_ts),
        source=str(row.get("source", "local")),
        title=str(row.get("title", "")),
        body=str(row.get("body", "")),
        tickers=tickers,
        metadata=meta,
    )


def save_corpus_jsonl(corpus: DocumentCorpus, path: str | Path) -> Path:
    """Persist a :class:`DocumentCorpus` to UTF-8 JSON Lines."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for doc in corpus:
            fh.write(json.dumps(_doc_to_dict(doc), ensure_ascii=False) + "\n")
    return out


def load_corpus_jsonl(
    path: str | Path, *, strict_timestamps: bool = True
) -> DocumentCorpus:
    """Load a :class:`DocumentCorpus` from UTF-8 JSON Lines."""
    docs: list[TextDocument] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            doc = _dict_to_doc(json.loads(line), strict_timestamps=strict_timestamps)
            if doc is not None:
                docs.append(doc)
    return DocumentCorpus(docs)


def save_corpus_csv(corpus: DocumentCorpus, path: str | Path) -> Path:
    """Persist a :class:`DocumentCorpus` to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "doc_id",
        "published_at",
        "source",
        "tickers",
        "title",
        "body",
        "metadata",
    ]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for doc in corpus:
            row = _doc_to_dict(doc)
            row["tickers"] = json.dumps(row["tickers"])
            row["metadata"] = json.dumps(row["metadata"])
            writer.writerow(row)
    return out


def load_corpus_csv(
    path: str | Path, *, strict_timestamps: bool = True
) -> DocumentCorpus:
    """Load a :class:`DocumentCorpus` from CSV."""
    docs: list[TextDocument] = []
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            doc = _dict_to_doc(dict(row), strict_timestamps=strict_timestamps)
            if doc is not None:
                docs.append(doc)
    return DocumentCorpus(docs)


def save_corpus_parquet(corpus: DocumentCorpus, path: str | Path) -> Path:
    """Persist a :class:`DocumentCorpus` to Parquet (requires ``pyarrow`` extra)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for doc in corpus:
        d = _doc_to_dict(doc)
        d["tickers"] = json.dumps(d["tickers"])
        d["metadata"] = json.dumps(d["metadata"])
        rows.append(d)
    df = pd.DataFrame(
        rows,
        columns=[
            "doc_id",
            "published_at",
            "source",
            "title",
            "body",
            "tickers",
            "metadata",
        ],
    )
    try:
        df.to_parquet(out, index=False)
    except ImportError as exc:
        raise ImportError(
            "Parquet export requires pyarrow. Install via `pip install 'pyalloq-data-connector[parquet]'`."
        ) from exc
    return out


def load_corpus_parquet(
    path: str | Path, *, strict_timestamps: bool = True
) -> DocumentCorpus:
    """Load a :class:`DocumentCorpus` from Parquet (requires ``pyarrow`` extra)."""
    try:
        df = pd.read_parquet(Path(path))
    except ImportError as exc:
        raise ImportError(
            "Parquet import requires pyarrow. Install via `pip install 'pyalloq-data-connector[parquet]'`."
        ) from exc
    docs: list[TextDocument] = []
    for row in df.to_dict(orient="records"):
        clean_row: dict[str, Any] = {str(k): v for k, v in row.items()}
        doc = _dict_to_doc(clean_row, strict_timestamps=strict_timestamps)
        if doc is not None:
            docs.append(doc)
    return DocumentCorpus(docs)


class DocumentCorpusStore:
    """Thread/process-safe SQLite WAL persistent storage and PiT query cache."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=15.0)
        self._init_schema()

    def _init_schema(self) -> None:
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                published_at TEXT NOT NULL,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                tickers_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                content_hash TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_docs_published ON documents(published_at)"
        )
        self._conn.commit()

    def upsert(self, corpus: DocumentCorpus | Sequence[TextDocument]) -> int:
        """Insert or update documents atomically; return count written."""
        rows = [
            (
                doc.doc_id,
                doc.published_at.astimezone(dt.UTC).isoformat(),
                doc.source,
                doc.title,
                doc.body,
                json.dumps(list(doc.tickers)),
                json.dumps(dict(doc.metadata)),
                doc.content_hash,
            )
            for doc in corpus
        ]
        if not rows:
            return 0
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO documents
            (doc_id, published_at, source, title, body, tickers_json, metadata_json, content_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()
        return len(rows)

    def query(
        self,
        *,
        tickers: Sequence[str] | None = None,
        start: dt.datetime | pd.Timestamp | str | None = None,
        end: dt.datetime | pd.Timestamp | str | None = None,
    ) -> DocumentCorpus:
        """Query documents filtered causally in ``[start, end]`` and by ticker."""
        clauses: list[str] = []
        params: list[str] = []
        if start is not None:
            clauses.append("published_at >= ?")
            params.append(normalize_utc_datetime(start).isoformat())
        if end is not None:
            clauses.append("published_at <= ?")
            params.append(normalize_utc_datetime(end).isoformat())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT doc_id, published_at, source, title, body, tickers_json, metadata_json FROM documents {where}"
        ticker_set = (
            {t.strip().upper() for t in tickers if t.strip()} if tickers else None
        )
        docs: list[TextDocument] = []
        for (
            doc_id,
            pub_iso,
            source,
            title,
            body,
            tick_json,
            meta_json,
        ) in self._conn.execute(sql, params):
            doc_ticks = tuple(json.loads(tick_json))
            if (
                ticker_set is not None
                and doc_ticks
                and not ({str(t).upper() for t in doc_ticks} & ticker_set)
            ):
                continue
            docs.append(
                TextDocument(
                    doc_id=str(doc_id),
                    published_at=normalize_utc_datetime(str(pub_iso)),
                    source=str(source),
                    title=str(title),
                    body=str(body),
                    tickers=doc_ticks,
                    metadata=dict(json.loads(meta_json)),
                )
            )
        return DocumentCorpus(docs)

    def close(self) -> None:
        """Close underlying SQLite handle."""
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class LocalDocumentClient(BaseDocumentClient):
    """Offline loader reading JSONL, CSV, Parquet, or SQLite WAL document stores."""

    def __init__(
        self,
        path: str | Path,
        *,
        file_format: str | None = None,
        strict_timestamps: bool = True,
    ) -> None:
        super().__init__(strict_timestamps=strict_timestamps)
        self.path = Path(path)
        self.file_format = (
            file_format.lower().lstrip(".")
            if file_format
            else self.path.suffix.lower().lstrip(".")
        )

    def fetch_raw_documents(
        self,
        tickers: Sequence[str],
        start: dt.datetime,
        end: dt.datetime,
    ) -> Sequence[TextDocument]:
        """Load matching documents from the configured local file or SQLite store."""
        fmt = self.file_format
        if fmt in ("sqlite", "db", "sqlite3"):
            with DocumentCorpusStore(self.path) as store:
                return store.query(tickers=tickers, start=start, end=end).documents
        if fmt in ("jsonl", "ndjson"):
            return load_corpus_jsonl(
                self.path, strict_timestamps=self.strict_timestamps
            ).documents
        if fmt == "csv":
            return load_corpus_csv(
                self.path, strict_timestamps=self.strict_timestamps
            ).documents
        if fmt in ("parquet", "pq"):
            return load_corpus_parquet(
                self.path, strict_timestamps=self.strict_timestamps
            ).documents
        raise ValueError(
            f"Unsupported local corpus format '{fmt}' for path {self.path}."
        )


__all__ = [
    "DocumentCorpusStore",
    "LocalDocumentClient",
    "load_corpus_csv",
    "load_corpus_jsonl",
    "load_corpus_parquet",
    "save_corpus_csv",
    "save_corpus_jsonl",
    "save_corpus_parquet",
]
