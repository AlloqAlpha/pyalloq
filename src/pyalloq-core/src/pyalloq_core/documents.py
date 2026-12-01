"""Pure point-in-time document contracts shared across PyAlloq packages."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class CausalityClock(Protocol):
    """Protocol for decision clocks filtering causal document visibility."""

    def normalize_timestamp(self, ts: Any) -> dt.datetime:
        """Convert an arbitrary timestamp to a timezone-aware UTC datetime."""

    def is_visible(self, published_at: Any, decision_ts: dt.datetime) -> bool:
        """Return True iff ``published_at`` is causally visible at ``decision_ts``."""


def _normalize_utc(ts: pd.Timestamp | dt.datetime | str) -> dt.datetime:
    if isinstance(ts, dt.datetime):
        py_dt = ts
    else:
        parsed = pd.Timestamp(ts)
        if pd.isna(parsed):
            raise ValueError("Timestamp cannot be NaT/NaN.")
        py_dt = parsed.to_pydatetime()
    if py_dt.tzinfo is None:
        return py_dt.replace(tzinfo=dt.UTC)
    return py_dt.astimezone(dt.UTC)


@dataclass(frozen=True, slots=True)
class TextDocument:
    """Immutable timestamped external document (news, filing, transcript)."""

    doc_id: str
    published_at: dt.datetime
    source: str
    title: str
    body: str
    tickers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.doc_id.strip():
            raise ValueError("TextDocument.doc_id must be non-empty.")
        ts = _normalize_utc(self.published_at)
        object.__setattr__(self, "published_at", ts)
        object.__setattr__(
            self,
            "tickers",
            tuple(dict.fromkeys(t.strip() for t in self.tickers if t.strip())),
        )

    @property
    def content_hash(self) -> str:
        """Deterministic SHA-256 digest of document identity, timestamp, and text."""
        payload = json.dumps(
            {
                "doc_id": self.doc_id,
                "published_at": self.published_at.isoformat(),
                "source": self.source,
                "title": self.title,
                "body": self.body,
                "tickers": list(self.tickers),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DocumentCorpus:
    """Immutable, causally filterable collection of :class:`TextDocument`s."""

    def __init__(self, documents: Iterable[TextDocument] = ()) -> None:
        ordered = sorted(
            documents,
            key=lambda d: (d.published_at, d.doc_id),
        )
        self._documents: tuple[TextDocument, ...] = tuple(ordered)

    def __len__(self) -> int:
        return len(self._documents)

    def __iter__(self) -> Iterator[TextDocument]:
        return iter(self._documents)

    @property
    def documents(self) -> tuple[TextDocument, ...]:
        """Return ordered immutable tuple of documents."""
        return self._documents

    def filter_before(
        self,
        decision_ts: dt.datetime | pd.Timestamp | str,
        *,
        clock: CausalityClock | None = None,
        availability_lag_minutes: int = 0,
        lookback_days: int | None = None,
        tickers: set[str] | None = None,
    ) -> DocumentCorpus:
        """Return only documents causally visible on or before ``decision_ts``."""
        if clock is not None:
            dec_utc = clock.normalize_timestamp(decision_ts)
        else:
            dec_utc = _normalize_utc(decision_ts)
        lag = dt.timedelta(minutes=max(0, int(availability_lag_minutes)))
        min_utc = (
            dec_utc - dt.timedelta(days=int(lookback_days))
            if lookback_days is not None
            else None
        )
        out: list[TextDocument] = []
        for doc in self._documents:
            visible = (
                clock.is_visible(doc.published_at, dec_utc)
                if clock is not None
                else (doc.published_at + lag) <= dec_utc
            )
            if not visible:
                continue
            if min_utc is not None and doc.published_at < min_utc:
                continue
            if tickers is not None and doc.tickers and not (set(doc.tickers) & tickers):
                continue
            out.append(doc)
        return DocumentCorpus(out)

    @classmethod
    def merge(
        cls, *corpora: DocumentCorpus, deduplicate: bool = True
    ) -> DocumentCorpus:
        """Combine multiple corpora, optionally deduplicating by ``content_hash``."""
        docs: list[TextDocument] = []
        seen_hashes: set[str] = set()
        for corpus in corpora:
            for doc in corpus:
                if deduplicate:
                    h = doc.content_hash
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                docs.append(doc)
        return cls(docs)

    def to_dataframe(self) -> pd.DataFrame:
        """Export corpus metadata and text into a pandas DataFrame."""
        if not self._documents:
            return pd.DataFrame(
                columns=[
                    "doc_id",
                    "published_at",
                    "source",
                    "tickers",
                    "title",
                    "body",
                ]
            )
        return pd.DataFrame(
            [
                {
                    "doc_id": d.doc_id,
                    "published_at": d.published_at,
                    "source": d.source,
                    "tickers": list(d.tickers),
                    "title": d.title,
                    "body": d.body,
                }
                for d in self._documents
            ]
        )


__all__ = ["CausalityClock", "DocumentCorpus", "TextDocument"]
