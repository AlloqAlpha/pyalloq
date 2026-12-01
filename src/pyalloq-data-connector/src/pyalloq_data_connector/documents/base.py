"""Abstract base class for point-in-time document corpus ingestion clients."""

from __future__ import annotations

import datetime as dt
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence

import pandas as pd
from pyalloq_core.documents import DocumentCorpus, TextDocument


def normalize_utc_datetime(value: dt.datetime | pd.Timestamp | str) -> dt.datetime:
    """Parse an arbitrary date/datetime string or object into timezone-aware UTC."""
    if isinstance(value, dt.datetime):
        parsed = value
    else:
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            raise ValueError(f"Invalid timestamp: {value!r}")
        parsed = ts.to_pydatetime()
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC)


class BaseDocumentClient(ABC):
    """Abstract base class for external and local PiT document adapters."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        rate_limit_seconds: float = 0.0,
        strict_timestamps: bool = True,
    ) -> None:
        self.api_key = api_key
        self.rate_limit_seconds = max(0.0, float(rate_limit_seconds))
        self.strict_timestamps = bool(strict_timestamps)
        self._last_request_monotonic: float = 0.0

    def _throttle(self) -> None:
        """Sleep if needed to respect provider rate limits."""
        if self.rate_limit_seconds <= 0.0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        if elapsed < self.rate_limit_seconds:
            time.sleep(self.rate_limit_seconds - elapsed)
        self._last_request_monotonic = time.monotonic()

    @abstractmethod
    def fetch_raw_documents(
        self,
        tickers: Sequence[str],
        start: dt.datetime,
        end: dt.datetime,
    ) -> Sequence[TextDocument]:
        """Fetch raw :class:`TextDocument` items in ``[start, end]`` UTC."""

    @staticmethod
    def _dedup_key(doc: TextDocument) -> tuple[str, str, str]:
        norm_title = re.sub(r"\s+", " ", doc.title.strip().lower())
        return (
            doc.source.strip().lower(),
            norm_title,
            doc.published_at.date().isoformat(),
        )

    def get_corpus(
        self,
        tickers: Sequence[str],
        start: dt.datetime | pd.Timestamp | str,
        end: dt.datetime | pd.Timestamp | str,
        *,
        deduplicate: bool = True,
    ) -> DocumentCorpus:
        """Fetch, UTC-filter, and deduplicate documents into a causal :class:`DocumentCorpus`."""
        start_utc = normalize_utc_datetime(start)
        end_utc = normalize_utc_datetime(end)
        if end_utc < start_utc:
            raise ValueError("end timestamp must be >= start timestamp.")

        norm_tickers = [t.strip().upper() for t in tickers if t.strip()]
        raw_docs = self.fetch_raw_documents(norm_tickers, start_utc, end_utc)

        filtered: list[TextDocument] = []
        seen_hashes: set[str] = set()
        seen_keys: set[tuple[str, str, str]] = set()

        for doc in raw_docs:
            pub = doc.published_at
            if pub < start_utc or pub > end_utc:
                continue
            if norm_tickers and doc.tickers:
                doc_ticks = {t.upper() for t in doc.tickers}
                if not (doc_ticks & set(norm_tickers)):
                    continue
            if deduplicate:
                ch = doc.content_hash
                dk = self._dedup_key(doc)
                if ch in seen_hashes or dk in seen_keys:
                    continue
                seen_hashes.add(ch)
                seen_keys.add(dk)
            filtered.append(doc)

        return DocumentCorpus(filtered)


__all__ = ["BaseDocumentClient", "normalize_utc_datetime"]
