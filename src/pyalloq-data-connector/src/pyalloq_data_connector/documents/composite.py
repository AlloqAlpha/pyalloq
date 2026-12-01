"""Composite multi-source PiT document merger and persistent cache client."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Literal

from pyalloq_core.documents import DocumentCorpus, TextDocument

from pyalloq_data_connector.documents.base import BaseDocumentClient
from pyalloq_data_connector.documents.local import DocumentCorpusStore


class CompositeDocumentClient(BaseDocumentClient):
    """Merge multiple :class:`BaseDocumentClient` feeds with optional SQLite caching."""

    def __init__(
        self,
        clients: Sequence[BaseDocumentClient],
        *,
        store: DocumentCorpusStore | None = None,
        cache_mode: Literal["read_through", "replay_only", "bypass"] = "read_through",
    ) -> None:
        super().__init__(strict_timestamps=True)
        self.clients = list(clients)
        self.store = store
        self.cache_mode = cache_mode

    def fetch_raw_documents(
        self,
        tickers: Sequence[str],
        start: dt.datetime,
        end: dt.datetime,
    ) -> Sequence[TextDocument]:
        """Collect documents across all sub-clients or cached SQLite store."""
        if self.store is not None and self.cache_mode in (
            "read_through",
            "replay_only",
        ):
            cached = self.store.query(tickers=tickers, start=start, end=end)
            if self.cache_mode == "replay_only" or len(cached) > 0:
                return cached.documents

        corpora: list[DocumentCorpus] = []
        for client in self.clients:
            corpora.append(client.get_corpus(tickers, start, end))
        merged = DocumentCorpus.merge(*corpora, deduplicate=True)
        if self.store is not None and self.cache_mode == "read_through":
            self.store.upsert(merged)
        return merged.documents


__all__ = ["CompositeDocumentClient"]
