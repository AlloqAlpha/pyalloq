"""Point-in-time document containers and optional causal MarketData subclass."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pyalloq_core.data import MarketData

from pyalloq_agents.config import DecisionClock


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
        ts = self.published_at
        if ts.tzinfo is None:
            object.__setattr__(self, "published_at", ts.replace(tzinfo=dt.UTC))
        else:
            object.__setattr__(self, "published_at", ts.astimezone(dt.UTC))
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
        decision_ts: dt.datetime,
        *,
        clock: DecisionClock | None = None,
        lookback_days: int | None = None,
        tickers: set[str] | None = None,
    ) -> DocumentCorpus:
        """Return only documents causally visible on or before ``decision_ts``."""
        clk = clock or DecisionClock()
        dec_utc = clk.normalize_timestamp(decision_ts)
        min_utc = (
            dec_utc - dt.timedelta(days=int(lookback_days))
            if lookback_days is not None
            else None
        )
        out: list[TextDocument] = []
        for doc in self._documents:
            if not clk.is_visible(doc.published_at, dec_utc):
                continue
            if min_utc is not None and doc.published_at < min_utc:
                continue
            if tickers is not None and doc.tickers and not (set(doc.tickers) & tickers):
                continue
            out.append(doc)
        return DocumentCorpus(out)

    def to_dataframe(self) -> pd.DataFrame:
        """Export corpus metadata and text into a pandas DataFrame."""
        if not self._documents:
            return pd.DataFrame(
                columns=["doc_id", "published_at", "source", "tickers", "title", "body"]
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


@dataclass(kw_only=True)
class AgentMarketData(MarketData):
    """Optional ``MarketData`` subclass attaching a causally sliced :class:`DocumentCorpus`.

    Note:
        Some PyAlloq components (e.g., ``PurgedKFoldSplitter`` or
        ``EnsembleAllocator(optimal_cardinality_cap=True)``) construct plain
        ``MarketData`` instances internally. Always prefer injecting a
        :class:`PiTContextGate` with the full corpus into agent components so
        documents are never silently dropped across splitter rebuilds.
    """

    corpus: DocumentCorpus = field(default_factory=DocumentCorpus)
    clock: DecisionClock = field(default_factory=DecisionClock)

    def slice_time(
        self,
        end_date: pd.Timestamp,
        lookback: int | None = None,
        horizon_steps: int = 0,
    ) -> AgentMarketData:
        """Slice both numeric market matrices and attached text causally."""
        base = super().slice_time(
            end_date=end_date, lookback=lookback, horizon_steps=horizon_steps
        )
        decision_utc = self.clock.resolve_decision_time(end_date)
        causal_corpus = self.corpus.filter_before(decision_utc, clock=self.clock)
        return AgentMarketData(
            assets=list(base.assets),
            prices=base.prices,
            features=base.features,
            future_features=base.future_features,
            cross_sectional=base.cross_sectional,
            risk_free_rate=base.risk_free_rate,
            risk_aversion=base.risk_aversion,
            corpus=causal_corpus,
            clock=self.clock,
        )


__all__ = ["AgentMarketData", "DocumentCorpus", "TextDocument"]
