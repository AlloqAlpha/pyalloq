"""FinMem-style 30/90/365-day stratified causal episodic memory."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np

from pyalloq_agents.memory.embedders import HashingTfidfEmbedder, TextEmbedder


@dataclass
class MemoryEntry:
    """Single stored episodic market event with tier and access count."""

    memory_id: str
    event_time_utc: dt.datetime
    text: str
    realized_outcome: float = 0.0
    importance: float = 0.5
    tier: int = 0  # 0 = shallow (30d), 1 = intermediate (90d), 2 = deep (365d)
    access_count: int = 0
    tickers: tuple[str, ...] = ()
    embedding: np.ndarray | None = field(default=None, repr=False)


class LayeredEpisodicMemory:
    """Stratified 30/90/365-day episodic recall with strict causal filtering.

    Implements FinMem (arXiv:2311.13743) with FARSIGHT causal safeguards:
      - Shallow (:math:`Q_0 = 30` days), intermediate (:math:`Q_1 = 90` days),
        and deep (:math:`Q_2 = 365` days) exponential recency decay.
      - Scores candidates by normalized exponential recency, cosine embedding
        relevancy, and importance.
      - Promotes frequently accessed events upward across tiers.
      - Strictly enforces :math:`t_E < t_{\\text{decision}}` so walk-forward
        backtests never peek into future events.
    """

    TIER_HALF_LIVES_DAYS: tuple[float, float, float] = (30.0, 90.0, 365.0)

    def __init__(
        self,
        *,
        embedder: TextEmbedder | None = None,
        promotion_threshold: int = 3,
        max_entries: int = 2000,
    ) -> None:
        self.embedder: TextEmbedder = embedder or HashingTfidfEmbedder()
        self.promotion_threshold = max(1, int(promotion_threshold))
        self.max_entries = max(10, int(max_entries))
        self._entries: list[MemoryEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        """Remove all stored memories."""
        self._entries.clear()

    def add(
        self,
        *,
        memory_id: str,
        event_time: dt.datetime,
        text: str,
        realized_outcome: float = 0.0,
        importance: float = 0.5,
        tier: int = 0,
        tickers: tuple[str, ...] = (),
    ) -> MemoryEntry:
        """Insert a timestamped memory event into tier ``tier in {0, 1, 2}``."""
        ts = (
            event_time.replace(tzinfo=dt.UTC)
            if event_time.tzinfo is None
            else event_time.astimezone(dt.UTC)
        )
        vec = self.embedder.embed([text])[0]
        entry = MemoryEntry(
            memory_id=memory_id,
            event_time_utc=ts,
            text=text,
            realized_outcome=float(realized_outcome),
            importance=float(np.clip(importance, 0.0, 1.0)),
            tier=int(np.clip(tier, 0, 2)),
            tickers=tuple(tickers),
            embedding=vec,
        )
        self._entries.append(entry)
        if len(self._entries) > self.max_entries:
            self._entries.pop(0)
        return entry

    def retrieve(
        self,
        query: str,
        *,
        decision_time: dt.datetime,
        top_k: int = 5,
        ticker: str | None = None,
        promote: bool = True,
    ) -> list[MemoryEntry]:
        """Retrieve top-``k`` strictly causal memories (``t_E < decision_time``)."""
        dec_utc = (
            decision_time.replace(tzinfo=dt.UTC)
            if decision_time.tzinfo is None
            else decision_time.astimezone(dt.UTC)
        )
        causal = [
            e
            for e in self._entries
            if e.event_time_utc < dec_utc
            and (ticker is None or not e.tickers or ticker in e.tickers)
        ]
        if not causal:
            return []

        q_vec = self.embedder.embed([query])[0]
        scored: list[tuple[float, MemoryEntry]] = []
        for entry in causal:
            age_days = max(
                0.0, (dec_utc - entry.event_time_utc).total_seconds() / 86400.0
            )
            q_l = self.TIER_HALF_LIVES_DAYS[entry.tier]
            s_recency = math.exp(-age_days / q_l)
            e_vec = (
                entry.embedding
                if entry.embedding is not None
                else self.embedder.embed([entry.text])[0]
            )
            s_rel = max(0.0, float(np.dot(q_vec, e_vec)))
            total_score = 0.40 * s_recency + 0.40 * s_rel + 0.20 * entry.importance
            scored.append((total_score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [entry for _, entry in scored[: max(1, int(top_k))]]
        if promote:
            for entry in selected:
                entry.access_count += 1
                if entry.access_count >= self.promotion_threshold and entry.tier < 2:
                    entry.tier += 1
        return selected


__all__ = ["LayeredEpisodicMemory", "MemoryEntry"]
