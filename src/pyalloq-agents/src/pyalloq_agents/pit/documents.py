"""Point-in-time document re-exports and optional causal MarketData subclass."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.documents import DocumentCorpus, TextDocument

from pyalloq_agents.config import DecisionClock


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
