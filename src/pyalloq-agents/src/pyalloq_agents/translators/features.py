"""Causal semantic feature publisher bridging pyalloq-agents to pyalloq.rl / pyalloq.dl."""

from __future__ import annotations

import pandas as pd
from pyalloq_core.data import MarketData

from pyalloq_agents.pit.documents import AgentMarketData


class SemanticFeaturePublisher:
    """Publishes strictly timestamped agentic signals into ``MarketData.features``.

    Keeps continuous RL/DL policy optimization cleanly decoupled inside ``pyalloq.rl``
    and ``pyalloq.dl`` while supplying ``agent_sentiment``, ``agent_disagreement``,
    ``agent_belief_at_risk``, and ``corroborated_catalysts`` aligned to ``prices.index``.
    """

    DEFAULT_CHANNELS: tuple[str, ...] = (
        "agent_sentiment",
        "agent_disagreement",
        "agent_belief_at_risk",
        "corroborated_catalysts",
    )

    def publish(
        self,
        data: MarketData,
        *,
        sentiment: pd.DataFrame | None = None,
        disagreement: pd.DataFrame | None = None,
        belief_at_risk: pd.Series | pd.DataFrame | None = None,
        corroborated_catalysts: pd.DataFrame | None = None,
        shift_lag: int = 0,
    ) -> MarketData:
        """Return a new ``MarketData`` (or ``AgentMarketData``) with aligned channels.

        Args:
            data: Input market data container (never mutated in place).
            sentiment: Per-asset sentiment matrix indexed by timestamps.
            disagreement: Per-asset cross-agent variance / dispersion matrix.
            belief_at_risk: Scalar-per-date or per-asset epistemic Belief-at-Risk.
            corroborated_catalysts: Binary/count matrix of corroborated asset catalysts.
            shift_lag: Optional extra bar lag applied before aligning to prevent any
                same-bar leakage in downstream RL environments.
        """
        idx = data.prices.index
        cols = list(data.prices.columns)
        new_features = dict(data.features)

        def _align_asset_frame(
            frame: pd.DataFrame | None, default_val: float = 0.0
        ) -> pd.DataFrame:
            if frame is None or frame.empty:
                return pd.DataFrame(default_val, index=idx, columns=cols, dtype=float)
            aligned = frame.reindex(index=idx, columns=cols).ffill().fillna(default_val)
            if shift_lag > 0:
                aligned = aligned.shift(shift_lag).fillna(default_val)
            return aligned.astype(float)

        new_features["agent_sentiment"] = _align_asset_frame(sentiment, 0.0)
        new_features["agent_disagreement"] = _align_asset_frame(disagreement, 0.0)
        new_features["corroborated_catalysts"] = _align_asset_frame(
            corroborated_catalysts, 0.0
        )

        if belief_at_risk is None:
            bar_df = pd.DataFrame({"belief_at_risk": 0.0}, index=idx, dtype=float)
        elif isinstance(belief_at_risk, pd.Series):
            s = belief_at_risk.reindex(idx).ffill().fillna(0.0)
            if shift_lag > 0:
                s = s.shift(shift_lag).fillna(0.0)
            bar_df = pd.DataFrame({"belief_at_risk": s.astype(float)}, index=idx)
        else:
            bar_df = belief_at_risk.reindex(idx).ffill().fillna(0.0)
            if shift_lag > 0:
                bar_df = bar_df.shift(shift_lag).fillna(0.0)
        new_features["agent_belief_at_risk"] = bar_df

        if isinstance(data, AgentMarketData):
            return AgentMarketData(
                assets=list(data.assets),
                prices=data.prices,
                features=new_features,
                future_features=dict(data.future_features),
                cross_sectional=data.cross_sectional,
                risk_free_rate=data.risk_free_rate,
                risk_aversion=data.risk_aversion,
                corpus=data.corpus,
                clock=data.clock,
            )
        return MarketData(
            assets=list(data.assets),
            prices=data.prices,
            features=new_features,
            future_features=dict(data.future_features),
            cross_sectional=data.cross_sectional,
            risk_free_rate=data.risk_free_rate,
            risk_aversion=data.risk_aversion,
        )


__all__ = ["SemanticFeaturePublisher"]
