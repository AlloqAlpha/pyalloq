"""Deterministic quantitative feature digest builder for specialist agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData


@dataclass(frozen=True, slots=True)
class FeatureSummaryConfig:
    """Controls deterministic numeric indicators computed outside the LLM."""

    short_momentum_window: int = 21
    medium_momentum_window: int = 63
    volatility_window: int = 21
    max_exogenous_channels: int = 8


class FeatureSummaryBuilder:
    """Converts ``MarketData`` prices/features into normalized JSON-ready summaries.

    Ensures LLM specialists consume pre-computed deterministic indicators from
    ``pyalloq-features`` and ``MarketData`` rather than performing mental arithmetic
    on raw OHLCV tables (Miyazaki et al., 2026).
    """

    def __init__(self, config: FeatureSummaryConfig | None = None) -> None:
        self.config = config or FeatureSummaryConfig()

    def build(
        self, data: MarketData
    ) -> tuple[dict[str, bool], dict[str, dict[str, Any]]]:
        """Compute ragged-NaN active ticker masks and deterministic per-asset summaries."""
        prices = data.prices
        assets = list(prices.columns)
        active_mask: dict[str, bool] = {}
        summaries: dict[str, dict[str, Any]] = {}

        if prices.empty:
            for ticker in assets:
                active_mask[ticker] = False
                summaries[ticker] = {"active": False}
            return active_mask, summaries

        last_row = prices.iloc[-1]
        rets = prices.pct_change()

        for ticker in assets:
            last_px = last_row[ticker]
            is_active = bool(
                pd.notna(last_px)
                and np.isfinite(float(last_px))
                and float(last_px) > 0.0
            )
            active_mask[ticker] = is_active
            if not is_active:
                summaries[ticker] = {"active": False}
                continue

            ser = prices[ticker].dropna()
            r_ser = rets[ticker].dropna()
            mom_s = (
                float(
                    ser.iloc[-1] / ser.iloc[-1 - self.config.short_momentum_window]
                    - 1.0
                )
                if len(ser) > self.config.short_momentum_window
                else 0.0
            )
            mom_m = (
                float(
                    ser.iloc[-1] / ser.iloc[-1 - self.config.medium_momentum_window]
                    - 1.0
                )
                if len(ser) > self.config.medium_momentum_window
                else mom_s
            )
            vol_win = r_ser.iloc[-self.config.volatility_window :]
            ann_vol = (
                float(vol_win.std(ddof=1) * np.sqrt(252.0))
                if len(vol_win) >= 2
                else 0.20
            )
            sharpe_proxy = (
                mom_m * (252.0 / max(1, self.config.medium_momentum_window))
            ) / max(ann_vol, 1e-4)
            item: dict[str, Any] = {
                "active": True,
                "last_price": round(float(last_px), 4),
                "ret_21d": round(mom_s, 5),
                "ret_63d": round(mom_m, 5),
                "ann_vol_21d": round(ann_vol, 5),
                "trend_sharpe_proxy": round(float(sharpe_proxy), 4),
            }

            if data.features:
                feat_vals: dict[str, float] = {}
                for feat_name, df_feat in list(data.features.items())[
                    : self.config.max_exogenous_channels
                ]:
                    if ticker in df_feat.columns and not df_feat.empty:
                        val = df_feat[ticker].iloc[-1]
                        if pd.notna(val) and np.isfinite(float(val)):
                            feat_vals[str(feat_name)] = round(float(val), 5)
                if feat_vals:
                    item["features"] = feat_vals

            summaries[ticker] = item

        return active_mask, summaries


__all__ = ["FeatureSummaryBuilder", "FeatureSummaryConfig"]
