"""Unit tests for BenchmarkArena in pyalloq_backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import (
    ArenaEntry,
    BacktestTracker,
    BenchmarkArena,
    FlatBpsCostModel,
    RollingWindowSplitter,
)
from pyalloq_core.interfaces import BaseCovarianceEstimator, BaseReturnEstimator
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq.classical import EqualWeightAllocator, InverseVolatilityAllocator


class _MeanRet(BaseReturnEstimator):
    def fit(self, data):
        return self

    def estimate(self, data):
        return data.prices.pct_change().dropna().mean() * 252.0


class _DiagCov(BaseCovarianceEstimator):
    def fit(self, data):
        return self

    def estimate(self, data):
        cov = data.prices.pct_change().dropna().cov() * 252.0
        return cov


def test_benchmark_arena_cost_parity_dsr_pbo_cpcv_and_pairwise() -> None:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-01-02", periods=220)
    rets = rng.normal(0.0005, 0.01, size=(220, 4))
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)),
        index=dates,
        columns=["A", "B", "C", "D"],
    )
    from pyalloq_core.data import MarketData

    data = MarketData(prices=prices)
    entries = [
        ArenaEntry(
            name="EQ",
            category="classical",
            strategy=StrategyPipeline(EqualWeightAllocator(), _MeanRet(), _DiagCov()),
        ),
        ArenaEntry(
            name="IV",
            category="classical",
            strategy=lambda: StrategyPipeline(
                InverseVolatilityAllocator(), _MeanRet(), _DiagCov()
            ),
            diagnostic_hook=lambda _e, res, _d: {
                "net_llm_sharpe_10m": 0.99,
                "llm_cost_usd": 0.0,
            },
        ),
    ]

    with BacktestTracker.session(reset=True, restore_on_exit=True):
        arena = BenchmarkArena(
            entries,
            splitter=RollingWindowSplitter(lookback_window=60),
            cost_model=FlatBpsCostModel(bps=5.0),
            rebalance_freq="ME",
            run_cscv_pbo=True,
            cscv_n_partitions=4,
            run_cpcv=True,
            cpcv_n_groups=4,
            cpcv_k_test=1,
            cpcv_max_paths=6,
        )
        res = arena.run(data)
        assert res.n_trials == 2
        assert set(res.leaderboard.index) == {"EQ", "IV"}
        assert "cpcv_median_sharpe" in res.leaderboard.columns
        assert res.leaderboard.loc["IV", "net_llm_sharpe_10m"] == pytest.approx(0.99)
        assert res.cscv_pbo is not None and 0.0 <= res.cscv_pbo.pbo <= 1.0
        assert len(res.pairwise_sharpe_tests) == 1
        assert "EQ" in res.cpcv_results and "IV" in res.cpcv_results
