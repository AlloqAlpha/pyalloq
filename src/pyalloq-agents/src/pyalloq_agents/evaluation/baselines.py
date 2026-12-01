"""Zero-umbrella built-in baseline allocators for ``AgentBenchmarkSuite``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import (
    BaseAllocator,
    BaseCovarianceEstimator,
    BaseReturnEstimator,
)
from pyalloq_core.results import OptimizationResult

from pyalloq_agents.routers.safety import InverseVolSafeAllocator


class EqualWeightBaseline(BaseAllocator):
    """Deterministic 1/N equal-weight baseline with zero external dependencies."""

    def __init__(self, tickers: list[str] | None = None) -> None:
        super().__init__(tickers or [])

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        assets = (
            list(cov_matrix.columns)
            if cov_matrix is not None
            else list(data.prices.columns)
        )
        n = len(assets)
        w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
        return OptimizationResult(
            weights=pd.Series(w, index=assets, name="weights"),
            status="OPTIMAL_EQUAL_WEIGHT",
            name="EqualWeightBaseline",
        )


class InverseVolBaseline(InverseVolSafeAllocator):
    """Deterministic inverse-volatility baseline with zero external dependencies."""


class SimpleMeanReturnEstimator(BaseReturnEstimator):
    """Zero-umbrella historical annualized mean return estimator."""

    def __init__(self, span: int = 60, annualization_factor: float = 252.0) -> None:
        self.span = max(2, int(span))
        self.annualization_factor = float(annualization_factor)

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.Series:
        rets = data.prices.pct_change().dropna()
        if rets.empty:
            return pd.Series(0.0, index=data.prices.columns, name="expected_returns")
        mu = (
            rets.ewm(span=self.span, min_periods=1).mean().iloc[-1]
            * self.annualization_factor
        )
        return mu.fillna(0.0).rename("expected_returns")


class SimpleEmpiricalCovEstimator(BaseCovarianceEstimator):
    """Zero-umbrella empirical covariance estimator with tiny diagonal ridge."""

    def __init__(self, annualization_factor: float = 252.0) -> None:
        self.annualization_factor = float(annualization_factor)

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        assets = list(data.prices.columns)
        rets = data.prices.pct_change().dropna()
        if len(rets) < 2:
            return pd.DataFrame(
                0.04 * np.eye(len(assets)), index=assets, columns=assets
            )
        cov = (
            rets.cov().reindex(index=assets, columns=assets).fillna(0.0)
            * self.annualization_factor
        )
        cov_np = cov.to_numpy(dtype=np.float64)
        cov_np = 0.5 * (cov_np + cov_np.T) + 1e-6 * np.eye(len(assets))
        return pd.DataFrame(cov_np, index=assets, columns=assets)


__all__ = [
    "EqualWeightBaseline",
    "InverseVolBaseline",
    "SimpleEmpiricalCovEstimator",
    "SimpleMeanReturnEstimator",
]
