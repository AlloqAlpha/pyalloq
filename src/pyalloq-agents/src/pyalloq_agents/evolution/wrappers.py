"""Sandboxed ReturnEstimator and IPS-projected Allocator wrappers for evolved code."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator, BaseReturnEstimator
from pyalloq_core.results import OptimizationResult

from pyalloq_agents.evolution.sandbox import BaseCodeSandbox, SubprocessSandbox
from pyalloq_agents.schemas.ips import (
    IPSComputabilityValidator,
    IPSConstraintSchema,
)


class SandboxedReturnEstimator(BaseReturnEstimator):
    """Track 1 wrapper executing evolved ``compute_alpha(prices, features)`` in sandbox."""

    def __init__(
        self,
        source: str,
        *,
        name: str = "EvolvedAlpha",
        sandbox: BaseCodeSandbox | None = None,
        annualize_scale: float = 1.0,
    ) -> None:
        self.source = source
        self.name = name
        self.sandbox: BaseCodeSandbox = sandbox or SubprocessSandbox()
        self.annualize_scale = float(annualize_scale)
        self.last_error_: str = ""

    def fit(self, data: MarketData) -> SandboxedReturnEstimator:
        return self

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.Series:
        """Evaluate evolved alpha expression safely inside sandbox; fallback on error."""
        assets = list(data.prices.columns)
        res = self.sandbox.execute_alpha(self.source, data.prices, data.features)
        if res.ok and res.values is not None and len(res.values) == len(assets):
            self.last_error_ = ""
            vals = np.clip(res.values * self.annualize_scale, -2.0, 2.0)
            return pd.Series(vals, index=assets, name="expected_returns")

        self.last_error_ = res.error
        rets = data.prices.pct_change().dropna()
        if not rets.empty:
            fallback = (rets.mean() * 252.0).reindex(assets).fillna(0.0)
            return pd.Series(
                fallback.to_numpy(dtype=np.float64),
                index=assets,
                name="expected_returns",
            )
        return pd.Series(
            np.zeros(len(assets), dtype=np.float64),
            index=assets,
            name="expected_returns",
        )


class SandboxedAllocator(BaseAllocator):
    """Track 2 wrapper executing ``compute_weights`` with mandatory IPS projection."""

    def __init__(
        self,
        source: str,
        *,
        name: str = "EvolvedAllocator",
        ips_schema: IPSConstraintSchema | None = None,
        sandbox: BaseCodeSandbox | None = None,
        tickers: list[str] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        self.source = source
        self.name = name
        self.ips_schema = ips_schema or IPSConstraintSchema()
        self.validator = IPSComputabilityValidator(self.ips_schema)
        self.sandbox: BaseCodeSandbox = sandbox or SubprocessSandbox()
        self.last_error_: str = ""

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        """Execute candidate weight policy in sandbox and project through IPS polytope."""
        if cov_matrix is None or expected_returns is None:
            exp_ret, cov_df = self._prepare_inputs(
                data.prices, expected_returns=expected_returns
            )
            cov_matrix = cov_matrix if cov_matrix is not None else cov_df
            expected_returns = (
                expected_returns if expected_returns is not None else exp_ret
            )

        assets = list(cov_matrix.columns)
        res = self.sandbox.execute_weights(
            self.source,
            data.prices[assets],
            cov_matrix,
            expected_returns.reindex(assets).fillna(0.0),
            data.features,
        )
        if res.ok and res.values is not None and len(res.values) == len(assets):
            self.last_error_ = ""
            raw_w = pd.Series(res.values, index=assets, dtype=np.float64)
            status = "OPTIMAL_SANDBOXED_IPS_PROJECTED"
        else:
            self.last_error_ = res.error
            vols = np.sqrt(
                np.maximum(np.diag(cov_matrix.to_numpy(dtype=np.float64)), 1e-8)
            )
            inv_v = 1.0 / vols
            raw_w = pd.Series(inv_v / np.sum(inv_v), index=assets, dtype=np.float64)
            status = "FALLBACK_INVERSE_VOL_IPS_PROJECTED"

        # Mandatory deterministic IPS projection + non-negative normalization guard
        proj_w = self.validator.project(raw_w, cov_matrix)
        return OptimizationResult(
            weights=proj_w,
            status=status,
            name=self.name,
            metadata={"sandbox_ok": res.ok, "sandbox_error": self.last_error_},
        )


__all__ = ["SandboxedAllocator", "SandboxedReturnEstimator"]
