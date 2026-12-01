"""Model-bypassing safety wrappers: Drawdown circuit breaker and Signed-Trust abstention."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.meta import FixedShareStrategy
from pyalloq_core.results import OptimizationResult

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import FallbackReason
from pyalloq_agents.models._invoke import record_fallback


class InverseVolSafeAllocator(BaseAllocator):
    """Lightweight, zero-umbrella low-turnover defensive anchor allocator."""

    def __init__(self, tickers: list[str] | None = None) -> None:
        super().__init__(tickers or [])

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        """Allocate inversely proportional to asset volatility."""
        assets = (
            list(cov_matrix.columns)
            if cov_matrix is not None
            else list(data.prices.columns)
        )
        if cov_matrix is None:
            _, cov_matrix = self._prepare_inputs(data.prices)
        diag = np.maximum(
            np.diag(
                cov_matrix.reindex(index=assets, columns=assets)
                .fillna(0.04)
                .to_numpy(dtype=np.float64)
            ),
            1e-8,
        )
        inv_vol = 1.0 / np.sqrt(diag)
        w = inv_vol / np.sum(inv_vol)
        return OptimizationResult(
            weights=pd.Series(w, index=assets, name="weights"),
            status="OPTIMAL_SAFE_INVERSE_VOL",
            name="InverseVolSafeAllocator",
        )


class DrawdownCircuitBreakerAllocator(BaseAllocator):
    """Model-bypassing external max-drawdown and daily-CVaR safety interrupt.

    Implements FARSIGHT security systematization (Wang et al., Oct 2026): loss
    limits and stop-loss overrides live strictly outside the LLM so no prompt
    injection or debate consensus can bypass risk ceilings.
    """

    def __init__(
        self,
        base_allocator: BaseAllocator,
        *,
        safe_allocator: BaseAllocator | None = None,
        context: AgentRunContext | None = None,
        max_trailing_drawdown: float = 0.12,
        max_daily_cvar: float = 0.04,
        cvar_alpha: float = 0.05,
        lookback_window: int = 63,
        tickers: list[str] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        self.base_allocator = base_allocator
        self.safe_allocator = safe_allocator or InverseVolSafeAllocator()
        self.context = context or AgentRunContext()
        self.max_trailing_drawdown = float(max(0.005, max_trailing_drawdown))
        self.max_daily_cvar = float(max(0.001, max_daily_cvar))
        self.cvar_alpha = float(np.clip(cvar_alpha, 0.01, 0.25))
        self.lookback_window = max(10, int(lookback_window))
        self.last_triggered_: bool = False

    def reset(self) -> None:
        """Reset transient trigger state."""
        self.last_triggered_ = False

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        """Allocate via ``base_allocator`` unless trailing drawdown or CVaR trips."""
        if cov_matrix is None:
            _, cov_matrix = self._prepare_inputs(
                data.prices, expected_returns=expected_returns
            )
        assets = list(cov_matrix.columns)
        prop_res = self.base_allocator.allocate(
            data, cov_matrix=cov_matrix, expected_returns=expected_returns, **kwargs
        )
        w_prop = prop_res.weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)

        rets = data.prices[assets].pct_change().dropna().iloc[-self.lookback_window :]
        triggered = False
        trigger_reasons: list[str] = []

        if len(rets) >= 5:
            port_r = rets.to_numpy(dtype=np.float64) @ w_prop
            cum = np.cumprod(1.0 + port_r)
            peak = np.maximum.accumulate(cum)
            mdd = float(abs(np.min(cum / np.maximum(peak, 1e-12) - 1.0)))
            if mdd > self.max_trailing_drawdown:
                triggered = True
                trigger_reasons.append(
                    f"trailing_drawdown({mdd:.3f}>{self.max_trailing_drawdown:.3f})"
                )

            n_tail = max(1, int(np.ceil(len(port_r) * self.cvar_alpha)))
            worst = np.sort(port_r)[:n_tail]
            cvar_loss = float(-np.mean(worst))
            if cvar_loss > self.max_daily_cvar:
                triggered = True
                trigger_reasons.append(
                    f"daily_cvar({cvar_loss:.4f}>{self.max_daily_cvar:.4f})"
                )

        self.last_triggered_ = triggered
        dec_ts = data.prices.index[-1] if not data.prices.empty else None
        if not triggered:
            self.context.trace.record_safety(
                decision_time=dec_ts,
                component="DrawdownCircuitBreakerAllocator",
                follow_weight=1.0,
                reverse_weight=0.0,
                safe_weight=0.0,
                circuit_breaker_triggered=False,
            )
            return prop_res

        safe_res = self.safe_allocator.allocate(
            data, cov_matrix=cov_matrix, expected_returns=expected_returns, **kwargs
        )
        record_fallback(
            context=self.context,
            component="DrawdownCircuitBreakerAllocator",
            model_id="external_risk_gate",
            model_family="deterministic",
            snapshot_hash="",
            prompt_template=None,
            reason=FallbackReason.DRAWDOWN_CIRCUIT_BREAKER,
            detail="; ".join(trigger_reasons),
        )
        self.context.trace.record_safety(
            decision_time=dec_ts,
            component="DrawdownCircuitBreakerAllocator",
            follow_weight=0.0,
            reverse_weight=0.0,
            safe_weight=1.0,
            circuit_breaker_triggered=True,
            reasons=tuple(trigger_reasons),
        )
        meta = dict(safe_res.metadata)
        meta["circuit_breaker_triggered"] = True
        meta["trigger_reasons"] = trigger_reasons
        return OptimizationResult(
            weights=safe_res.weights.reindex(assets).fillna(0.0),
            status="CIRCUIT_BREAKER_SAFE_OVERRIDE",
            name=f"DrawdownCircuitBreaker({self.safe_allocator.__class__.__name__})",
            expected_return=safe_res.expected_return,
            volatility=safe_res.volatility,
            sharpe_ratio=safe_res.sharpe_ratio,
            metadata=meta,
        )


def _project_simplex_nonneg(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex."""
    k = len(v)
    if k == 0:
        return v.copy()
    if k == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, k + 1)
    cond = u - cssv / ind > 0.0
    rho = int(ind[cond][-1]) if np.any(cond) else 1
    theta = float(cssv[rho - 1]) / float(rho)
    return np.asarray(np.maximum(v - theta, 0.0), dtype=np.float64)


ReverseFn = Callable[[np.ndarray], np.ndarray]


class SignedTrustSafetyWrapper(BaseAllocator):
    """Signed-trust & safe abstention wrapper (MohammadpourAzari, Zarei & Fazli, 2026).

    Guards against silent polarity flips across universes/regimes by maintaining
    three staggered horizon-``H`` shadow sleeves:
      - **Follow**: active ``base_allocator`` weights :math:`w_{\\text{follow}}`.
      - **Reverse**: feasible inverse-rank tilt projected onto the mandate simplex
        :math:`\\Pi_\\Delta(2/N - w_{\\text{follow}})` (or custom ``reverse_fn``).
      - **Safe**: fully invested low-turnover ``safe_allocator`` anchor (defaults to
        :class:`InverseVolSafeAllocator`).

    A :class:`FixedShareStrategy` master updates sleeve weights over causal trailing
    returns, and a one-sided **evidence gate + delayed collateral budget** shifts
    unsupported active mass onto ``Safe`` without causing the learner to forget.
    """

    def __init__(
        self,
        base_allocator: BaseAllocator,
        *,
        safe_allocator: BaseAllocator | None = None,
        context: AgentRunContext | None = None,
        horizon_window: int = 21,
        evidence_threshold: float = 0.0,
        switching_rate: float = 0.08,
        learning_rate: float = 12.0,
        collateral_decay: float = 0.85,
        reverse_fn: ReverseFn | None = None,
        tickers: list[str] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        self.base_allocator = base_allocator
        self.safe_allocator = safe_allocator or InverseVolSafeAllocator()
        self.context = context or AgentRunContext()
        self.horizon_window = max(3, int(horizon_window))
        self.evidence_threshold = float(evidence_threshold)
        self.master = FixedShareStrategy(
            switching_rate=switching_rate, learning_rate=learning_rate
        )
        self.collateral_decay = float(np.clip(collateral_decay, 0.0, 0.99))
        self.reverse_fn = reverse_fn
        self._collateral_trust: float = 1.0
        self.last_sleeve_weights_: dict[str, float] = {}

    def reset(self) -> None:
        """Reset delayed collateral trust budget."""
        self._collateral_trust = 1.0
        self.last_sleeve_weights_ = {}

    def _feasible_reverse(self, w_follow: np.ndarray) -> np.ndarray:
        if self.reverse_fn is not None:
            raw = np.asarray(self.reverse_fn(w_follow), dtype=np.float64)
            return _project_simplex_nonneg(raw)
        n = len(w_follow)
        if n == 0:
            return w_follow
        target = (2.0 / float(n)) - w_follow
        return _project_simplex_nonneg(target)

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        """Blend Follow/Reverse/Safe sleeves with one-sided evidence gate & collateral."""
        if cov_matrix is None:
            _, cov_matrix = self._prepare_inputs(
                data.prices, expected_returns=expected_returns
            )
        assets = list(cov_matrix.columns)
        n_assets = len(assets)

        res_follow = self.base_allocator.allocate(
            data, cov_matrix=cov_matrix, expected_returns=expected_returns, **kwargs
        )
        res_safe = self.safe_allocator.allocate(
            data, cov_matrix=cov_matrix, expected_returns=expected_returns, **kwargs
        )

        w_follow = _project_simplex_nonneg(
            res_follow.weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
        )
        w_safe = _project_simplex_nonneg(
            res_safe.weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
        )
        w_rev = self._feasible_reverse(w_follow)

        rets = data.prices[assets].pct_change().dropna().iloc[-self.horizon_window :]
        if len(rets) < 2 or n_assets == 0:
            self.last_sleeve_weights_ = {"follow": 0.5, "reverse": 0.0, "safe": 0.5}
            w_out = 0.5 * w_follow + 0.5 * w_safe
            return OptimizationResult(
                weights=pd.Series(w_out, index=assets, name="weights"),
                status="OPTIMAL_SIGNED_TRUST_INIT",
                name="SignedTrustSafetyWrapper",
            )

        ret_mat = rets.to_numpy(dtype=np.float64)
        sleeve_mat = np.column_stack(
            [ret_mat @ w_follow, ret_mat @ w_rev, ret_mat @ w_safe]
        )  # (H, 3)

        alpha = self.master.compute_meta_weights(sleeve_mat)
        # One-sided evidence gate: excess realized return of Follow/Reverse over Safe
        mean_follow = float(np.mean(sleeve_mat[:, 0]))
        mean_rev = float(np.mean(sleeve_mat[:, 1]))
        mean_safe = float(np.mean(sleeve_mat[:, 2]))

        p_follow = (
            float(alpha[0])
            if (mean_follow - mean_safe) > self.evidence_threshold
            else 0.0
        )
        p_rev = (
            float(alpha[1]) if (mean_rev - mean_safe) > self.evidence_threshold else 0.0
        )
        p_active = p_follow + p_rev

        # Delayed collateral budget dampens active mass smoothly when evidence drops
        evidence_ok = 1.0 if p_active > 0.0 else 0.0
        self._collateral_trust = (
            self.collateral_decay * self._collateral_trust
            + (1.0 - self.collateral_decay) * evidence_ok
        )
        p_follow_eff = p_follow * self._collateral_trust
        p_rev_eff = p_rev * self._collateral_trust
        p_safe_eff = max(0.0, 1.0 - (p_follow_eff + p_rev_eff))

        w_blend = p_follow_eff * w_follow + p_rev_eff * w_rev + p_safe_eff * w_safe
        w_blend = _project_simplex_nonneg(w_blend)

        self.last_sleeve_weights_ = {
            "follow": p_follow_eff,
            "reverse": p_rev_eff,
            "safe": p_safe_eff,
        }
        dec_ts = data.prices.index[-1] if not data.prices.empty else None
        self.context.trace.record_safety(
            decision_time=dec_ts,
            component="SignedTrustSafetyWrapper",
            follow_weight=p_follow_eff,
            reverse_weight=p_rev_eff,
            safe_weight=p_safe_eff,
            collateral_trust=self._collateral_trust,
            circuit_breaker_triggered=False,
        )
        return OptimizationResult(
            weights=pd.Series(w_blend, index=assets, name="weights"),
            status="OPTIMAL_SIGNED_TRUST",
            name="SignedTrustSafetyWrapper",
            metadata={
                "sleeve_weights": dict(self.last_sleeve_weights_),
                "collateral_trust": self._collateral_trust,
                "raw_fixed_share_alpha": [float(x) for x in alpha],
            },
        )


__all__ = [
    "DrawdownCircuitBreakerAllocator",
    "InverseVolSafeAllocator",
    "ReverseFn",
    "SignedTrustSafetyWrapper",
]
