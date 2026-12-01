"""Deterministic, auditable state-action regime controller (Mantshimuli & Mwamba, 2026)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator, BaseRegimeDetector
from pyalloq_core.results import OptimizationResult, RegimeState

from pyalloq_agents.schemas.ips import IPSComputabilityValidator, IPSConstraintSchema


@dataclass(frozen=True, slots=True)
class StateActionPolicy:
    """Auditable threshold table governing solver switching & constraint elasticity."""

    stress_regime_threshold: float = 0.45
    belief_at_risk_throttle: float = 0.15
    stress_max_asset_weight: float = 0.25
    stress_min_cash_buffer: float = 0.10
    stress_max_volatility: float = 0.20


class RegimeStateActionController(BaseAllocator):
    """Deterministic state-action controller adapting solvers & IPS bounds to regimes.

    Implements Mantshimuli & Muteba Mwamba (*IJDSA* Mar 2026) and Dixon's
    Belief-at-Risk active-risk throttling: no LLM generates weights or overrides
    constraints; the controller maps ``(RegimeState, belief_at_risk)`` through
    transparent Python rules onto deterministic solvers and IPS projection.
    """

    def __init__(
        self,
        *,
        regime_detector: BaseRegimeDetector,
        calm_allocator: BaseAllocator,
        stress_allocator: BaseAllocator,
        base_ips: IPSConstraintSchema | None = None,
        policy: StateActionPolicy | None = None,
        tickers: list[str] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        self.regime_detector = regime_detector
        self.calm_allocator = calm_allocator
        self.stress_allocator = stress_allocator
        self.base_ips = base_ips or IPSConstraintSchema()
        self.policy = policy or StateActionPolicy()
        self.last_action_trace_: dict[str, Any] = {}

    def reset(self) -> None:
        """Reset transient controller trace and child resettable components."""
        self.last_action_trace_ = {}
        if hasattr(self.regime_detector, "reset"):
            self.regime_detector.reset()

    def _select_and_tighten(
        self, state: RegimeState
    ) -> tuple[BaseAllocator, IPSConstraintSchema, str, float, float]:
        probs = state.current_probs
        stress_prob = float(probs.iloc[-1]) if not probs.empty else 0.0
        bar = float(state.metadata.get("belief_at_risk", 0.0))

        is_stress = (stress_prob >= self.policy.stress_regime_threshold) or (
            bar >= self.policy.belief_at_risk_throttle
        )
        if is_stress:
            active_ips = IPSConstraintSchema(
                min_annual_volatility=self.base_ips.min_annual_volatility,
                max_annual_volatility=min(
                    self.base_ips.max_annual_volatility or 2.0,
                    self.policy.stress_max_volatility,
                ),
                max_tracking_error=self.base_ips.max_tracking_error,
                min_asset_weight=self.base_ips.min_asset_weight,
                max_asset_weight=min(
                    self.base_ips.max_asset_weight,
                    self.policy.stress_max_asset_weight,
                ),
                max_turnover=self.base_ips.max_turnover,
                max_gross_leverage=self.base_ips.max_gross_leverage,
                min_cash_buffer=max(
                    self.base_ips.min_cash_buffer,
                    self.policy.stress_min_cash_buffer,
                ),
                restricted_assets=self.base_ips.restricted_assets,
                rationale="RegimeStateActionController_StressTightened",
            )
            return self.stress_allocator, active_ips, "stress", stress_prob, bar
        return self.calm_allocator, self.base_ips, "calm", stress_prob, bar

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        """Route to ``calm_allocator`` or ``stress_allocator`` and project IPS bounds."""
        if cov_matrix is None:
            _, cov_matrix = self._prepare_inputs(
                data.prices, expected_returns=expected_returns
            )

        regime_state = self.regime_detector.detect(data, refit=True)
        chosen, ips_schema, mode_label, stress_prob, bar = self._select_and_tighten(
            regime_state
        )

        res = chosen.allocate(
            data,
            cov_matrix=cov_matrix,
            expected_returns=expected_returns,
            **kwargs,
        )
        prev_w = kwargs.get("current_weights")
        validator = IPSComputabilityValidator(ips_schema)
        projected = validator.project(
            res.weights,
            cov_matrix,
            prev_weights=prev_w if isinstance(prev_w, pd.Series) else None,
        )
        val_report = validator.validate(
            projected,
            cov_matrix,
            prev_weights=prev_w if isinstance(prev_w, pd.Series) else None,
        )

        trace = {
            "controller_mode": mode_label,
            "chosen_allocator": chosen.__class__.__name__,
            "stress_regime_prob": stress_prob,
            "belief_at_risk": bar,
            "ips_max_asset_weight": ips_schema.max_asset_weight,
            "ips_min_cash_buffer": ips_schema.min_cash_buffer,
            "ips_valid": val_report.is_valid,
            "portfolio_volatility": val_report.portfolio_volatility,
        }
        self.last_action_trace_ = trace
        meta = dict(res.metadata)
        meta["state_action_controller"] = trace
        return OptimizationResult(
            weights=projected,
            status=f"CONTROLLER_{mode_label.upper()}",
            name=f"RegimeStateActionController({chosen.__class__.__name__})",
            expected_return=res.expected_return,
            volatility=val_report.portfolio_volatility,
            sharpe_ratio=res.sharpe_ratio,
            metadata=meta,
        )


__all__ = ["RegimeStateActionController", "StateActionPolicy"]
