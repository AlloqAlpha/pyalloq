"""Cost estimation, TradeLens profit/cost decomposition, and CBS gating diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.results import BacktestResult

from pyalloq_agents.config import PricingTable
from pyalloq_agents.evaluation.ledger import AuditLedger


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """Pre-flight estimate of LLM call volume, tokens, and USD spend."""

    calls: int
    input_tokens: int
    output_tokens: int
    usd_low: float | None
    usd_high: float | None
    pricing_known: bool
    component: str = ""
    notes: str = ""


def build_cost_estimate(
    *,
    calls: int,
    avg_input_tokens: int,
    avg_output_tokens: int,
    model_ids: Sequence[str],
    pricing: PricingTable | None = None,
    component: str = "",
    notes: str = "",
) -> CostEstimate:
    """Build a :class:`CostEstimate` from estimated call and per-call token counts."""
    tbl = pricing or PricingTable()
    tot_in = max(0, int(calls)) * max(0, int(avg_input_tokens))
    tot_out = max(0, int(calls)) * max(0, int(avg_output_tokens))

    usd_vals: list[float] = []
    for mid in model_ids:
        val = tbl.estimate_usd(mid, tot_in, tot_out)
        if val is not None:
            usd_vals.append(val)

    if not usd_vals:
        return CostEstimate(
            calls=max(0, int(calls)),
            input_tokens=tot_in,
            output_tokens=tot_out,
            usd_low=None,
            usd_high=None,
            pricing_known=False,
            component=component,
            notes=notes,
        )
    mean_usd = float(np.mean(usd_vals))
    return CostEstimate(
        calls=max(0, int(calls)),
        input_tokens=tot_in,
        output_tokens=tot_out,
        usd_low=round(0.75 * mean_usd, 6),
        usd_high=round(1.35 * mean_usd, 6),
        pricing_known=True,
        component=component,
        notes=notes,
    )


@dataclass(frozen=True, slots=True)
class TradeLensReport:
    """Full 3-part profit + 4-part cost attribution across AUM tiers."""

    p_sys_return: float
    p_asset_return: float
    p_timing_return: float
    gross_total_return: float
    aum_tier_table: pd.DataFrame


class TradeLensCostAccountant:
    """TradeLens attribution & intelligence-cost breakeven analyzer (Duan et al., 2026).

    Decomposes cumulative return into:
        ``P_total = P_sys (Market) + P_asset (Initial Selection) + P_timing (Agentic Intervention)``
    and attributes total dollar/bps costs across:
        ``C_total = C_llm + C_trd + C_inf + C_sto``
    across multiple simulated AUM tiers (default ``$100K, $1M, $10M, $100M``).
    """

    DEFAULT_AUM_TIERS: tuple[float, ...] = (
        100_000.0,
        1_000_000.0,
        10_000_000.0,
        100_000_000.0,
    )

    def __init__(
        self,
        aum_tiers: Sequence[float] = DEFAULT_AUM_TIERS,
        *,
        infra_cost_per_rebalance_usd: float = 0.05,
        storage_cost_total_usd: float = 0.02,
    ) -> None:
        self.aum_tiers = tuple(float(a) for a in aum_tiers if a > 0.0)
        self.infra_cost_per_rebalance_usd = float(
            max(0.0, infra_cost_per_rebalance_usd)
        )
        self.storage_cost_total_usd = float(max(0.0, storage_cost_total_usd))

    @staticmethod
    def _cumulative_return(returns: pd.Series) -> float:
        clean = returns.dropna().to_numpy(dtype=np.float64)
        if len(clean) == 0:
            return 0.0
        return float(np.prod(1.0 + clean) - 1.0)

    def evaluate(
        self,
        *,
        agent_result: BacktestResult,
        market_returns: pd.Series,
        base_selection_result: BacktestResult | None = None,
        ledger: AuditLedger | None = None,
        n_rebalances: int | None = None,
        llm_cost_usd_override: float | None = None,
    ) -> TradeLensReport:
        """Compute 3-part profit decomposition and 4-part cost table across AUM tiers."""
        dyn_gross = (
            agent_result.gross_returns
            if agent_result.gross_returns is not None
            else agent_result.returns
        )
        idx = dyn_gross.dropna().index
        mkt_aligned = market_returns.reindex(idx).fillna(0.0)
        p_sys = self._cumulative_return(mkt_aligned)

        if base_selection_result is not None:
            base_gross = (
                base_selection_result.gross_returns
                if base_selection_result.gross_returns is not None
                else base_selection_result.returns
            )
            base_ret = self._cumulative_return(base_gross.reindex(idx).fillna(0.0))
        else:
            base_ret = p_sys

        dyn_ret = self._cumulative_return(dyn_gross)
        p_asset = base_ret - p_sys
        p_timing = dyn_ret - base_ret

        # Trading cost fraction over the backtest
        trd_pct = (
            float(agent_result.costs.reindex(idx).fillna(0.0).sum())
            if agent_result.costs is not None
            else max(0.0, dyn_ret - self._cumulative_return(agent_result.returns))
        )

        # LLM token spend from AuditLedger (or override)
        if llm_cost_usd_override is not None:
            c_llm_usd = float(max(0.0, llm_cost_usd_override))
        elif ledger is not None:
            c_llm_usd = float(ledger.total_usage().get("cost_usd", 0.0))
        else:
            c_llm_usd = 0.0

        eff_reb = (
            int(n_rebalances)
            if n_rebalances is not None
            else max(
                1,
                int((agent_result.turnover.fillna(0.0) > 1e-8).sum())
                if agent_result.turnover is not None
                else 1,
            )
        )
        c_inf_usd = eff_reb * self.infra_cost_per_rebalance_usd
        c_sto_usd = self.storage_cost_total_usd

        rows: list[dict[str, Any]] = []
        for aum in self.aum_tiers:
            gross_usd = aum * dyn_ret
            c_trd_usd = aum * trd_pct
            total_cost_usd = c_llm_usd + c_trd_usd + c_inf_usd + c_sto_usd
            net_usd = gross_usd - total_cost_usd
            net_return = net_usd / aum
            llm_drag_bps = (c_llm_usd / aum) * 10_000.0
            rows.append(
                {
                    "aum_usd": aum,
                    "p_sys_usd": aum * p_sys,
                    "p_asset_usd": aum * p_asset,
                    "p_timing_usd": aum * p_timing,
                    "gross_pnl_usd": gross_usd,
                    "c_llm_usd": c_llm_usd,
                    "c_trd_usd": c_trd_usd,
                    "c_inf_usd": c_inf_usd,
                    "c_sto_usd": c_sto_usd,
                    "total_cost_usd": total_cost_usd,
                    "net_pnl_usd": net_usd,
                    "net_return": net_return,
                    "llm_drag_bps": llm_drag_bps,
                    "economically_viable": net_usd > (aum * p_sys),
                }
            )

        return TradeLensReport(
            p_sys_return=p_sys,
            p_asset_return=p_asset,
            p_timing_return=p_timing,
            gross_total_return=dyn_ret,
            aum_tier_table=pd.DataFrame(rows),
        )


@dataclass(frozen=True, slots=True)
class CBSDiagnostic:
    """Coordination Breakeven Spread (CBS) evaluation (Nguyen & Pham, 2026)."""

    expected_alpha_improvement_bps: float
    cbs_half_spread_bps: float
    observed_half_spread_bps: float
    coordination_worthwhile: bool
    recommendation: str


class CBSThresholdEvaluator:
    """Evaluates whether multi-agent coordination clears the half-spread bar.

    Implements ``CBS(d) = Delta_p(d) / 2``; multi-agent coordination is
    economically justified only when the instrument half-spread ``s < CBS(d)``.
    """

    def evaluate(
        self,
        *,
        expected_improvement_bps: float,
        half_spread_bps: float,
    ) -> CBSDiagnostic:
        """Compare Coordination Breakeven Spread against observed half-spread."""
        cbs = 0.5 * float(expected_improvement_bps)
        worthwhile = float(half_spread_bps) < cbs
        rec = (
            "Invoke multi-agent coordination (half-spread below CBS)."
            if worthwhile
            else "Revert to single agent or pure quantitative solver (half-spread >= CBS)."
        )
        return CBSDiagnostic(
            expected_alpha_improvement_bps=float(expected_improvement_bps),
            cbs_half_spread_bps=cbs,
            observed_half_spread_bps=float(half_spread_bps),
            coordination_worthwhile=worthwhile,
            recommendation=rec,
        )


__all__ = [
    "CBSDiagnostic",
    "CBSThresholdEvaluator",
    "CostEstimate",
    "TradeLensCostAccountant",
    "TradeLensReport",
    "build_cost_estimate",
]
