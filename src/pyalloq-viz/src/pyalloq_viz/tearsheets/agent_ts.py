"""Agentic Portfolio Observability Tear Sheet (Phase 1–3 Telemetry + TradeLens)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pyalloq_core.results import BacktestResult
from pyalloq_core.telemetry import AgentTrace

from pyalloq_viz.agentic import (
    plot_agent_audit_burn,
    plot_debate_jsd_convergence,
    plot_regime_posterior_timeline,
    plot_safety_interventions,
    plot_tradelens_capacity,
)
from pyalloq_viz.tearsheets.base import BaseTearSheet
from pyalloq_viz.themes import ThemeName, apply_plotly_theme


class AgentTearSheet(BaseTearSheet):
    """Interactive observability dashboard for agentic PyAlloq pipelines.

    Renders up to five panels when present in ``AgentTrace`` / ``BacktestResult.metadata``:
      1. Debate JSD Convergence & Sycophancy Collapse Timeline
      2. Tempered Bayesian LLM Regime Posteriors & Belief-at-Risk
      3. Signed-Trust Sleeve Weights & Drawdown Circuit-Breaker Log
      4. TradeLens Net-of-LLM AUM Capacity & Return Attribution
      5. Operational Audit: Cumulative Cost, Tokens & Fallbacks
    """

    title = "Agentic Portfolio Observability Tear Sheet"
    subtitle = (
        "Debate JSD Convergence, Regime Posteriors, Safety Interventions, "
        "TradeLens Capacity & Operational Audit Burn"
    )

    def __init__(
        self,
        backtest_result: BacktestResult | None = None,
        *,
        agent_trace: AgentTrace | None = None,
        tradelens_table: pd.DataFrame | None = None,
        tradelens_decomposition: Mapping[str, Any] | None = None,
        sycophancy_floor: float = 0.05,
    ) -> None:
        self.backtest_result = backtest_result
        meta = backtest_result.metadata if backtest_result is not None else {}

        resolved_trace = agent_trace
        if resolved_trace is None and isinstance(meta.get("agent_trace"), AgentTrace):
            resolved_trace = meta["agent_trace"]
        self.agent_trace: AgentTrace = resolved_trace or AgentTrace()

        resolved_tl = tradelens_table
        if resolved_tl is None and isinstance(
            meta.get("tradelens_table"), pd.DataFrame
        ):
            resolved_tl = meta["tradelens_table"]
        self.tradelens_table = resolved_tl

        resolved_dec = tradelens_decomposition
        if resolved_dec is None and isinstance(
            meta.get("tradelens_decomposition"), Mapping
        ):
            resolved_dec = meta["tradelens_decomposition"]
        self.tradelens_decomposition = resolved_dec
        self.sycophancy_floor = float(sycophancy_floor)

    def get_kpis(self) -> dict[str, str]:
        """Return headline scalar KPIs for the HTML report card header."""
        summ = self.agent_trace.summary()
        kpis: dict[str, str] = {
            "Mean Final JSD": f"{summ['mean_final_jsd']:.4f}",
            "Sycophancy Rate": f"{summ['sycophancy_rate']:.1%}",
            "Safety Interventions": str(summ["n_safety_records"]),
            "Circuit Breaker Trips": str(summ["n_circuit_breaker_trips"]),
            "Cache Hit Rate": f"{summ['cache_hit_rate']:.1%}",
            "Total LLM Cost": f"${summ['total_cost_usd']:.4f}",
        }
        if self.tradelens_table is not None and not self.tradelens_table.empty:
            row = self.tradelens_table.iloc[min(1, len(self.tradelens_table) - 1)]
            label = str(
                row["aum_label"]
                if "aum_label" in self.tradelens_table.columns
                else f"${float(row.get('aum_usd', 1e7)) / 1e6:.0f}M"
            )
            if "net_llm_sharpe" in self.tradelens_table.columns:
                kpis[f"Net Sharpe @ {label}"] = f"{float(row['net_llm_sharpe']):.2f}"
            elif "net_return" in self.tradelens_table.columns:
                kpis[f"Net Return @ {label}"] = f"{float(row['net_return']):.2%}"
        return kpis

    def get_component_figures(
        self, theme: ThemeName | str = "alloq_dark"
    ) -> list[go.Figure]:
        """Return individual populated Plotly figures for active telemetry panels."""
        figs: list[go.Figure] = []
        if self.agent_trace.debate_entries:
            figs.append(
                plot_debate_jsd_convergence(
                    self.agent_trace,
                    sycophancy_floor=self.sycophancy_floor,
                    theme=theme,
                )
            )
        if self.agent_trace.regime_entries:
            figs.append(plot_regime_posterior_timeline(self.agent_trace, theme=theme))
        if self.agent_trace.safety_entries:
            figs.append(plot_safety_interventions(self.agent_trace, theme=theme))
        if (
            self.tradelens_table is not None and not self.tradelens_table.empty
        ) or self.tradelens_decomposition:
            figs.append(
                plot_tradelens_capacity(
                    self.tradelens_table,
                    decomposition=self.tradelens_decomposition,
                    theme=theme,
                )
            )
        if self.agent_trace.audit_entries or not figs:
            figs.append(plot_agent_audit_burn(self.agent_trace, theme=theme))
        return figs

    def to_figure(self, theme: ThemeName | str = "alloq_dark") -> go.Figure:
        """Assemble active panels into a single unified multi-subplot Plotly figure."""
        panels: list[tuple[str, go.Figure]] = []
        if self.agent_trace.debate_entries:
            panels.append(
                (
                    "1. Debate JSD Convergence",
                    plot_debate_jsd_convergence(
                        self.agent_trace,
                        sycophancy_floor=self.sycophancy_floor,
                        theme=theme,
                    ),
                )
            )
        if self.agent_trace.regime_entries:
            panels.append(
                (
                    "2. Regime Posteriors & Belief-at-Risk",
                    plot_regime_posterior_timeline(self.agent_trace, theme=theme),
                )
            )
        if self.agent_trace.safety_entries:
            panels.append(
                (
                    "3. Signed-Trust & Safety Interventions",
                    plot_safety_interventions(self.agent_trace, theme=theme),
                )
            )
        if (
            self.tradelens_table is not None and not self.tradelens_table.empty
        ) or self.tradelens_decomposition:
            panels.append(
                (
                    "4. TradeLens AUM Capacity & Return Attribution",
                    plot_tradelens_capacity(
                        self.tradelens_table,
                        decomposition=self.tradelens_decomposition,
                        theme=theme,
                    ),
                )
            )
        if self.agent_trace.audit_entries or not panels:
            panels.append(
                (
                    "5. Audit Burn, Cache Hits & Fallbacks",
                    plot_agent_audit_burn(self.agent_trace, theme=theme),
                )
            )

        n_panels = len(panels)
        cols = 2 if n_panels > 1 else 1
        rows = (n_panels + cols - 1) // cols
        titles = [p[0] for p in panels] + [""] * (rows * cols - n_panels)

        combined = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=tuple(titles),
            vertical_spacing=0.14 if rows > 1 else 0.1,
            horizontal_spacing=0.08,
        )
        for idx, (_label, fig) in enumerate(panels):
            r = idx // cols + 1
            c = idx % cols + 1
            for trace in fig.data:
                if getattr(trace, "yaxis", "y") in ("y", "y1", None):
                    combined.add_trace(trace, row=r, col=c)

        kpis = self.get_kpis()
        kpi_summary = " | ".join(f"{k}: {v}" for k, v in list(kpis.items())[:5])
        apply_plotly_theme(
            combined,
            theme=theme,
            title=self.title,
            subtitle=kpi_summary,
            height=max(460, 380 * rows),
        )
        return combined


__all__ = ["AgentTearSheet"]
