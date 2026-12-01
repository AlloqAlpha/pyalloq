"""Agentic portfolio observability plotters (JSD debate, regimes, safety, TradeLens & audit)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pyalloq_core.results import BacktestResult
from pyalloq_core.telemetry import AgentTrace

from pyalloq_viz.themes import ThemeName, apply_plotly_theme, get_theme, hex_to_rgba


def _resolve_trace(source: AgentTrace | BacktestResult | None) -> AgentTrace:
    if isinstance(source, AgentTrace):
        return source
    if isinstance(source, BacktestResult):
        tr = source.metadata.get("agent_trace")
        if isinstance(tr, AgentTrace):
            return tr
    return AgentTrace()


def plot_debate_jsd_convergence(
    trace_or_result: AgentTrace | BacktestResult,
    *,
    sycophancy_floor: float = 0.05,
    theme: ThemeName | str = "alloq_dark",
    title: str = "Debate JSD Convergence & Sycophancy Collapse Timeline",
) -> go.Figure:
    """Plot initial vs. final Jensen-Shannon Divergence and collapse events per rebalance."""
    palette = get_theme(theme)
    trace = _resolve_trace(trace_or_result)
    df = trace.to_debate_df()

    fig = go.Figure()
    if df.empty:
        fig.add_annotation(
            text="No bounded debate events recorded.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        apply_plotly_theme(fig, theme=theme, title=title, height=380)
        return fig

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["initial_jsd"],
            name="Initial JSD (Round 0)",
            mode="lines+markers",
            line={"color": palette.cyan, "width": 2, "dash": "dot"},
            marker={"size": 6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["final_jsd"],
            name="Final JSD",
            mode="lines+markers",
            line={"color": palette.emerald, "width": 2.5},
            marker={"size": 7},
        )
    )

    collapsed = df[df["sycophancy_collapsed"]]
    if not collapsed.empty:
        fig.add_trace(
            go.Scatter(
                x=collapsed.index,
                y=collapsed["final_jsd"],
                name="Sycophancy Collapse Triggered",
                mode="markers",
                marker={
                    "color": palette.crimson,
                    "size": 11,
                    "symbol": "triangle-down",
                },
            )
        )

    fig.add_hline(
        y=sycophancy_floor,
        line_dash="dash",
        line_color=palette.amber,
        annotation_text=f"Floor ({sycophancy_floor:.3f})",
    )
    apply_plotly_theme(
        fig,
        theme=theme,
        title=title,
        subtitle="Multi-Agent Specialist Diversity vs. Consensus Collapse",
        height=400,
    )
    fig.update_yaxes(title_text="Jensen-Shannon Divergence")
    return fig


def plot_regime_posterior_timeline(
    trace_or_result: AgentTrace | BacktestResult,
    *,
    theme: ThemeName | str = "alloq_dark",
    title: str = "Tempered Bayesian LLM Regime Posteriors & Belief-at-Risk",
) -> go.Figure:
    """Plot regime probability trajectories alongside epistemic Belief-at-Risk."""
    palette = get_theme(theme)
    trace = _resolve_trace(trace_or_result)
    df = trace.to_regime_df()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.add_annotation(
            text="No Bayesian LLM regime observations recorded.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        apply_plotly_theme(fig, theme=theme, title=title, height=380)
        return fig

    reg_cols = [c for c in df.columns if c.startswith("regime_")]
    colors = (
        palette.emerald,
        palette.amber,
        palette.crimson,
        palette.violet,
        palette.cyan,
    )
    for idx, col in enumerate(reg_cols):
        color = colors[idx % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=col.replace("_", " ").title(),
                mode="lines",
                stackgroup="regimes",
                line={"color": color, "width": 1.5},
                fillcolor=hex_to_rgba(color, 0.35),
            ),
            secondary_y=False,
        )

    if "belief_at_risk" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["belief_at_risk"],
                name="Belief-at-Risk",
                mode="lines+markers",
                line={"color": palette.violet, "width": 2, "dash": "dot"},
                marker={"size": 5},
            ),
            secondary_y=True,
        )

    apply_plotly_theme(
        fig,
        theme=theme,
        title=title,
        subtitle="Posterior Allocation across Latent Regimes vs. Epistemic Divergence",
        height=400,
    )
    fig.update_yaxes(
        title_text="Regime Probability", range=[0.0, 1.05], secondary_y=False
    )
    fig.update_yaxes(title_text="Belief-at-Risk", secondary_y=True)
    return fig


def plot_safety_interventions(
    trace_or_result: AgentTrace | BacktestResult,
    *,
    theme: ThemeName | str = "alloq_dark",
    title: str = "Signed-Trust Sleeve Allocation & Safety Intervention Log",
) -> go.Figure:
    """Plot Follow/Reverse/Safe sleeve weights, collateral trust & circuit-breaker trips."""
    palette = get_theme(theme)
    trace = _resolve_trace(trace_or_result)
    df = trace.to_safety_df()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.add_annotation(
            text="No Signed-Trust or Circuit-Breaker interventions recorded.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        apply_plotly_theme(fig, theme=theme, title=title, height=380)
        return fig

    for col, label, color in (
        ("follow_weight", "Follow Sleeve", palette.emerald),
        ("safe_weight", "Safe Anchor Sleeve", palette.amber),
        ("reverse_weight", "Reverse Sleeve", palette.violet),
    ):
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col],
                    name=label,
                    mode="lines",
                    stackgroup="sleeves",
                    line={"color": color, "width": 1.5},
                    fillcolor=hex_to_rgba(color, 0.35),
                ),
                secondary_y=False,
            )

    if "collateral_trust" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["collateral_trust"],
                name="Collateral Trust",
                mode="lines",
                line={"color": palette.cyan, "width": 2, "dash": "dash"},
            ),
            secondary_y=True,
        )

    trips = df[df["circuit_breaker_triggered"]]
    if not trips.empty:
        fig.add_trace(
            go.Scatter(
                x=trips.index,
                y=np.ones(len(trips)) * 0.98,
                name="Circuit Breaker Trip",
                mode="markers",
                marker={"color": palette.crimson, "size": 12, "symbol": "x"},
                text=trips["reasons"],
            ),
            secondary_y=False,
        )

    apply_plotly_theme(
        fig,
        theme=theme,
        title=title,
        subtitle="Non-Bypassable External Risk Overrides & Evidence-Gated Safe De-Risking",
        height=400,
    )
    fig.update_yaxes(title_text="Sleeve Weight", range=[0.0, 1.05], secondary_y=False)
    fig.update_yaxes(title_text="Collateral Trust", range=[0.0, 1.05], secondary_y=True)
    return fig


def plot_tradelens_capacity(
    tradelens_table: pd.DataFrame | None,
    *,
    decomposition: Mapping[str, Any] | None = None,
    theme: ThemeName | str = "alloq_dark",
    title: str = "TradeLens AUM Capacity Curve & Return Decomposition",
) -> go.Figure:
    """Plot Net-of-LLM Sharpe / drag across AUM tiers alongside systemic/asset/timing waterfall."""
    palette = get_theme(theme)
    has_table = tradelens_table is not None and not tradelens_table.empty
    has_decomp = decomposition is not None and len(decomposition) > 0

    fig = make_subplots(
        rows=1,
        cols=2 if (has_table and has_decomp) else 1,
        subplot_titles=(
            ("1. Net-of-LLM AUM Capacity", "2. Gross Return Decomposition")
            if (has_table and has_decomp)
            else ("1. TradeLens Capacity",)
        ),
        horizontal_spacing=0.12,
    )
    if not has_table and not has_decomp:
        fig.add_annotation(
            text="No TradeLens AUM table or decomposition available.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        apply_plotly_theme(fig, theme=theme, title=title, height=380)
        return fig

    if has_table and tradelens_table is not None:
        x_labels = (
            tradelens_table["aum_label"]
            if "aum_label" in tradelens_table.columns
            else [f"${v / 1e6:.0f}M" for v in tradelens_table["aum_usd"]]
        )
        if "net_llm_sharpe" in tradelens_table.columns:
            fig.add_trace(
                go.Bar(
                    x=x_labels,
                    y=tradelens_table["net_llm_sharpe"],
                    name="Net-of-LLM Sharpe",
                    marker_color=palette.teal,
                ),
                row=1,
                col=1,
            )
        elif "net_return" in tradelens_table.columns:
            fig.add_trace(
                go.Bar(
                    x=x_labels,
                    y=tradelens_table["net_return"] * 100.0,
                    name="Net-of-LLM Return (%)",
                    marker_color=palette.teal,
                ),
                row=1,
                col=1,
            )
        if "llm_drag_bps" in tradelens_table.columns:
            fig.add_trace(
                go.Scatter(
                    x=x_labels,
                    y=tradelens_table["llm_drag_bps"],
                    name="LLM Cost Drag (bps)",
                    mode="lines+markers",
                    line={"color": palette.coral, "width": 2.5},
                ),
                row=1,
                col=1,
            )

    if has_decomp and decomposition is not None:
        target_col = 2 if has_table else 1
        labels = [
            "Systemic (p_sys)",
            "Selection (p_asset)",
            "Timing (p_timing)",
            "Gross Total",
        ]
        vals = [
            float(decomposition.get("p_sys_return", 0.0)) * 100.0,
            float(decomposition.get("p_asset_return", 0.0)) * 100.0,
            float(decomposition.get("p_timing_return", 0.0)) * 100.0,
            float(decomposition.get("gross_total_return", 0.0)) * 100.0,
        ]
        bar_colors = [palette.cyan, palette.emerald, palette.violet, palette.slate]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=vals,
                name="Return Attribution (%)",
                marker_color=bar_colors,
            ),
            row=1,
            col=target_col,
        )

    apply_plotly_theme(
        fig,
        theme=theme,
        title=title,
        subtitle="Dollar-Scaled API Inference Friction vs. Gross Alpha Breakdown",
        height=400,
    )
    return fig


def plot_agent_audit_burn(
    trace_or_result: AgentTrace | BacktestResult,
    *,
    theme: ThemeName | str = "alloq_dark",
    title: str = "Agent Operational Audit: Cumulative Cost, Cache Hits & Fallbacks",
) -> go.Figure:
    """Plot cumulative API USD spend, token counts, and fallback/injection event markers."""
    palette = get_theme(theme)
    trace = _resolve_trace(trace_or_result)
    df = trace.to_audit_df()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.add_annotation(
            text="No model audit events recorded.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        apply_plotly_theme(fig, theme=theme, title=title, height=380)
        return fig

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["cumulative_cost_usd"],
            name="Cumulative USD Spend",
            mode="lines",
            line={"color": palette.emerald, "width": 2.5},
            fill="tozeroy",
            fillcolor=hex_to_rgba(palette.emerald, 0.2),
        ),
        secondary_y=False,
    )

    total_tokens = df["input_tokens"] + df["output_tokens"]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=total_tokens,
            name="Call Tokens (In + Out)",
            marker_color=hex_to_rgba(palette.indigo, 0.55),
        ),
        secondary_y=True,
    )

    fallbacks = df[df["fallback_reason"] != "none"]
    if not fallbacks.empty:
        fig.add_trace(
            go.Scatter(
                x=fallbacks.index,
                y=fallbacks["cumulative_cost_usd"],
                name="Fallback Triggered",
                mode="markers",
                marker={"color": palette.crimson, "size": 10, "symbol": "diamond"},
                text=fallbacks["fallback_reason"],
            ),
            secondary_y=False,
        )

    apply_plotly_theme(
        fig,
        theme=theme,
        title=title,
        subtitle="Token Volume, USD Spend, Replay Cache Reuse & Resilience Fallbacks",
        height=400,
    )
    fig.update_yaxes(title_text="Cumulative Spend (USD)", secondary_y=False)
    fig.update_yaxes(title_text="Tokens per Call", secondary_y=True)
    return fig


__all__ = [
    "plot_agent_audit_burn",
    "plot_debate_jsd_convergence",
    "plot_regime_posterior_timeline",
    "plot_safety_interventions",
    "plot_tradelens_capacity",
]
