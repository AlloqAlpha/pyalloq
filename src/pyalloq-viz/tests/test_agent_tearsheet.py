"""Unit tests for pyalloq_viz agentic observability plots & AgentTearSheet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from pyalloq_core.results import BacktestResult
from pyalloq_core.telemetry import AgentTrace
from pyalloq_viz import (
    AgentTearSheet,
    plot_agent_audit_burn,
    plot_debate_jsd_convergence,
    plot_regime_posterior_timeline,
    plot_safety_interventions,
    plot_tradelens_capacity,
)


def _sample_trace() -> AgentTrace:
    tr = AgentTrace()
    for idx, day in enumerate(["2024-05-31", "2024-06-28", "2024-07-31"]):
        ts = pd.Timestamp(day, tz="UTC")
        tr.record_debate(
            decision_time=ts,
            initial_jsd=0.14 - 0.01 * idx,
            final_jsd=0.06 - 0.02 * idx,
            round_jsds=(0.14, 0.06),
            rounds_run=1,
            sycophancy_collapsed=(idx == 2),
        )
        tr.record_regime(
            decision_time=ts,
            regime_probs=(0.6 - 0.1 * idx, 0.25, 0.15 + 0.1 * idx),
            prior_probs=(0.5, 0.3, 0.2),
            belief_at_risk=0.04 * (idx + 1),
            tempering_eta=0.5,
            hard_state=0 if idx < 2 else 2,
        )
        tr.record_safety(
            decision_time=ts,
            component="SignedTrustSafetyWrapper",
            follow_weight=0.7 - 0.2 * idx,
            reverse_weight=0.05,
            safe_weight=0.25 + 0.2 * idx,
            collateral_trust=0.95 - 0.1 * idx,
            circuit_breaker_triggered=(idx == 2),
            reasons=("trailing_drawdown",) if idx == 2 else (),
        )
        tr.record_audit(
            decision_time=ts,
            component="Debate",
            input_tokens=400,
            output_tokens=120,
            cost_usd=0.015,
            cache_hit=(idx == 1),
            fallback_reason="none" if idx < 2 else "sycophancy_collapse",
        )
    return tr


def test_agent_tearsheet_full_and_html_export(tmp_path: Path) -> None:
    trace = _sample_trace()
    tl_table = pd.DataFrame(
        {
            "aum_label": ["$1M", "$10M", "$50M", "$250M"],
            "aum_usd": [1e6, 1e7, 5e7, 2.5e8],
            "net_llm_sharpe": [0.85, 1.12, 1.18, 1.19],
            "llm_drag_bps": [4.5, 0.45, 0.09, 0.018],
        }
    )
    decomp = {
        "p_sys_return": 0.06,
        "p_asset_return": 0.03,
        "p_timing_return": 0.01,
        "gross_total_return": 0.10,
    }
    dates = pd.bdate_range("2024-05-01", periods=10)
    bt_res = BacktestResult(
        name="AgentStrat",
        returns=pd.Series(0.001, index=dates),
        weights=pd.DataFrame({"A": 0.5, "B": 0.5}, index=dates),
        tear_sheet=pd.DataFrame({"Value": [1.1]}, index=["sharpe_ratio"]),
        metadata={
            "agent_trace": trace,
            "tradelens_table": tl_table,
            "tradelens_decomposition": decomp,
        },
    )

    # Individual plotters return valid Plotly figures in both dark & light themes
    assert isinstance(plot_debate_jsd_convergence(trace), go.Figure)
    assert isinstance(
        plot_regime_posterior_timeline(bt_res, theme="alloq_light"), go.Figure
    )
    assert isinstance(plot_safety_interventions(trace), go.Figure)
    assert isinstance(
        plot_tradelens_capacity(tl_table, decomposition=decomp), go.Figure
    )
    assert isinstance(plot_agent_audit_burn(trace), go.Figure)

    sheet = AgentTearSheet(bt_res)
    kpis = sheet.get_kpis()
    assert "Mean Final JSD" in kpis
    assert "Net Sharpe @ $10M" in kpis
    figs = sheet.get_component_figures()
    assert len(figs) == 5
    combined = sheet.to_figure()
    assert isinstance(combined, go.Figure)

    html_out = tmp_path / "agent_tearsheet.html"
    sheet.to_html(html_out)
    assert html_out.exists() and html_out.stat().st_size > 1000


def test_agent_tearsheet_empty_graceful_fallback() -> None:
    empty_sheet = AgentTearSheet()
    assert isinstance(empty_sheet.to_figure(theme="alloq_light"), go.Figure)
    assert len(empty_sheet.get_component_figures()) == 1
