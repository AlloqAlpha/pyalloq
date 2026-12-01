"""End-to-end integration test for pyalloq.build_unified_arena across paradigms."""

from __future__ import annotations

import pytest
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter
from pyalloq_viz import AgentTearSheet, ComparisonTearSheet

from pyalloq import build_unified_arena

pytestmark = pytest.mark.integration


def test_unified_arena_head_to_head_classical_mpc_rl_and_agents() -> None:
    bundle = build_golden_corpus(n_days=210)
    data = bundle.market_data

    arena = build_unified_arena(
        data,
        corpus=bundle.corpus,
        splitter=RollingWindowSplitter(lookback_window=90),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        include_classical=True,
        include_mpc=True,
        include_dl=False,
        include_rl=True,
        include_agents=True,
        run_cscv_pbo=True,
        run_cpcv=False,
    )
    result = arena.run(data)

    expected = {
        "EqualWeight",
        "Markowitz_LW",
        "HRP",
        "MultiPeriod_MPC",
        "LLM_BlackLitterman",
        "Debate_BlackLitterman",
    }
    assert expected.issubset(set(result.leaderboard.index))
    assert result.n_trials == len(result.leaderboard)
    assert "LLM_BlackLitterman" in result.agent_diagnostics
    assert "Debate_BlackLitterman" in result.agent_diagnostics
    assert not result.pairwise_sharpe_tests.empty

    # Compatible directly with ComparisonTearSheet & AgentTearSheet
    comp_sheet = ComparisonTearSheet(result.comparison)
    assert comp_sheet.to_figure() is not None

    deb_res = result.comparison.results["Debate_BlackLitterman"]
    agent_sheet = AgentTearSheet(deb_res)
    assert agent_sheet.to_figure() is not None
