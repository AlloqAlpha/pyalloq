"""Offline unit tests for EvolutionEngine, honest DSR tracking, and Arena integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyalloq_agents import (
    AgentRunContext,
    DeterministicTestModel,
    EvolutionEngine,
    PromotionPolicy,
    SubprocessSandbox,
)
from pyalloq_agents.evolution.schemas import CodeCandidateProposal
from pyalloq_backtest import (
    BacktestTracker,
    BenchmarkArena,
    FlatBpsCostModel,
    RollingWindowSplitter,
)
from pyalloq_core.data import MarketData


def _synthetic_market_data(n_days: int = 180, seed: int = 19) -> MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    drift = np.array([0.0007, 0.0004, 0.0002])
    rets = rng.normal(drift, 0.011, size=(n_days, 3))
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)),
        index=dates,
        columns=["EQ_US", "EQ_EU", "GOLD"],
    )
    return MarketData(prices=prices)


def test_evolution_engine_tracks_honest_dsr_and_exports_promoted(
    tmp_path: Path,
) -> None:
    data = _synthetic_market_data()
    ctx = AgentRunContext()
    model = DeterministicTestModel(seed=2026)

    policy = PromotionPolicy(
        min_sharpe_uplift=-2.0,
        min_cpcv_median_sharpe=-2.0,
        min_cpcv_p10_sharpe=-3.0,
        max_pbo=1.0,
        min_dsr=0.0,
        max_ast_similarity=0.92,
    )
    engine = EvolutionEngine(
        model,
        target_track="alpha",
        population_size=3,
        n_generations=1,
        promotion_policy=policy,
        sandbox=SubprocessSandbox(timeout_seconds=10.0),
        context=ctx,
        splitter=RollingWindowSplitter(lookback_window=60),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        cpcv_n_groups=4,
        cpcv_k_test=2,
        cpcv_max_paths=4,
    )

    with BacktestTracker.session(reset=True, restore_on_exit=True):
        report = engine.run(data)

    assert len(report.evaluations) == 3
    assert report.rejected_unsafe_count == 0
    assert report.total_trials_recorded == 3
    assert len(report.promoted) >= 1
    assert len(ctx.trace.audit_entries) == 3

    exported = report.export_promoted(tmp_path / "promoted")
    assert any(p.suffix == ".py" for p in exported)
    json_files = [p for p in exported if p.suffix == ".json"]
    assert json_files
    meta = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert "source_sha256" in meta
    assert meta["target_track"] == "alpha"

    # Promoted candidate converts cleanly into BenchmarkArena entry
    entry = engine.to_arena_entry(report.promoted[0], name="Evolved_Top")
    arena = BenchmarkArena(
        [entry],
        splitter=RollingWindowSplitter(lookback_window=60),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        cscv_n_partitions=4,
    )
    arena_res = arena.run(data)
    assert list(arena_res.leaderboard.index) == ["Evolved_Top"]


def test_evolution_engine_rejects_unsafe_and_duplicate_ast_candidates() -> None:
    data = _synthetic_market_data(n_days=140)
    calls = {"n": 0}

    def _custom_handler(prompt: str, schema: type, meta: dict) -> CodeCandidateProposal:
        calls["n"] += 1
        idx = calls["n"]
        if idx == 1:
            return CodeCandidateProposal(
                name="unsafe_candidate",
                target_track="alpha",
                hypothesis="Attempts forbidden os import.",
                python_source=(
                    "import os\n"
                    "def compute_alpha(prices, features):\n"
                    "    return prices.pct_change().iloc[-1].fillna(0.0)\n"
                ),
            )
        if idx == 2:
            return CodeCandidateProposal(
                name="valid_seed_a",
                target_track="weights",
                hypothesis="Inverse-volatility baseline.",
                python_source=(
                    "import numpy as np\n"
                    "import pandas as pd\n"
                    "def compute_weights(prices, cov, mu, features):\n"
                    "    vol = np.sqrt(np.maximum(cov.to_numpy().diagonal(), 1e-6))\n"
                    "    w = 1.0 / vol\n"
                    "    return pd.Series(w / w.sum(), index=prices.columns)\n"
                ),
            )
        return CodeCandidateProposal(
            name="duplicate_of_seed_a",
            target_track="weights",
            hypothesis="Same AST shape with renamed vars and constant tweak.",
            python_source=(
                "import numpy as np\n"
                "import pandas as pd\n"
                "def compute_weights(prices, cov, mu, features):\n"
                "    risk = np.sqrt(np.maximum(cov.to_numpy().diagonal(), 1e-5))\n"
                "    weights = 1.0 / risk\n"
                "    return pd.Series(weights / weights.sum(), index=prices.columns)\n"
            ),
        )

    model = DeterministicTestModel(handler=_custom_handler)
    engine = EvolutionEngine(
        model,
        target_track="weights",
        population_size=3,
        n_generations=1,
        promotion_policy=PromotionPolicy(max_ast_similarity=0.85),
        splitter=RollingWindowSplitter(lookback_window=60),
        rebalance_freq="ME",
        cpcv_n_groups=4,
        cpcv_k_test=2,
        cpcv_max_paths=4,
    )
    report = engine.run(data)
    assert report.rejected_unsafe_count == 1
    assert report.rejected_duplicate_count == 1
    assert report.total_trials_recorded == 1
    assert report.evaluations[0].rejection_reasons == ("unsafe_ast",)
    assert "ast_duplicate" in report.evaluations[2].rejection_reasons[0]
