"""Offline example: Phase 4 autonomous code evolution loop -> export -> BenchmarkArena."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pyalloq_agents import (
    AgentRunContext,
    DeterministicTestModel,
    EvolutionEngine,
    PromotionPolicy,
    SubprocessSandbox,
)
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_backtest import BenchmarkArena, FlatBpsCostModel, RollingWindowSplitter


def main() -> None:
    bundle = build_golden_corpus(n_days=180)
    ctx = AgentRunContext()
    engine = EvolutionEngine(
        model=DeterministicTestModel(seed=2026),
        target_track="alpha",
        population_size=3,
        n_generations=1,
        promotion_policy=PromotionPolicy(
            min_sharpe_uplift=-2.0,
            min_cpcv_median_sharpe=-2.0,
            min_cpcv_p10_sharpe=-3.0,
            max_pbo=1.0,
            min_dsr=0.0,
            max_ast_similarity=0.92,
        ),
        sandbox=SubprocessSandbox(timeout_seconds=10.0),
        context=ctx,
        splitter=RollingWindowSplitter(lookback_window=60),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        cpcv_n_groups=4,
        cpcv_k_test=2,
        cpcv_max_paths=4,
    )

    report = engine.run(bundle.market_data)
    print(
        f"Evaluated={len(report.evaluations)}, Promoted={len(report.promoted)}, "
        f"Unsafe={report.rejected_unsafe_count}, Trials={report.total_trials_recorded}"
    )

    if report.promoted:
        with tempfile.TemporaryDirectory(prefix="pyalloq_evo_demo_") as tmp_str:
            artifacts = report.export_promoted(Path(tmp_str) / "promoted")
            print(f"Exported artifacts: {[p.name for p in artifacts]}")

        winner = report.promoted[0]
        entry = engine.to_arena_entry(winner, name=f"Evolved_{winner.name}")
        arena = BenchmarkArena(
            [entry],
            splitter=RollingWindowSplitter(lookback_window=60),
            cost_model=FlatBpsCostModel(bps=5.0),
            rebalance_freq="ME",
            cscv_n_partitions=4,
        )
        arena_res = arena.run(bundle.market_data)
        print("\n=== Arena Verification ===")
        print(arena_res.leaderboard.round(4).to_string())


if __name__ == "__main__":
    main()
