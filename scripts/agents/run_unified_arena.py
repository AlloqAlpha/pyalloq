"""Offline example: Unified Benchmark Arena comparing Classical, MPC, and Agentic strategies."""

from __future__ import annotations

from pyalloq_agents import DeterministicTestModel
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter

from pyalloq import build_unified_arena


def main() -> None:
    bundle = build_golden_corpus(n_days=200)
    arena = build_unified_arena(
        bundle.market_data,
        corpus=bundle.corpus,
        model=DeterministicTestModel(seed=2026),
        splitter=RollingWindowSplitter(lookback_window=80),
        cost_model=FlatBpsCostModel(bps=10.0),
        rebalance_freq="ME",
        include_classical=True,
        include_mpc=True,
        include_dl=False,
        include_rl=False,
        include_agents=True,
        run_cscv_pbo=True,
    )

    res = arena.run(bundle.market_data)
    print("=== Unified Arena Leaderboard ===")
    print(res.leaderboard.round(4).to_string())
    if res.cscv_pbo is not None:
        print(f"\nCSCV PBO: {res.cscv_pbo.pbo:.4f} (trials={res.n_trials})")
    if not res.pairwise_sharpe_tests.empty:
        print("\n=== Pairwise Ledoit-Wolf + Holm-Bonferroni ===")
        print(res.pairwise_sharpe_tests.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
