# Unified Benchmark Arena

Comparing classical optimizers, Multi-Period MPC, Deep/Reinforcement Learning policies, LLM Black-Litterman views, and multi-agent debate committees requires an **identical experimental protocol**: the same window splitter, rebalance calendar, transaction cost model, and multiple-testing overfitting controls.

`BenchmarkArena` (`pyalloq_backtest.arena`) and `build_unified_arena` (`pyalloq.arena`) run heterogeneous strategies head-to-head and rank them using rigorous statistical gates.

---

## Running `build_unified_arena`

```python
from pyalloq import build_unified_arena
from pyalloq_agents import DeterministicTestModel
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter

arena = build_unified_arena(
    market_data,
    corpus=corpus,
    model=DeterministicTestModel(seed=2026),
    splitter=RollingWindowSplitter(lookback_window=90),
    cost_model=FlatBpsCostModel(bps=10.0),
    rebalance_freq="ME",
    include_classical=True,
    include_mpc=True,
    include_rl=True,
    include_agents=True,
)

result = arena.run(market_data)
print(result.leaderboard)
print(result.pairwise_sharpe_tests)
```

By default, `build_unified_arena` registers comparable baselines across categories (`classical`, `mpc`, `rl`, `agent`) — including `EqualWeight`, `MinimumVariance`, `MaxSharpe`, `HRP`, `MultiPeriodMPC`, `HierarchicalMetaRL` (when `include_rl=True`), `LLM_BlackLitterman`, and `Debate_Committee`. You can also pass arbitrary custom `ArenaEntry` objects via `extra_entries=...`, including promoted Phase 4 evolved strategies via `EvolutionEngine.to_arena_entry()`.

---

## Statistical Rigor Inside `ArenaResult`

| Diagnostic | Method | Purpose |
|------------|--------|---------|
| **Leaderboard** | Annualized Return, Volatility, Sharpe, Sortino, Max Drawdown, Calmar, Turnover, Net Total Return | Ranked net-of-cost performance |
| **Deflated Sharpe Ratio (DSR)** | `BacktestTracker` + `compute_deflated_sharpe_ratio` | Penalizes Sharpe for cumulative trials evaluated |
| **Probability of Backtest Overfitting (PBO)** | `CPCVSplitter` + `PBOEvaluator.evaluate_cscv` | Out-of-sample rank degradation probability across combinatorially purged folds |
| **Pairwise Sharpe Significance** | `ledoit_wolf_sharpe_diff` + `apply_holm_bonferroni` | HAC Newey-West studentized Sharpe difference p-values with Holm-Bonferroni FWER adjustment |

```python
from pyalloq import build_unified_arena
from pyalloq_backtest import ArenaEntry

arena = build_unified_arena(
    market_data,
    extra_entries=[
        ArenaEntry(
            name="My_Custom_Pipeline",
            category="custom",
            strategy=my_pipeline,
        )
    ],
)
result = arena.run(market_data)
```

See `scripts/agents/run_unified_arena.py` for a full offline demonstration.
