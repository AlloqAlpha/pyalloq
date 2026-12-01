"""DAG-agnostic Unified Benchmark Arena across strategy paradigms."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_core.results import BacktestResult

from pyalloq_backtest.benchmark import (
    BacktestTracker,
    ComparisonResult,
    MultiStrategyComparator,
)
from pyalloq_backtest.costs import BaseCostModel, FlatBpsCostModel
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.metrics import (
    SharpeDifferenceResult,
    apply_holm_bonferroni,
    ledoit_wolf_sharpe_diff,
)
from pyalloq_backtest.overfitting import (
    CPCVResult,
    CPCVSplitter,
    PBOEvaluator,
    PBOResult,
)
from pyalloq_backtest.splitters import BaseWindowSplitter, RollingWindowSplitter

ArenaCategory = Literal[
    "classical",
    "ml",
    "mpc",
    "dl",
    "rl",
    "agentic",
    "evolved",
]

StrategyInput = (
    StrategyPipeline
    | WalkForwardEngine
    | Callable[[], StrategyPipeline | WalkForwardEngine]
)
DiagnosticHook = Callable[["ArenaEntry", BacktestResult, MarketData], dict[str, Any]]


@dataclass(frozen=True)
class ArenaEntry:
    """Single competitor entry registered inside :class:`BenchmarkArena`."""

    name: str
    category: ArenaCategory
    strategy: StrategyInput
    diagnostic_hook: DiagnosticHook | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolve(self) -> StrategyPipeline | WalkForwardEngine:
        """Instantiate callable factories lazily or return pre-built pipeline/engine."""
        if callable(self.strategy):
            return self.strategy()
        return self.strategy


@dataclass
class ArenaResult:
    """Comprehensive head-to-head benchmark, significance, PBO & TradeLens output."""

    comparison: ComparisonResult
    leaderboard: pd.DataFrame
    cscv_pbo: PBOResult | None = None
    cpcv_results: dict[str, CPCVResult] = field(default_factory=dict)
    pairwise_sharpe_tests: pd.DataFrame = field(default_factory=pd.DataFrame)
    agent_diagnostics: dict[str, dict[str, Any]] = field(default_factory=dict)
    n_trials: int = 1


class BenchmarkArena:
    """Run heterogeneous portfolio strategies head-to-head under strict cost/DSR parity.

    Executes every entry inside ONE shared :class:`BacktestTracker` session with
    identical :class:`BaseCostModel`, :class:`BaseWindowSplitter`, and rebalance
    cadence, followed by CSCV Probability of Backtest Overfitting (`PBOEvaluator`),
    optional `CPCVSplitter` scrambled path evaluation, pairwise Ledoit-Wolf HAC
    Sharpe significance tests with Holm-Bonferroni correction, and optional
    domain diagnostics (such as TradeLens Net-of-LLM AUM metrics).
    """

    def __init__(
        self,
        entries: Sequence[ArenaEntry],
        *,
        splitter: BaseWindowSplitter | None = None,
        cost_model: BaseCostModel | None = None,
        rebalance_freq: str = "ME",
        drift_weights: bool = True,
        benchmark: str | pd.Series | BacktestResult | None = None,
        factor_returns: pd.DataFrame | None = None,
        run_cscv_pbo: bool = True,
        cscv_n_partitions: int = 6,
        run_cpcv: bool = False,
        cpcv_n_groups: int = 6,
        cpcv_k_test: int = 2,
        cpcv_max_paths: int = 24,
        max_workers: int | None = None,
    ) -> None:
        if not entries:
            raise ValueError("BenchmarkArena requires at least one ArenaEntry.")
        names = [e.name for e in entries]
        if len(set(names)) != len(names):
            raise ValueError("ArenaEntry names must be unique.")

        self.entries = list(entries)
        self.splitter = splitter or RollingWindowSplitter(lookback_window=126)
        self.cost_model = cost_model or FlatBpsCostModel(bps=10.0)
        self.rebalance_freq = rebalance_freq
        self.drift_weights = drift_weights
        self.benchmark = benchmark
        self.factor_returns = factor_returns
        self.run_cscv_pbo = bool(run_cscv_pbo)
        self.cscv_n_partitions = max(2, int(cscv_n_partitions))
        if self.cscv_n_partitions % 2 != 0:
            self.cscv_n_partitions += 1
        self.run_cpcv = bool(run_cpcv)
        self.cpcv_n_groups = max(3, int(cpcv_n_groups))
        self.cpcv_k_test = max(1, int(cpcv_k_test))
        self.cpcv_max_paths = max(2, int(cpcv_max_paths))
        self.max_workers = max_workers

    def run(self, data: MarketData) -> ArenaResult:
        """Execute all arena competitors under shared cost and DSR controls."""
        resolved: dict[str, StrategyPipeline | WalkForwardEngine] = {
            e.name: e.resolve() for e in self.entries
        }
        entry_by_name = {e.name: e for e in self.entries}

        with BacktestTracker.session(reset=True, restore_on_exit=True) as tracker:
            comparator = MultiStrategyComparator(
                pipelines=resolved,
                splitter=self.splitter,
                cost_model=self.cost_model,
                rebalance_freq=self.rebalance_freq,
                drift_weights=self.drift_weights,
                benchmark=self.benchmark,
                factor_returns=self.factor_returns,
                max_workers=self.max_workers,
                reset_tracker=False,
                track_trial=True,
            )
            comparison = comparator.run(data)
            n_trials = int(tracker.n_trials)

        # Cross-strategy CSCV PBO
        cscv_pbo: PBOResult | None = None
        if self.run_cscv_pbo and len(comparison.results) >= 2:
            min_len = min(len(r.returns.dropna()) for r in comparison.results.values())
            if min_len >= 12:
                cscv_pbo = PBOEvaluator(
                    n_partitions=self.cscv_n_partitions
                ).evaluate_cscv(list(comparison.results.values()))

        # Optional per-entry CPCV scrambled paths (non-trial diagnostics)
        cpcv_results: dict[str, CPCVResult] = {}
        if self.run_cpcv:
            cpcv_splitter = CPCVSplitter(
                n_groups=self.cpcv_n_groups,
                k_test_groups=self.cpcv_k_test,
                max_paths=self.cpcv_max_paths,
            )
            for name, res in comparison.results.items():
                if len(res.returns.dropna()) >= self.cpcv_n_groups * 3:
                    cpcv_results[name] = cpcv_splitter.scramble_timelines(res)

        # Pairwise Ledoit-Wolf HAC Sharpe tests with Holm-Bonferroni correction
        raw_pairs: dict[str, SharpeDifferenceResult] = {}
        strat_names = list(comparison.results.keys())
        for i in range(len(strat_names)):
            for j in range(i + 1, len(strat_names)):
                na, nb = strat_names[i], strat_names[j]
                raw_pairs[f"{na} vs {nb}"] = ledoit_wolf_sharpe_diff(
                    comparison.results[na].returns,
                    comparison.results[nb].returns,
                )
        holm_pairs = apply_holm_bonferroni(raw_pairs)
        pairwise_df = pd.DataFrame(
            [
                {
                    "pair": pair_label,
                    "sharpe_a": res.sharpe_a,
                    "sharpe_b": res.sharpe_b,
                    "diff": res.diff,
                    "se_hac": res.se_hac,
                    "z_stat": res.z_stat,
                    "p_value": res.p_value,
                    "holm_adjusted_p_value": res.holm_adjusted_p_value,
                    "significant": res.significant,
                }
                for pair_label, res in holm_pairs.items()
            ]
        )

        # Optional per-entry domain diagnostic hooks (e.g., TradeLens, No-News controls)
        agent_diagnostics: dict[str, dict[str, Any]] = {}
        for entry in self.entries:
            if entry.diagnostic_hook is not None and entry.name in comparison.results:
                agent_diagnostics[entry.name] = dict(
                    entry.diagnostic_hook(entry, comparison.results[entry.name], data)
                )

        # Unified leaderboard combining ComparisonResult + category + CPCV + TradeLens
        summary = comparison.summary_table.copy()
        lb_rows: list[dict[str, Any]] = []
        for name in strat_names:
            row: dict[str, Any] = {
                "strategy": name,
                "category": entry_by_name[name].category,
            }
            if name in summary.index:
                for col in summary.columns:
                    row[str(col)] = summary.loc[name, col]
            if name in cpcv_results:
                row["cpcv_median_sharpe"] = float(
                    cpcv_results[name].sharpe_ratios.median()
                )
                row["cpcv_p10_sharpe"] = float(
                    cpcv_results[name].sharpe_ratios.quantile(0.10)
                )
            diag = agent_diagnostics.get(name, {})
            for metric_col in (
                "net_return_10m",
                "llm_drag_bps_10m",
                "net_llm_sharpe_10m",
                "llm_cost_usd",
            ):
                if metric_col in diag:
                    row[metric_col] = float(diag[metric_col])
            lb_rows.append(row)

        leaderboard = (
            pd.DataFrame(lb_rows).set_index("strategy") if lb_rows else pd.DataFrame()
        )
        if not leaderboard.empty and "sharpe_ratio" in leaderboard.columns:
            leaderboard = leaderboard.sort_values("sharpe_ratio", ascending=False)

        return ArenaResult(
            comparison=comparison,
            leaderboard=leaderboard,
            cscv_pbo=cscv_pbo,
            cpcv_results=cpcv_results,
            pairwise_sharpe_tests=pairwise_df,
            agent_diagnostics=agent_diagnostics,
            n_trials=n_trials,
        )


__all__ = [
    "ArenaCategory",
    "ArenaEntry",
    "ArenaResult",
    "BenchmarkArena",
    "DiagnosticHook",
    "StrategyInput",
]
