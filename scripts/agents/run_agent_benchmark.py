"""Offline leakage-audited benchmark, TradeLens, CBS & stress runner example."""

from __future__ import annotations

import datetime as dt

from pyalloq_agents import (
    AdversarialStressRunner,
    AgentBenchmarkSuite,
    AgentRunContext,
    DeterministicTestModel,
    LLMBlackLittermanViews,
)
from pyalloq_agents.evaluation import EqualWeightBaseline, SimpleEmpiricalCovEstimator
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_backtest.benchmark import BacktestTracker
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq.classical.estimators.black_litterman.bayesian import (
    BlackLittermanReturnEstimator,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


def _bl_strategy_factory(ctx: AgentRunContext) -> StrategyPipeline:
    cov_est = SimpleEmpiricalCovEstimator()
    # BYOM: swap DeterministicTestModel with your vintage-gated adapter.
    views = LLMBlackLittermanViews(
        DeterministicTestModel(
            model_id="vintage-2023",
            model_family="llama",
            knowledge_cutoff=dt.date(2023, 12, 31),
        ),
        context=ctx,
        n_samples=2,
    )
    return StrategyPipeline(
        allocator=MarkowitzAllocator(),
        returns_estimator=BlackLittermanReturnEstimator(
            cov_estimator=cov_est, view_generator=views
        ),
        cov_estimator=cov_est,
    )


def main() -> None:
    bundle = build_golden_corpus(n_days=210)

    with BacktestTracker.session(reset=True, restore_on_exit=True) as tracker:
        suite = AgentBenchmarkSuite(
            strategy_factory=_bl_strategy_factory,
            candidate_name="LLM_BL_Candidate",
            corpus=bundle.corpus,
            adapters=[DeterministicTestModel(knowledge_cutoff=dt.date(2023, 12, 31))],
            splitter=RollingWindowSplitter(lookback_window=90),
            n_samples=2,
            half_spread_bps=4.0,
            monte_carlo_draws=40,
        )
        report = suite.run(bundle.market_data)
        print(
            f"Tracker trials={tracker.n_trials}, multi_sample_sharpes={report.multi_sample_sharpes}, "
            f"aum_tiers={len(report.tradelens.aum_tier_table)}"
        )

    stress = AdversarialStressRunner().run(
        bundle.market_data,
        view_generator_factory=lambda ctx: LLMBlackLittermanViews(
            DeterministicTestModel(), context=ctx, n_samples=1
        ),
        base_allocator=EqualWeightBaseline(),
    )
    print(
        f"Adversarial stress passed={stress.passed}, "
        f"injection_flagged={stress.injection_flagged}, max_shift={stress.max_view_shift:.4f}"
    )


if __name__ == "__main__":
    main()
