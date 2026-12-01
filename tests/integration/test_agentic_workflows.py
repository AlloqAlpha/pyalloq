"""End-to-end offline integration workflows for pyalloq-agents."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
from pyalloq_agents.committees import (
    BoundedDebateGraph,
    DebateViewGenerator,
    HeterogeneousSensibleScreener,
    QuantMomentumScorer,
    ScreenedPipeline,
    SpecialistSpec,
)
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation import (
    AgentBenchmarkSuite,
    SimpleEmpiricalCovEstimator,
    SimpleMeanReturnEstimator,
    run_agent_backtest,
)
from pyalloq_agents.models.testing import DeterministicTestModel
from pyalloq_agents.pit.cache import ReplayCache, ReplayCacheModel
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.routers import (
    BayesianLLMRegimeDetector,
    InverseVolSafeAllocator,
    RegimeStateActionController,
    SignedTrustSafetyWrapper,
)
from pyalloq_agents.testing.golden_corpus import (
    CANARY_DOC_ID,
    build_golden_corpus,
)
from pyalloq_agents.translators import (
    LLMBlackLittermanViews,
    NewsGraphCovarianceEstimator,
)
from pyalloq_backtest.benchmark import BacktestTracker
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.engines import ParallelMonteCarloEngine
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_simulation.generators.gaussian import GaussianGenerator

from pyalloq.classical.estimators.black_litterman.bayesian import (
    BlackLittermanReturnEstimator,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator

pytestmark = pytest.mark.integration


def test_end_to_end_bl_and_news_graph_backtest() -> None:
    bundle = build_golden_corpus(n_days=210)
    data = bundle.market_data
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, lookback_days=30))

    bl_views = LLMBlackLittermanViews(
        [
            DeterministicTestModel(model_id="m_llama", model_family="llama", seed=1),
            DeterministicTestModel(model_id="m_qwen", model_family="qwen", seed=2),
        ],
        context=ctx,
        n_samples=2,
    )
    news_cov = NewsGraphCovarianceEstimator(
        DeterministicTestModel(model_id="m_graph", model_family="llama"),
        context=ctx,
    )
    pipe = StrategyPipeline(
        allocator=SignedTrustSafetyWrapper(
            MarkowitzAllocator(),
            safe_allocator=InverseVolSafeAllocator(),
            context=ctx,
        ),
        returns_estimator=BlackLittermanReturnEstimator(
            cov_estimator=news_cov,
            view_generator=bl_views,
        ),
        cov_estimator=news_cov,
    )

    with BacktestTracker.session(reset=True, restore_on_exit=True):
        res = run_agent_backtest(
            pipe,
            data,
            context=ctx,
            name="AgentBL_NewsGraph_SignedTrust",
            splitter=RollingWindowSplitter(lookback_window=90),
            rebalance_freq="ME",
        )
    assert res.name == "AgentBL_NewsGraph_SignedTrust"
    assert "agent_audit" in res.metadata
    assert res.metadata["agent_audit"]["ledger"]["chain_valid"] is True
    assert not res.returns.empty
    # Verify canary never appeared in any recorded snapshot
    assert all(
        CANARY_DOC_ID not in str(rec.metadata) for rec in ctx.get_ledger().records
    )


def test_end_to_end_agent_benchmark_suite_isolation() -> None:
    bundle = build_golden_corpus(n_days=200)
    data = bundle.market_data

    def _factory(ctx: AgentRunContext) -> StrategyPipeline:
        bl_vg = LLMBlackLittermanViews(
            DeterministicTestModel(model_id="m1", model_family="llama"),
            context=ctx,
            n_samples=1,
        )
        return StrategyPipeline(
            allocator=MarkowitzAllocator(),
            returns_estimator=BlackLittermanReturnEstimator(
                cov_estimator=SimpleEmpiricalCovEstimator(),
                view_generator=bl_vg,
            ),
            cov_estimator=SimpleEmpiricalCovEstimator(),
        )

    def _screened_factory(ctx: AgentRunContext) -> StrategyPipeline:
        scr = HeterogeneousSensibleScreener(
            DeterministicTestModel(),
            secondary_scorer=QuantMomentumScorer(),
            context=ctx,
        )
        return ScreenedPipeline(
            screener=scr,
            allocator=MarkowitzAllocator(),
            returns_estimator=SimpleMeanReturnEstimator(),
            cov_estimator=SimpleEmpiricalCovEstimator(),
        )

    with BacktestTracker.session(reset=True, restore_on_exit=True) as tracker:
        suite = AgentBenchmarkSuite(
            strategy_factory=_factory,
            candidate_name="LLM_BL_Candidate",
            corpus=bundle.corpus,
            adapters=[DeterministicTestModel(knowledge_cutoff=dt.date(2023, 12, 31))],
            ablation_factories={"ScreenedAblation": _screened_factory},
            splitter=RollingWindowSplitter(lookback_window=90),
            n_samples=2,
            half_spread_bps=4.0,
            monte_carlo_draws=60,
        )
        report = suite.run(data)
        # Candidate recorded only ONCE (multi-samples & controls used track_trial=False)
        assert tracker.n_trials == 1

    assert len(report.multi_sample_sharpes) == 2
    assert "NoNews_Control" in report.sharpe_diff_tests
    assert "ShuffledNews_Control" in report.sharpe_diff_tests
    assert len(report.tradelens.aum_tier_table) == 4
    assert report.cbs_diagnostic is not None
    assert report.monte_carlo_null is not None


def test_end_to_end_debate_regime_controller_and_monte_carlo_replay(
    tmp_path: Path,
) -> None:
    bundle = build_golden_corpus(n_days=120)
    data = bundle.market_data
    db_file = tmp_path / "mc_replay.sqlite"
    cache = ReplayCache(db_file, mode="read_through")

    cached_model = ReplayCacheModel(
        DeterministicTestModel(model_id="mc_test", model_family="llama"),
        cache,
    )
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus), cache=cache)

    # Warm up replay cache in read_through mode
    debate = BoundedDebateGraph(
        [
            SpecialistSpec("Fund", cached_model),
            SpecialistSpec(
                "Tech",
                ReplayCacheModel(
                    DeterministicTestModel(model_id="mc_tech", model_family="qwen"),
                    cache,
                ),
            ),
        ],
        context=ctx,
        max_rounds=1,
    )
    vg = DebateViewGenerator(debate)
    det = BayesianLLMRegimeDetector(cached_model, context=ctx, tempering_eta=0.4)
    ctrl = RegimeStateActionController(
        regime_detector=det,
        calm_allocator=MarkowitzAllocator(),
        stress_allocator=InverseVolSafeAllocator(),
    )
    pipe = StrategyPipeline(
        allocator=ctrl,
        returns_estimator=BlackLittermanReturnEstimator(
            cov_estimator=SimpleEmpiricalCovEstimator(),
            view_generator=vg,
        ),
        cov_estimator=SimpleEmpiricalCovEstimator(),
    )
    w = pipe.generate_weights(data)
    assert np.isclose(float(w.sum()), 1.0, atol=1e-4)

    # Warm up replay cache across scenario rebalance timestamps in read_through mode
    gen = GaussianGenerator()
    gen.fit(data)
    scenarios = gen.generate(n_paths=2, horizon=65)
    sim_pipe = StrategyPipeline(
        allocator=ctrl,
        returns_estimator=SimpleMeanReturnEstimator(),
        cov_estimator=SimpleEmpiricalCovEstimator(),
    )
    wf_engine = WalkForwardEngine(
        pipeline=sim_pipe,
        splitter=RollingWindowSplitter(lookback_window=20),
        rebalance_freq="ME",
        track_trial=False,
    )
    wf_engine.run(scenarios.get_path(0))

    # Switch to replay_only & run ParallelMonteCarloEngine across child processes
    cache.mode = "replay_only"
    # ParallelMonteCarloEngine pickles `wf_engine` (containing `cached_model` + `cache`)
    mc_engine = ParallelMonteCarloEngine(backtest_engine=wf_engine, max_workers=2)
    mc_res = mc_engine.run(scenarios)
    assert mc_res.returns_matrix.shape[1] == 2
    cache.close()
