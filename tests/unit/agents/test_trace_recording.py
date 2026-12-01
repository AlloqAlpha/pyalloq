"""Unit tests for per-rebalance AgentTrace recording across walk-forward agents."""

from __future__ import annotations

from pyalloq_agents import (
    AgentRunContext,
    BayesianLLMRegimeDetector,
    BoundedDebateGraph,
    DebateViewGenerator,
    DeterministicTestModel,
    DrawdownCircuitBreakerAllocator,
    PiTContextGate,
    RegimeStateActionController,
    SignedTrustSafetyWrapper,
    SpecialistSpec,
    run_agent_backtest,
)
from pyalloq_agents.evaluation import SimpleEmpiricalCovEstimator
from pyalloq_agents.routers import InverseVolSafeAllocator
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_core.telemetry import AgentTrace

from pyalloq.classical.estimators.black_litterman.bayesian import (
    BlackLittermanReturnEstimator,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


def test_per_rebalance_agent_trace_recorded_across_walk_forward() -> None:
    bundle = build_golden_corpus(n_days=180)
    data = bundle.market_data
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, lookback_days=30))

    debate = BoundedDebateGraph(
        [
            SpecialistSpec(
                "Fundamental",
                DeterministicTestModel(
                    model_id="tr_llama", model_family="llama", seed=1
                ),
            ),
            SpecialistSpec(
                "Macro",
                DeterministicTestModel(model_id="tr_qwen", model_family="qwen", seed=2),
            ),
        ],
        context=ctx,
        max_rounds=1,
    )
    vg = DebateViewGenerator(debate)
    regime_det = BayesianLLMRegimeDetector(
        DeterministicTestModel(model_id="tr_gem", model_family="gemini"),
        context=ctx,
        tempering_eta=0.5,
    )
    ctrl = RegimeStateActionController(
        regime_detector=regime_det,
        calm_allocator=MarkowitzAllocator(),
        stress_allocator=InverseVolSafeAllocator(),
    )
    cb = DrawdownCircuitBreakerAllocator(ctrl, context=ctx, max_trailing_drawdown=0.05)
    safe = SignedTrustSafetyWrapper(cb, context=ctx)
    cov_est = SimpleEmpiricalCovEstimator()
    pipe = StrategyPipeline(
        allocator=safe,
        returns_estimator=BlackLittermanReturnEstimator(
            cov_estimator=cov_est, view_generator=vg
        ),
        cov_estimator=cov_est,
    )

    res = run_agent_backtest(
        pipe,
        data,
        context=ctx,
        splitter=RollingWindowSplitter(lookback_window=80),
        rebalance_freq="ME",
        track_trial=False,
    )
    trace = res.metadata.get("agent_trace")
    assert isinstance(trace, AgentTrace)
    assert len(trace.debate_entries) >= 2
    assert len(trace.regime_entries) >= 2
    assert len(trace.safety_entries) >= 2
    assert len(trace.audit_entries) >= 2

    forked = ctx.fork()
    assert len(forked.trace.debate_entries) == 0
