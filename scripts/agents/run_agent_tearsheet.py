"""Offline example: AgentTrace recording across walk-forward + AgentTearSheet HTML export."""

from __future__ import annotations

import tempfile
from pathlib import Path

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
from pyalloq_viz import AgentTearSheet

from pyalloq.classical.estimators.black_litterman.bayesian import (
    BlackLittermanReturnEstimator,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


def main() -> None:
    bundle = build_golden_corpus(n_days=180)
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, lookback_days=30))

    debate = BoundedDebateGraph(
        [
            SpecialistSpec(
                "Fundamental", DeterministicTestModel(model_id="spec_a", seed=1)
            ),
            SpecialistSpec("Macro", DeterministicTestModel(model_id="spec_b", seed=2)),
        ],
        context=ctx,
        max_rounds=2,
    )
    regime = BayesianLLMRegimeDetector(
        DeterministicTestModel(model_id="regime_llm", seed=3),
        context=ctx,
        tempering_eta=0.5,
    )
    ctrl = RegimeStateActionController(
        regime_detector=regime,
        calm_allocator=MarkowitzAllocator(),
        stress_allocator=InverseVolSafeAllocator(),
    )
    safe = SignedTrustSafetyWrapper(
        DrawdownCircuitBreakerAllocator(ctrl, context=ctx, max_trailing_drawdown=0.08),
        context=ctx,
    )
    cov_est = SimpleEmpiricalCovEstimator()
    pipe = StrategyPipeline(
        allocator=safe,
        returns_estimator=BlackLittermanReturnEstimator(
            cov_estimator=cov_est,
            view_generator=DebateViewGenerator(debate),
        ),
        cov_estimator=cov_est,
    )

    result = run_agent_backtest(
        pipe,
        bundle.market_data,
        context=ctx,
        splitter=RollingWindowSplitter(lookback_window=80),
        rebalance_freq="ME",
        track_trial=False,
    )
    trace = result.metadata["agent_trace"]
    sheet = AgentTearSheet(result, agent_trace=trace)

    with tempfile.TemporaryDirectory(prefix="pyalloq_tearsheet_demo_") as tmp_str:
        html_path = Path(tmp_str) / "agent_tearsheet.html"
        sheet.to_html(html_path, theme="alloq_dark")
        print(f"KPIs summary: {sheet.get_kpis()}")
        print(f"Exported HTML ({html_path.stat().st_size} bytes) -> {html_path.name}")


if __name__ == "__main__":
    main()
