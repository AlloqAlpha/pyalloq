"""Offline Bounded Debate, Bayesian LLM Regime Control & Signed-Trust Safety example."""

from __future__ import annotations

import numpy as np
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
)
from pyalloq_agents.evaluation import SimpleEmpiricalCovEstimator
from pyalloq_agents.routers import InverseVolSafeAllocator
from pyalloq_agents.schemas import IPSComputabilityValidator, IPSConstraintSchema
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq.classical.estimators.black_litterman.bayesian import (
    BlackLittermanReturnEstimator,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


def main() -> None:
    bundle = build_golden_corpus(n_days=120)
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, lookback_days=30))

    # BYOM: mix distinct families, e.g. "openrouter:anthropic/claude-3.5-sonnet",
    # "openai:gpt-4o-mini", and "mistral:mistral-large-latest".
    debate = BoundedDebateGraph(
        [
            SpecialistSpec(
                "Fundamental",
                DeterministicTestModel(
                    model_id="spec_llama", model_family="llama", seed=1
                ),
            ),
            SpecialistSpec(
                "Macro",
                DeterministicTestModel(
                    model_id="spec_qwen", model_family="qwen", seed=2
                ),
            ),
            SpecialistSpec(
                "Technical",
                DeterministicTestModel(model_id="spec_gpt", model_family="gpt", seed=3),
            ),
        ],
        context=ctx,
        max_rounds=2,
    )
    debate_res = debate.run(bundle.market_data)
    view_gen = DebateViewGenerator(debate)

    regime_det = BayesianLLMRegimeDetector(
        DeterministicTestModel(model_id="regime_gemini", model_family="gemini"),
        context=ctx,
        tempering_eta=0.45,
    )
    controller = RegimeStateActionController(
        regime_detector=regime_det,
        calm_allocator=MarkowitzAllocator(),
        stress_allocator=InverseVolSafeAllocator(),
    )
    cb_alloc = DrawdownCircuitBreakerAllocator(
        controller, context=ctx, max_trailing_drawdown=0.12
    )
    safe_alloc = SignedTrustSafetyWrapper(cb_alloc, context=ctx)

    cov_est = SimpleEmpiricalCovEstimator()
    pipe = StrategyPipeline(
        allocator=safe_alloc,
        returns_estimator=BlackLittermanReturnEstimator(
            cov_estimator=cov_est, view_generator=view_gen
        ),
        cov_estimator=cov_est,
    )
    raw_weights = pipe.generate_weights(bundle.market_data)
    ips = IPSConstraintSchema(max_asset_weight=0.22, min_cash_buffer=0.05)
    weights = IPSComputabilityValidator(ips).project(
        raw_weights, cov_est.estimate(bundle.market_data)
    )
    print(
        f"Debate JSD={debate_res.initial_jsd:.4f}->{debate_res.final_jsd:.4f}, "
        f"max_weight={float(weights.max()):.4f}, sum={float(np.sum(weights.to_numpy())):.4f}"
    )


if __name__ == "__main__":
    main()
