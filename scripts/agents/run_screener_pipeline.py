"""Offline Heterogeneous Sensible Screener & ScreenedPipeline example."""

from __future__ import annotations

import numpy as np
from pyalloq_agents import (
    AgentRunContext,
    DeterministicTestModel,
    HeterogeneousSensibleScreener,
    PiTContextGate,
    ScreenedPipeline,
)
from pyalloq_agents.committees import QuantMomentumScorer
from pyalloq_agents.evaluation import (
    SimpleEmpiricalCovEstimator,
    SimpleMeanReturnEstimator,
)
from pyalloq_agents.testing.golden_corpus import build_golden_corpus

from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


def main() -> None:
    bundle = build_golden_corpus(n_days=120)
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, lookback_days=30))

    # BYOM: swap DeterministicTestModel with openrouter_adapter("openai/gpt-4o-mini")
    # or an OpenAIAdapter / LangChainAdapter / PydanticAIAdapter instance.
    screener = HeterogeneousSensibleScreener(
        DeterministicTestModel(model_id="screener_primary", model_family="gpt"),
        secondary_scorer=QuantMomentumScorer(top_fraction=0.5),
        context=ctx,
        min_assets=3,
        max_assets=6,
    )
    pipeline = ScreenedPipeline(
        screener=screener,
        allocator=MarkowitzAllocator(),
        returns_estimator=SimpleMeanReturnEstimator(),
        cov_estimator=SimpleEmpiricalCovEstimator(),
    )
    weights = pipeline.generate_weights(bundle.market_data)
    print(
        f"Rule={screener.last_rule_used_}, selected={screener.last_selected_}, "
        f"active_weights={int((np.abs(weights.to_numpy()) > 1e-6).sum())}/{len(weights)}"
    )


if __name__ == "__main__":
    main()
