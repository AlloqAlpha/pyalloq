"""Offline News-Graph relational covariance shrinkage example."""

from __future__ import annotations

import numpy as np
from pyalloq_agents import (
    AgentRunContext,
    DeterministicTestModel,
    NewsGraphCovarianceEstimator,
    PiTContextGate,
)
from pyalloq_agents.evaluation import SimpleMeanReturnEstimator
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


def main() -> None:
    bundle = build_golden_corpus(n_days=120)
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, max_documents=12))

    # BYOM: swap DeterministicTestModel with ollama_adapter("llama3.1:8b"),
    # "mistral:mistral-large-latest", or any pydantic_ai / langchain model.
    model = DeterministicTestModel(model_id="graph_extractor", model_family="llama")

    cov_est = NewsGraphCovarianceEstimator(
        model, context=ctx, shrinkage_to_empirical=0.60
    )
    adj = cov_est.extract_adjacency(bundle.market_data)
    cov = cov_est.estimate(bundle.market_data)
    min_eig = float(np.min(np.linalg.eigvalsh(cov.to_numpy())))

    pipe = StrategyPipeline(
        allocator=MarkowitzAllocator(),
        returns_estimator=SimpleMeanReturnEstimator(),
        cov_estimator=cov_est,
    )
    weights = pipe.generate_weights(bundle.market_data)
    print(
        f"Adjacency nonzeros={int(np.count_nonzero(adj.to_numpy()))}, "
        f"min_cov_eig={min_eig:.2e}, max_weight={float(weights.max()):.3f}"
    )


if __name__ == "__main__":
    main()
