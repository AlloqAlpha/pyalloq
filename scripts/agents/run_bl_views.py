"""Offline Black-Litterman LLM view calibration and backtest example."""

from __future__ import annotations

import numpy as np
from pyalloq_agents import (
    AgentRunContext,
    DeterministicTestModel,
    LLMBlackLittermanViews,
    PiTContextGate,
    run_agent_backtest,
)
from pyalloq_agents.evaluation import SimpleEmpiricalCovEstimator
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq.classical.estimators.black_litterman.bayesian import (
    BlackLittermanReturnEstimator,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


def main() -> None:
    bundle = build_golden_corpus(n_days=210)
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, lookback_days=30))

    # BYOM: swap DeterministicTestModel with "openrouter:anthropic/claude-3.5-sonnet",
    # "openai:gpt-4o-mini", "gemini:gemini-2.5-flash", or openrouter_adapter(...).
    models = [
        DeterministicTestModel(model_id="analyst_llama", model_family="llama", seed=1),
        DeterministicTestModel(model_id="analyst_qwen", model_family="qwen", seed=2),
    ]

    cov_est = SimpleEmpiricalCovEstimator()
    bl_views = LLMBlackLittermanViews(models, context=ctx, n_samples=3)
    P, Q, Omega = bl_views.generate(bundle.market_data)
    print(
        f"Generated BL views: P={P.shape}, top_view={Q.idxmax()} ({float(Q.max()):+.4f}), "
        f"min_omega_diag={float(np.min(np.diag(Omega.to_numpy()))):.6f}"
    )

    pipeline = StrategyPipeline(
        allocator=MarkowitzAllocator(),
        returns_estimator=BlackLittermanReturnEstimator(
            cov_estimator=cov_est,
            view_generator=bl_views,
        ),
        cov_estimator=cov_est,
    )
    res = run_agent_backtest(
        pipeline,
        bundle.market_data,
        rebalance_freq="ME",
        name="Offline_LLM_BL",
    )
    std = float(res.returns.std(ddof=1)) if len(res.returns) > 1 else 0.0
    sharpe = float(res.returns.mean() / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
    print(
        f"Backtest {res.name}: sharpe={sharpe:.3f}, audit={res.metadata['agent_audit']}"
    )


if __name__ == "__main__":
    main()
