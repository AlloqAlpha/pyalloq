"""Tests for HeterogeneousSensibleScreener and ScreenedPipeline."""

from __future__ import annotations

import asyncio

import numpy as np
from pyalloq_agents.committees import (
    HeterogeneousSensibleScreener,
    LLMSecondaryScorer,
    QuantMomentumScorer,
    ScreenedPipeline,
)
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation.baselines import (
    EqualWeightBaseline,
    SimpleEmpiricalCovEstimator,
    SimpleMeanReturnEstimator,
)
from pyalloq_agents.models.testing import DeterministicTestModel, ScriptedModel
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.schemas.screening import ScreeningDecision
from pyalloq_agents.testing.golden_corpus import build_golden_corpus


def test_screener_intersection_and_union_fallback() -> None:
    bundle = build_golden_corpus(n_days=90)
    data = bundle.market_data
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))

    # Intersection mode
    m1 = ScriptedModel(
        [ScreeningDecision(selected_tickers=["ALPHA", "BETA", "GAMMA", "DELTA"])]
    )
    m2 = LLMSecondaryScorer(
        ScriptedModel([ScreeningDecision(selected_tickers=["BETA", "GAMMA", "ZETA"])]),
        context=ctx,
    )
    screener = HeterogeneousSensibleScreener(
        m1, secondary_scorer=m2, context=ctx, min_assets=2
    )
    picked = screener.screen(data)
    assert picked == ["BETA", "GAMMA"]
    assert screener.last_rule_used_ == "intersection"

    # Disjoint sets -> Union fallback
    m1_disj = ScriptedModel([ScreeningDecision(selected_tickers=["ALPHA"])])
    m2_disj = LLMSecondaryScorer(
        ScriptedModel([ScreeningDecision(selected_tickers=["LAMBDA"])]),
        context=ctx,
    )
    scr_union = HeterogeneousSensibleScreener(
        m1_disj, secondary_scorer=m2_disj, context=ctx, min_assets=2
    )
    picked_u = scr_union.screen(data)
    assert set(picked_u) == {"ALPHA", "LAMBDA"}
    assert scr_union.last_rule_used_ == "union_fallback"


def test_screened_pipeline_slices_before_estimation_and_reindexes() -> None:
    bundle = build_golden_corpus(n_days=90)
    data = bundle.market_data
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))

    screener = HeterogeneousSensibleScreener(
        DeterministicTestModel(),
        secondary_scorer=QuantMomentumScorer(top_fraction=0.5),
        context=ctx,
        min_assets=2,
        max_assets=5,
    )
    pipe = ScreenedPipeline(
        screener=screener,
        allocator=EqualWeightBaseline(),
        returns_estimator=SimpleMeanReturnEstimator(),
        cov_estimator=SimpleEmpiricalCovEstimator(),
    )
    w = pipe.generate_weights(data)
    assert len(w) == 10
    assert np.isclose(float(w.sum()), 1.0, atol=1e-6)
    assert int((w > 0.0).sum()) == len(screener.last_selected_)

    w_async = asyncio.run(pipe.agenerate_weights(data))
    assert np.allclose(w.to_numpy(), w_async.to_numpy())


def test_screener_cost_estimation_finbert_error_and_fallback() -> None:
    import pytest
    from pyalloq_agents.committees.screener import OptionalFinBERTScorer
    from pyalloq_agents.config import FallbackPolicy
    from pyalloq_agents.errors import FallbackReason, ProviderError

    bundle = build_golden_corpus(n_days=60)
    data = bundle.market_data
    ctx_safe = AgentRunContext(
        gate=PiTContextGate(bundle.corpus),
        fallback=FallbackPolicy(strict=False),
    )
    bad = DeterministicTestModel(
        model_id="bad_scr", fail_with=FallbackReason.PROVIDER_ERROR
    )
    scr_safe = HeterogeneousSensibleScreener(bad, context=ctx_safe)
    est = scr_safe.estimate_cost(data, n_rebalances=2)
    assert est.calls == 2
    # Fail-safe falls back to QuantMomentumScorer when primary fails
    picked = scr_safe.screen(data)
    assert len(picked) >= scr_safe.min_assets
    assert any(
        r.fallback_reason == FallbackReason.PROVIDER_ERROR.value
        for r in ctx_safe.get_ledger().records
    )

    # strict=True propagates ProviderError
    ctx_strict = AgentRunContext(
        gate=PiTContextGate(bundle.corpus),
        fallback=FallbackPolicy(strict=True),
    )
    scr_strict = HeterogeneousSensibleScreener(bad, context=ctx_strict)
    with pytest.raises(ProviderError):
        scr_strict.screen(data)

    # OptionalFinBERTScorer without transformers raises clear ImportError
    finbert = OptionalFinBERTScorer()
    try:
        finbert.score_assets(data, ctx_safe.gate.freeze(data))  # type: ignore[union-attr]
    except ImportError as exc:
        assert "transformers" in str(exc)
