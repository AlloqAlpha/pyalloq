"""Tests for solver translators: BL views, Ordinal Entropy, NewsGraph Cov, IPS, Features."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import FallbackReason
from pyalloq_agents.models.testing import DeterministicTestModel
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.schemas.ips import IPSConstraintSchema
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_agents.translators import (
    IPSConstraintTranslator,
    LLMBlackLittermanViews,
    NewsGraphCovarianceEstimator,
    OrdinalEntropyRankingViews,
    OrdinalEntropyReturnEstimator,
    SemanticFeaturePublisher,
)
from pyalloq_core.data import MarketData, ScenarioMarketData

from ._contracts import AgentComponentContractTests


class TestBLViewsContract(AgentComponentContractTests):
    def make_component(self) -> LLMBlackLittermanViews:
        bundle = build_golden_corpus(n_days=90)
        ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))
        return LLMBlackLittermanViews(
            DeterministicTestModel(), context=ctx, n_samples=2
        )

    def make_market_data(self) -> MarketData:
        return build_golden_corpus(n_days=90).market_data


def test_llm_black_litterman_views_multi_sample_and_fallback() -> None:
    bundle = build_golden_corpus(n_days=120)
    data = bundle.market_data
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))
    models = [
        DeterministicTestModel(model_id="m_llama", model_family="llama", seed=1),
        DeterministicTestModel(model_id="m_qwen", model_family="qwen", seed=2),
    ]
    bl_vg = LLMBlackLittermanViews(
        models, context=ctx, n_samples=2, max_assets_per_call=4
    )
    est = bl_vg.estimate_cost(data, n_rebalances=2)
    P, Q, Omega = bl_vg.generate(data)

    assert len(P.columns) == 10
    assert len(Q) == len(P)
    assert np.all(np.diag(Omega.to_numpy()) >= bl_vg.omega_floor)
    # Planted leader ALPHA > planted laggard LAMBDA
    assert Q["ALPHA"] > Q["LAMBDA"]
    # Async parity
    P2, Q2, Om2 = asyncio.run(bl_vg.agenerate(data))
    assert np.allclose(Q.to_numpy(), Q2.to_numpy())
    assert P2.shape == P.shape and Om2.shape == Omega.shape

    # Tau calibration helper
    tau = LLMBlackLittermanViews.calibrate_tau_init(
        [Omega], [data.prices.pct_change().dropna().cov() * 252.0]
    )
    assert 1e-4 <= tau <= 1.0
    assert est.calls > 0

    # CAPM prior fallback on failing model
    fail_vg = LLMBlackLittermanViews(
        DeterministicTestModel(fail_with=FallbackReason.REFUSAL),
        context=AgentRunContext(gate=PiTContextGate(bundle.corpus)),
        n_samples=1,
    )
    Pf, Qf, Omf = fail_vg.generate(data)
    assert Pf.shape == (10, 10)
    assert np.all(np.diag(Omf.to_numpy()) >= 1e3)
    assert np.all(np.isfinite(Qf.to_numpy()))


def test_ordinal_entropy_ranking_views_and_estimator() -> None:
    bundle = build_golden_corpus(n_days=90)
    data = bundle.market_data
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))
    ord_vg = OrdinalEntropyRankingViews(
        [
            DeterministicTestModel(model_id="m1", model_family="llama"),
            DeterministicTestModel(model_id="m2", model_family="qwen"),
        ],
        context=ctx,
        ranking_mode="tiered_buckets",
    )
    views = ord_vg.build_views(data)
    assert len(views) >= 2

    # Build ScenarioMarketData and pool views
    rets = data.prices.pct_change().dropna().to_numpy()
    n_paths, horizon = 120, 10
    rng = np.random.default_rng(7)
    sim_rets = rets[rng.integers(0, len(rets), size=(n_paths, horizon))]
    init_px = data.prices.iloc[-1].to_numpy()
    sim_px = init_px[None, None, :] * np.cumprod(1.0 + sim_rets, axis=1)
    scen = ScenarioMarketData(
        prices=sim_px,
        returns=sim_rets,
        asset_names=list(data.prices.columns),
        initial_prices=init_px,
    )

    res = ord_vg.pool(scen, data)
    assert np.isclose(np.sum(res.weights), 1.0, atol=1e-6)
    mu, cov = ord_vg.compute_posterior_moments(scen, data)
    assert len(mu) == 10
    assert cov.shape == (10, 10)

    ret_est = OrdinalEntropyReturnEstimator(ord_vg, n_paths=60, horizon=10)
    mu_est = ret_est.estimate(data)
    assert len(mu_est) == 10 and np.all(np.isfinite(mu_est.to_numpy()))


def test_news_graph_covariance_doc_cache_adjacency_and_psd() -> None:
    bundle = build_golden_corpus(n_days=90)
    data = bundle.market_data
    model = DeterministicTestModel()
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, max_documents=10))
    cov_est = NewsGraphCovarianceEstimator(model, context=ctx)

    adj = cov_est.extract_adjacency(data)
    assert adj.shape == (10, 10)
    assert np.allclose(adj.to_numpy(), adj.to_numpy().T)
    assert np.allclose(np.diag(adj.to_numpy()), 0.0)
    calls_after_first = model.call_count
    assert calls_after_first <= 10

    # Calling estimate() again reuses document-level cache -> ZERO extra LLM calls!
    cov = cov_est.estimate(data)
    assert model.call_count == calls_after_first
    cov_np = cov.to_numpy()
    assert np.allclose(cov_np, cov_np.T, atol=1e-10)
    eigs = np.linalg.eigvalsh(cov_np)
    assert float(np.min(eigs)) >= -1e-10

    # Optional custom gnn_refiner hook works cleanly
    cov_gnn = NewsGraphCovarianceEstimator(
        model, context=ctx, gnn_refiner=lambda x, a: (np.eye(len(a)) + 0.1 * a) @ x
    )
    cov2 = cov_gnn.estimate(data)
    assert cov2.shape == (10, 10)


@given(shrinkage=st.floats(min_value=0.0, max_value=1.0))
@settings(max_examples=15)
def test_property_news_graph_cov_always_symmetric_psd(shrinkage: float) -> None:
    bundle = build_golden_corpus(n_days=50)
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, max_documents=4))
    est = NewsGraphCovarianceEstimator(
        DeterministicTestModel(), context=ctx, shrinkage_to_empirical=shrinkage
    )
    cov = est.estimate(bundle.market_data).to_numpy()
    assert np.allclose(cov, cov.T, atol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(cov))) >= -1e-10


def test_ips_translator_and_semantic_feature_publisher() -> None:
    bundle = build_golden_corpus(n_days=60)
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))
    translator = IPSConstraintTranslator(
        DeterministicTestModel(),
        base_schema=IPSConstraintSchema(
            max_annual_volatility=0.30, max_asset_weight=0.40
        ),
        context=ctx,
    )
    tightened = translator.translate(bundle.market_data, memo="Elevated macro risk")
    assert (tightened.max_annual_volatility or 1.0) <= 0.25
    assert tightened.max_asset_weight <= 0.35
    cert = translator.to_risk_certificate(tightened)
    assert cert.max_asset_weight == tightened.max_asset_weight

    pub = SemanticFeaturePublisher()
    idx = bundle.market_data.prices.index
    sent = pd.DataFrame(0.2, index=idx[-10:], columns=bundle.market_data.prices.columns)
    enriched = pub.publish(
        bundle.market_data,
        sentiment=sent,
        belief_at_risk=pd.Series(0.05, index=idx[-10:]),
        shift_lag=1,
    )
    assert "agent_sentiment" in enriched.features
    assert "agent_belief_at_risk" in enriched.features
    assert enriched.features["agent_sentiment"].shape == bundle.market_data.prices.shape


def test_translators_per_asset_fallbacks_cache_and_strict() -> None:
    import pytest
    from pyalloq_agents.config import FallbackPolicy
    from pyalloq_agents.errors import FallbackReason, ProviderError
    from pyalloq_agents.pit.cache import ReplayCache
    from pyalloq_agents.pit.documents import DocumentCorpus
    from pyalloq_agents.translators import (
        IPSConstraintTranslator,
        LLMBlackLittermanViews,
        NewsGraphCovarianceEstimator,
        OrdinalEntropyRankingViews,
    )

    bundle = build_golden_corpus(n_days=75)
    data = bundle.market_data

    # 1. LLMBlackLittermanViews batch_mode="per_asset" + empty corpus fallback + strict=True
    ctx_per = AgentRunContext(gate=PiTContextGate(bundle.corpus))
    bl_per = LLMBlackLittermanViews(
        DeterministicTestModel(), context=ctx_per, batch_mode="per_asset", n_samples=1
    )
    P_per, q_per, om_per = bl_per.generate(data)
    assert len(P_per) == len(data.assets)
    assert len(q_per) == len(P_per)
    assert np.all(np.diag(om_per.to_numpy()) >= bl_per.omega_floor)
    tau_cal = LLMBlackLittermanViews.calibrate_tau_init(
        [om_per], [data.prices.pct_change().dropna().cov()]
    )
    assert 1e-4 <= tau_cal <= 1.0

    ctx_empty = AgentRunContext(gate=PiTContextGate(DocumentCorpus()))
    bl_empty = LLMBlackLittermanViews(DeterministicTestModel(), context=ctx_empty)
    P_e, q_e, _ = bl_empty.generate(data)
    assert len(q_e) == len(P_e)

    # 1b. NewsGraph & BL fail-safe with failing adapter (non-strict logs fallback)
    bad = DeterministicTestModel(fail_with=FallbackReason.PROVIDER_ERROR)
    ctx_fail = AgentRunContext(
        gate=PiTContextGate(bundle.corpus), fallback=FallbackPolicy(strict=False)
    )
    P_f, q_f, _ = LLMBlackLittermanViews(bad, context=ctx_fail, n_samples=1).generate(
        data
    )
    assert len(q_f) == len(P_f)
    assert len(ctx_fail.get_ledger().records) >= 1

    ctx_strict = AgentRunContext(
        gate=PiTContextGate(bundle.corpus), fallback=FallbackPolicy(strict=True)
    )
    with pytest.raises(ProviderError):
        LLMBlackLittermanViews(bad, context=ctx_strict, n_samples=1).generate(data)

    # 2. NewsGraphCovarianceEstimator empty corpus + ReplayCache + strict + async
    ng_empty = NewsGraphCovarianceEstimator(DeterministicTestModel(), context=ctx_empty)
    cov_e = ng_empty.estimate(data)
    assert cov_e.shape == (10, 10)
    assert np.allclose(cov_e.to_numpy(), cov_e.to_numpy().T, atol=1e-10)
    assert ng_empty.estimate_cost(data, n_rebalances=2).calls >= 0

    cache = ReplayCache(":memory:", mode="read_through")
    ctx_c = AgentRunContext(
        gate=PiTContextGate(bundle.corpus, max_documents=4), cache=cache
    )
    ng1 = NewsGraphCovarianceEstimator(DeterministicTestModel(), context=ctx_c)
    ng1.estimate(data)
    # Async extraction on uncached fresh instance hits _aextract_doc too
    ng_async = NewsGraphCovarianceEstimator(
        DeterministicTestModel(),
        context=AgentRunContext(gate=PiTContextGate(bundle.corpus, max_documents=3)),
    )
    adj_a = asyncio.run(ng_async.aextract_adjacency(data))
    assert adj_a.shape == (10, 10)
    m2 = DeterministicTestModel()
    ng2 = NewsGraphCovarianceEstimator(
        m2,
        context=AgentRunContext(
            gate=PiTContextGate(bundle.corpus, max_documents=4), cache=cache
        ),
    )
    ng2.estimate(data)
    assert m2.call_count == 0  # served entirely from shared ReplayCache
    cache.close()

    with pytest.raises(ProviderError):
        NewsGraphCovarianceEstimator(bad, context=ctx_strict).estimate(data)

    # 3. OrdinalEntropyRankingViews adjacent mode + async + empty + strict
    ord_adj = OrdinalEntropyRankingViews(
        DeterministicTestModel(), context=ctx_per, ranking_mode="adjacent"
    )
    assert ord_adj.estimate_cost(data).calls >= 1
    assert len(ord_adj.build_views(data)) >= 1
    views_async = asyncio.run(ord_adj.abuild_views(data))
    assert len(views_async) >= 1
    with pytest.raises(ProviderError):
        OrdinalEntropyRankingViews(bad, context=ctx_strict).build_views(data)

    # 4. IPSConstraintTranslator empty memo, async & strict error
    ips_safe = IPSConstraintTranslator(
        bad, context=AgentRunContext(gate=PiTContextGate(bundle.corpus))
    )
    assert ips_safe.translate(data, memo="") == ips_safe.base_schema
    assert asyncio.run(ips_safe.atranslate(data, memo="")) == ips_safe.base_schema
    with pytest.raises(ProviderError):
        IPSConstraintTranslator(bad, context=ctx_strict).translate(data, memo="tighten")
