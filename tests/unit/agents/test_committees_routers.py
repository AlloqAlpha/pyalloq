"""Tests for BoundedDebateGraph, Contest/Retrieval Meta-Routers, Regime, Controller & Safety."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st
from pyalloq_agents.committees import (
    BoundedDebateGraph,
    DebateViewGenerator,
    SpecialistSpec,
    compute_multi_agent_jsd,
)
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation.baselines import EqualWeightBaseline
from pyalloq_agents.models.testing import DeterministicTestModel, ScriptedModel
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.routers import (
    BayesianLLMRegimeDetector,
    ContestWeightingMetaStrategy,
    DrawdownCircuitBreakerAllocator,
    InverseVolSafeAllocator,
    RegimeStateActionController,
    RetrievalLLMMetaStrategy,
    SignedTrustSafetyWrapper,
)
from pyalloq_agents.schemas.debate import AnalystProposal, AssetDistribution
from pyalloq_agents.schemas.ips import IPSConstraintSchema
from pyalloq_agents.schemas.routers import ContestJudgeScores, RetrievalExpertScores
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_core.data import MarketData


@given(
    p1=st.floats(min_value=0.05, max_value=0.90),
    p2=st.floats(min_value=0.05, max_value=0.90),
)
@settings(max_examples=30)
def test_property_multi_agent_jsd_bounds_and_symmetry(p1: float, p2: float) -> None:
    d1 = AssetDistribution(
        ticker="A", bearish=p1, neutral=(1.0 - p1) / 2, bullish=(1.0 - p1) / 2
    )
    d2 = AssetDistribution(
        ticker="A", bearish=p2, neutral=(1.0 - p2) / 2, bullish=(1.0 - p2) / 2
    )
    prop1 = AnalystProposal(role="r1", distributions=[d1])
    prop2 = AnalystProposal(role="r2", distributions=[d2])
    jsd_12 = compute_multi_agent_jsd([prop1, prop2], ["A"])
    jsd_21 = compute_multi_agent_jsd([prop2, prop1], ["A"])
    assert 0.0 <= jsd_12 <= np.log(2.0) + 1e-9
    assert np.isclose(jsd_12, jsd_21, atol=1e-12)


def test_bounded_debate_graph_jsd_sycophancy_modes_and_views() -> None:
    bundle = build_golden_corpus(n_days=90)
    data = bundle.market_data
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))

    # 1. Standard heterogeneous debate -> DebateViewGenerator
    specs = [
        SpecialistSpec(
            role="Fundamental",
            model=DeterministicTestModel(
                model_id="m_l", model_family="llama", bias=0.05
            ),
        ),
        SpecialistSpec(
            role="Technical",
            model=DeterministicTestModel(
                model_id="m_q", model_family="qwen", bias=-0.05
            ),
        ),
    ]
    graph = BoundedDebateGraph(
        specs,
        context=ctx,
        max_rounds=1,
        include_adversarial_diversifier=True,
        sector_peer_stage=True,
    )
    res = graph.run(data)
    assert len(res.rounds) <= 2
    res_a = asyncio.run(graph.arun(data))
    assert res_a.snapshot_hash == res.snapshot_hash

    vg = DebateViewGenerator(graph)
    P, Q, Om = vg.generate(data)
    assert P.shape[1] == 10 and np.all(np.diag(Om.to_numpy()) > 0) and len(Q) == len(P)

    # 2. Forced sycophancy collapse: diverse Round-0 collapses to identical Round-1
    r0_bull = AnalystProposal(
        role="Bull",
        distributions=[
            AssetDistribution(
                ticker="ALPHA",
                bearish=0.05,
                neutral=0.10,
                bullish=0.85,
                expected_return=0.20,
            )
        ],
    )
    r0_bear = AnalystProposal(
        role="Bear",
        distributions=[
            AssetDistribution(
                ticker="ALPHA",
                bearish=0.85,
                neutral=0.10,
                bullish=0.05,
                expected_return=-0.20,
            )
        ],
    )
    collapsed = AnalystProposal(
        role="Collapsed",
        distributions=[
            AssetDistribution(
                ticker="ALPHA",
                bearish=0.33,
                neutral=0.34,
                bullish=0.33,
                expected_return=0.0,
            )
        ],
    )

    m_bull = ScriptedModel(
        [r0_bull, collapsed, collapsed], model_id="sb", model_family="llama"
    )
    m_bear = ScriptedModel(
        [r0_bear, collapsed, collapsed], model_id="sr", model_family="qwen"
    )
    g_rev = BoundedDebateGraph(
        [SpecialistSpec("Bull", m_bull), SpecialistSpec("Bear", m_bear)],
        context=AgentRunContext(gate=PiTContextGate(bundle.corpus)),
        max_rounds=1,
        jsd_retention_floor=0.5,
        on_collapse="revert_round0",
    )
    res_rev = g_rev.run(data)
    assert res_rev.sycophancy_detected is True
    assert res_rev.reverted_to_round0 is True

    # Contradiction-prompt mode recovers when retry restores dispersion!
    m_b2 = ScriptedModel(
        [r0_bull, collapsed, r0_bull], model_id="sb2", model_family="llama"
    )
    m_r2 = ScriptedModel(
        [r0_bear, collapsed, r0_bear], model_id="sr2", model_family="qwen"
    )
    g_cp = BoundedDebateGraph(
        [SpecialistSpec("Bull", m_b2), SpecialistSpec("Bear", m_r2)],
        context=AgentRunContext(gate=PiTContextGate(bundle.corpus)),
        max_rounds=1,
        jsd_retention_floor=0.5,
        on_collapse="contradiction_prompt",
    )
    res_cp = g_cp.run(data)
    assert res_cp.sycophancy_detected is True
    assert res_cp.reverted_to_round0 is False
    assert res_cp.rounds[-1].action_taken == "contradiction_prompt_recovered"


def test_contest_and_retrieval_meta_strategies() -> None:
    rng = np.random.default_rng(11)
    # Expert 0 has strong positive drift, Expert 1 has negative drift
    e0 = rng.normal(0.002, 0.01, size=60)
    e1 = rng.normal(-0.001, 0.01, size=60)
    exp_mat = np.column_stack([e0, e1])

    contest = ContestWeightingMetaStrategy()
    w_c = contest.compute_meta_weights(exp_mat)
    assert np.isclose(np.sum(w_c), 1.0)
    assert w_c[0] > w_c[1]

    # With optional blinded LLM judge
    judge_model = ScriptedModel([ContestJudgeScores(expert_scores=[4.8, 1.5])])
    contest_j = ContestWeightingMetaStrategy(judge=judge_model)
    w_cj = contest_j.compute_meta_weights(exp_mat)
    assert w_cj[0] > w_cj[1]

    # RetrievalLLMMetaStrategy: extreme utility 99.0 is clamped to empirical bounds!
    ret_model = ScriptedModel([RetrievalExpertScores(expert_utilities=[99.0, -99.0])])
    retrieval = RetrievalLLMMetaStrategy(
        ret_model, episode_length=10, switching_margin=0.5
    )
    w_ret = retrieval.compute_meta_weights(exp_mat)
    assert np.isclose(np.sum(w_ret), 1.0)
    assert retrieval.last_clamped_utilities_ is not None
    assert np.max(retrieval.last_clamped_utilities_) < 1.0

    # Switching margin suppresses churn when large
    w_hold = retrieval.compute_meta_weights(
        exp_mat, current_meta_weights=np.array([0.4, 0.6])
    )
    assert np.allclose(w_hold, [0.4, 0.6])
    assert retrieval.last_switched_ is False


def test_bayesian_regime_detector_and_state_action_controller() -> None:
    bundle = build_golden_corpus(n_days=90)
    data = bundle.market_data
    model = DeterministicTestModel()
    ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus))

    det_zero = BayesianLLMRegimeDetector(model, context=ctx, tempering_eta=0.0)
    state_zero = det_zero.detect(data)
    assert model.call_count == 0
    assert state_zero.metadata["belief_at_risk"] == 0.0

    det = BayesianLLMRegimeDetector(model, context=ctx, tempering_eta=0.5)
    state = det.detect(data)
    assert model.call_count == 1
    assert state.metadata["belief_at_risk"] >= 0.0
    assert np.isclose(float(state.current_probs.sum()), 1.0, atol=1e-6)
    # Second detect on same snapshot hits sparse cache -> 0 new calls!
    _ = det.detect(data, refit=False)
    assert model.call_count == 1

    # State-action controller switches cleanly & respects IPS bounds
    ctrl = RegimeStateActionController(
        regime_detector=det,
        calm_allocator=EqualWeightBaseline(),
        stress_allocator=InverseVolSafeAllocator(),
        base_ips=IPSConstraintSchema(max_asset_weight=0.40),
    )
    out = ctrl.allocate(data)
    assert np.all(out.weights.to_numpy() <= 0.40 + 1e-6)
    assert "state_action_controller" in out.metadata


@given(w_raw=st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=5, max_size=5))
@settings(max_examples=20)
def test_property_signed_trust_feasible_reverse_and_polarity_flip(
    w_raw: list[float],
) -> None:
    assets = ["A", "B", "C", "D", "E"]
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2025-01-01", periods=40)
    rets = rng.normal(0.0005, 0.01, size=(40, 5))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets
    )
    data = MarketData(prices=prices, assets=assets)

    wrapper = SignedTrustSafetyWrapper(EqualWeightBaseline(), horizon_window=15)
    w_arr = np.array(w_raw, dtype=np.float64)
    rev = wrapper._feasible_reverse(w_arr)
    assert np.all(rev >= -1e-9)
    assert np.isclose(np.sum(rev), 1.0, atol=1e-6)

    res = wrapper.allocate(data)
    assert np.isclose(float(res.weights.sum()), 1.0, atol=1e-6)
    assert float(res.weights.min()) >= -1e-9

    # Drawdown circuit breaker test
    crash_prices = prices.copy()
    crash_prices.iloc[-10:] = (
        crash_prices.iloc[-10:] * np.linspace(1.0, 0.60, 10)[:, None]
    )
    cb = DrawdownCircuitBreakerAllocator(
        EqualWeightBaseline(), max_trailing_drawdown=0.10
    )
    cb_res = cb.allocate(MarketData(prices=crash_prices, assets=assets))
    assert cb.last_triggered_ is True
    assert cb_res.metadata["circuit_breaker_triggered"] is True
