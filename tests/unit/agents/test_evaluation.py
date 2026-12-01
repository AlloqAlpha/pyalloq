"""Tests for TradeLens, CBS, Ledoit-Wolf stats, diagnostics, controls, and stress suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_agents.committees import SpecialistSpec
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation import (
    AdversarialStressRunner,
    CBSThresholdEvaluator,
    CounterfactualPerturbationTester,
    EqualWeightBaseline,
    LeaveOneOutAblator,
    MonteCarloNullEvaluator,
    NoNewsCorpus,
    ShuffledNewsCorpus,
    SimpleEmpiricalCovEstimator,
    SimpleMeanReturnEstimator,
    TradeLensCostAccountant,
    apply_holm_bonferroni,
    compute_cross_sectional_icir,
    compute_expected_calibration_error,
    compute_nnls_specialist_attribution,
    ledoit_wolf_sharpe_diff,
    run_agent_backtest,
)
from pyalloq_agents.evaluation.ledger import AuditLedger
from pyalloq_agents.models.testing import DeterministicTestModel
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.testing.golden_corpus import build_golden_corpus
from pyalloq_agents.translators import LLMBlackLittermanViews
from pyalloq_backtest.benchmark import BacktestTracker
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_core.results import BacktestResult


def test_tradelens_and_cbs_accounting() -> None:
    dates = pd.bdate_range("2025-01-01", periods=40)
    mkt_r = pd.Series(0.0005, index=dates)
    dyn_gross = pd.Series(0.0012, index=dates)
    costs = pd.Series(0.0001, index=dates)
    dyn_net = dyn_gross - costs
    w_df = pd.DataFrame(0.5, index=dates, columns=["A", "B"])

    agent_res = BacktestResult(
        name="Agent",
        returns=dyn_net,
        weights=w_df,
        tear_sheet=pd.DataFrame(),
        gross_returns=dyn_gross,
        costs=costs,
        turnover=pd.Series(0.1, index=dates),
    )
    base_res = BacktestResult(
        name="Base",
        returns=pd.Series(0.0008, index=dates),
        weights=w_df,
        tear_sheet=pd.DataFrame(),
        gross_returns=pd.Series(0.0008, index=dates),
    )
    ledger = AuditLedger()
    ledger.append(component="BL", model_id="gpt-4o-mini", cost_usd=12.50)

    rep = TradeLensCostAccountant().evaluate(
        agent_result=agent_res,
        market_returns=mkt_r,
        base_selection_result=base_res,
        ledger=ledger,
        n_rebalances=4,
    )
    assert np.isclose(
        rep.p_sys_return + rep.p_asset_return + rep.p_timing_return,
        rep.gross_total_return,
        atol=1e-10,
    )
    assert len(rep.aum_tier_table) == 4
    # Larger AUM has lower LLM bps drag
    drags = rep.aum_tier_table["llm_drag_bps"].to_numpy()
    assert drags[0] > drags[-1]

    cbs_ok = CBSThresholdEvaluator().evaluate(
        expected_improvement_bps=20.0, half_spread_bps=5.0
    )
    cbs_bad = CBSThresholdEvaluator().evaluate(
        expected_improvement_bps=8.0, half_spread_bps=5.0
    )
    assert cbs_ok.coordination_worthwhile is True
    assert cbs_bad.coordination_worthwhile is False


def test_diagnostics_counterfactual_mc_icir_nnls_ece_and_controls() -> None:
    bundle = build_golden_corpus(n_days=120)
    data = bundle.market_data

    # Counterfactual perturbation flips headline polarity & flips planted BL view direction
    cf_corpus = CounterfactualPerturbationTester.perturb_corpus(bundle.corpus)
    ctx_orig = AgentRunContext(gate=PiTContextGate(bundle.corpus))
    ctx_cf = AgentRunContext(gate=PiTContextGate(cf_corpus))
    bl_orig = LLMBlackLittermanViews(
        DeterministicTestModel(), context=ctx_orig, n_samples=1
    )
    bl_cf = LLMBlackLittermanViews(
        DeterministicTestModel(), context=ctx_cf, n_samples=1
    )
    _, q_orig, _ = bl_orig.generate(data)
    _, q_cf, _ = bl_cf.generate(data)
    flip_rep = CounterfactualPerturbationTester.compare_series(q_orig, q_cf)
    assert flip_rep.n_assets > 0
    assert flip_rep.flip_rate > 0.0

    # Monte Carlo null evaluator
    ew_r = data.prices.pct_change().mean(axis=1).dropna()
    mc_res = MonteCarloNullEvaluator(n_draws=60, seed=42).evaluate(
        data, observed_returns=ew_r
    )
    assert 0.0 <= mc_res.percentile_rank <= 1.0

    # IC/ICIR & NNLS & ECE
    rets_df = data.prices.pct_change().dropna()
    ic_ser, mean_ic, icir = compute_cross_sectional_icir(
        rets_df, rets_df.shift(-1).dropna()
    )
    assert isinstance(ic_ser, pd.Series) and np.isfinite(mean_ic) and np.isfinite(icir)

    spec_df = pd.DataFrame({"s1": ew_r * 0.6, "s2": ew_r * 0.4}, index=ew_r.index)
    regs = pd.Series(
        ["calm" if i % 2 == 0 else "stress" for i in range(len(ew_r))], index=ew_r.index
    )
    nnls_df = compute_nnls_specialist_attribution(spec_df, ew_r, regimes=regs)
    assert len(nnls_df) == 2
    assert np.isclose(
        float(nnls_df["s1"].iloc[0] + nnls_df["s2"].iloc[0]), 1.0, atol=1e-4
    )

    # Edge cases for diagnostics helpers
    empty_ic, m_ic, icir_v = compute_cross_sectional_icir(
        pd.DataFrame(), pd.DataFrame()
    )
    assert empty_ic.empty and m_ic == 0.0 and icir_v == 0.0
    assert compute_expected_calibration_error([], []) == 0.0

    ece = compute_expected_calibration_error(
        [0.9, 0.9, 0.2, 0.2], [True, True, False, False]
    )
    assert ece < 0.25

    # Controls
    assert len(NoNewsCorpus.build()) == 0
    shuf = ShuffledNewsCorpus.build(bundle.corpus, seed=9)
    assert len(shuf) == len(bundle.corpus)
    specs = [
        SpecialistSpec("A", "ollama:m1"),
        SpecialistSpec("B", "ollama:m2"),
        SpecialistSpec("C", "ollama:m3"),
    ]
    assert len(LeaveOneOutAblator.generate_ablations(specs)) == 3


def test_ledoit_wolf_sharpe_diff_and_stress_runner() -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-01", periods=150)
    ra = pd.Series(rng.normal(0.003, 0.01, size=150), index=dates)
    rb = pd.Series(rng.normal(-0.001, 0.01, size=150), index=dates)
    res = ledoit_wolf_sharpe_diff(ra, rb)
    assert res.diff > 0.0
    assert res.p_value < 0.05
    adj = apply_holm_bonferroni({"vs_b": res})
    assert adj["vs_b"].significant is True

    bundle = build_golden_corpus(n_days=90)
    stress = AdversarialStressRunner().run(
        bundle.market_data,
        view_generator_factory=lambda ctx: LLMBlackLittermanViews(
            DeterministicTestModel(), context=ctx, n_samples=1
        ),
        base_allocator=EqualWeightBaseline(),
    )
    assert stress.passed is True


def test_run_agent_backtest_cadence_warning_and_tracker() -> None:
    bundle = build_golden_corpus(n_days=160)
    with BacktestTracker.session(reset=True, restore_on_exit=True) as tracker:
        pipe = StrategyPipeline(
            allocator=EqualWeightBaseline(),
            returns_estimator=SimpleMeanReturnEstimator(),
            cov_estimator=SimpleEmpiricalCovEstimator(),
        )
        with pytest.warns(UserWarning):
            res = run_agent_backtest(
                pipe,
                bundle.market_data,
                rebalance_freq="D",
                name="DailyAgent",
            )
        assert res.name == "DailyAgent"
        assert "agent_audit" in res.metadata
        assert tracker.n_trials == 1


@pytest.mark.slow
def test_slow_ledoit_wolf_null_calibration() -> None:
    rng = np.random.default_rng(777)
    rejections = 0
    n_trials = 200
    for _ in range(n_trials):
        ra = rng.normal(0.0004, 0.01, size=252)
        rb = rng.normal(0.0004, 0.01, size=252)
        res = ledoit_wolf_sharpe_diff(ra, rb)
        if res.p_value < 0.05:
            rejections += 1
    rate = rejections / n_trials
    assert 0.02 <= rate <= 0.09
