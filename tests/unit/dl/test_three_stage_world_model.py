"""Comprehensive offline tests for Pillars 3 & 4 Unified 3-Stage World-Model Pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_backtest.costs import AlmgrenChrissCostModel
from pyalloq_core.data import MarketData, ScenarioMarketData
from pyalloq_core.interfaces import BaseReturnEstimator
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_features import BaseFeatureTransformer, FeaturePipeline

from pyalloq import build_unified_arena
from pyalloq.dl import (
    ConstrainedSpatioTemporalAttentionNet,
    ConvTransformerAllocator,
    JEPADataset,
    JEPAPretrainer,
    MarketJEPA,
    MarketJEPAPolicy,
    SetTransformerPolicyNet,
    ThreeStageWorldModelPipeline,
    UniverseSubsampler,
)
from pyalloq.dl.policy import BasePolicyNetwork
from pyalloq.rl import (
    DeepHedgingTrajectoryTrainer,
    POMDPPortfolioEnv,
    RLAllocator,
    SB3PortfolioAgent,
)
from pyalloq.rl.agents.sb3_wrapper import _masked_dirichlet_kl_divergence


def _make_market_data(
    n_days: int = 120,
    n_assets: int = 5,
    seed: int = 11,
    include_volume: bool = False,
) -> MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    cols = [f"A{i}" for i in range(n_assets)]
    rets = rng.normal(0.0005, 0.012, size=(n_days, n_assets))
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols
    )
    feats: dict[str, pd.DataFrame] = {}
    if include_volume:
        feats["volume"] = pd.DataFrame(
            rng.uniform(5e5, 2e6, size=(n_days, n_assets)),
            index=dates,
            columns=cols,
        )
    return MarketData(prices=prices, features=feats)


class _DummyMeanReturnEst(BaseReturnEstimator):
    def fit(self, data: MarketData) -> _DummyMeanReturnEst:
        return self

    def estimate(self, data: MarketData, **kwargs: object) -> pd.Series:
        rets = data.prices.pct_change().dropna()
        return (
            (rets.mean() * 252.0)
            if not rets.empty
            else pd.Series(0.0, index=data.assets)
        )


class _RollingVolTransformer(BaseFeatureTransformer):
    def __init__(self, window: int = 10) -> None:
        self.window = window

    def transform(self, data: MarketData) -> MarketData:
        vol = data.prices.pct_change().rolling(self.window).std()
        feats = dict(data.features or {})
        feats[f"rolling_vol_{self.window}"] = vol
        return MarketData(prices=data.prices, features=feats)


def test_jepa_multi_horizon_mask_intersection_and_gradients() -> None:
    torch.manual_seed(7)
    jepa = MarketJEPA(
        n_features=2,
        hidden_dim=16,
        num_heads=2,
        num_inds=4,
        num_layers=1,
        max_horizon=8,
    )
    B, L, N, F = 3, 10, 6, 2
    x_ctx = torch.randn(B, L, N, F)
    # Asset 4 IPOs at h=1, Asset 2 delists at h=2
    x_tgts = torch.randn(B, 2, L, N, F)
    m_ctx = torch.tensor([[True, True, True, True, False, True]] * B)
    m_t1 = torch.tensor([[True, True, True, True, True, True]] * B)
    m_t2 = torch.tensor([[True, True, False, True, True, True]] * B)
    t_masks = torch.stack([m_t1, m_t2], dim=1)

    loss = jepa.compute_multi_horizon_loss(
        x_ctx,
        x_tgts,
        horizons=(1, 3),
        mask=m_ctx,
        target_masks=t_masks,
    )
    assert torch.isfinite(loss)
    loss.backward()

    # Context encoder & predictor must receive gradients; target_encoder must remain frozen
    ctx_grads = [p.grad for p in jepa.context_encoder.parameters() if p.requires_grad]
    pred_grads = [p.grad for p in jepa.predictor.parameters() if p.requires_grad]
    assert any(g is not None and torch.abs(g).sum() > 0 for g in ctx_grads)
    assert any(g is not None and torch.abs(g).sum() > 0 for g in pred_grads)
    assert all(not p.requires_grad for p in jepa.target_encoder.parameters())

    # Perturbing padded asset features outside context mask must not alter loss
    jepa.eval()
    x_ctx_pert = x_ctx.clone()
    x_ctx_pert[:, :, 4, :] = 1e5
    with torch.no_grad():
        loss_eval = jepa.compute_multi_horizon_loss(
            x_ctx, x_tgts, horizons=(1, 3), mask=m_ctx, target_masks=t_masks
        )
        loss_pert = jepa.compute_multi_horizon_loss(
            x_ctx_pert, x_tgts, horizons=(1, 3), mask=m_ctx, target_masks=t_masks
        )
    assert torch.isclose(loss_eval, loss_pert, atol=1e-5)


def test_jepa_dataset_scenario_warmup_feature_parity_and_guard() -> None:
    md_raw = _make_market_data(n_days=80, n_assets=4, seed=21)
    fp = FeaturePipeline().add(_RollingVolTransformer(window=10))
    md_fe = fp.run(md_raw)

    rng = np.random.default_rng(22)
    scen_rets = rng.normal(0.0, 0.015, size=(2, 35, 4))
    scen_prices = 100.0 * np.exp(np.cumsum(scen_rets, axis=1))
    scen_data = ScenarioMarketData(
        prices=scen_prices,
        returns=scen_rets,
        asset_names=md_raw.assets,
    )

    # Guard triggers when historical F > 1 and no feature_pipeline provided
    with pytest.raises(ValueError, match="feature_pipeline"):
        JEPADataset(md_fe, scenario_data=scen_data, lookback_window=10, horizons=(1, 3))

    # Splicing historical tail warms up rolling volatility cleanly across boundary
    ds = JEPADataset(
        md_fe,
        scenario_data=scen_data,
        lookback_window=10,
        horizons=(1, 3),
        feature_pipeline=fp,
        feature_warmup_window=15,
    )
    assert ds.n_features == 2
    x_ctx, x_tgts, m_ctx, m_tgts = ds[-1]
    assert x_ctx.shape == (10, 4, 2)
    assert x_tgts.shape == (2, 10, 4, 2)
    assert m_ctx.all() and m_tgts.all()
    assert torch.isfinite(x_ctx).all()

    jepa = MarketJEPA(
        n_features=2, hidden_dim=16, num_heads=2, num_inds=4, num_layers=1
    )
    pretrainer = JEPAPretrainer(
        jepa,
        lookback_window=10,
        horizons=(1, 3),
        batch_size=8,
        ema_decay_start=0.95,
        ema_decay_end=0.99,
        universe_subsampler=UniverseSubsampler(min_assets=3, random_state=5),
        feature_pipeline=fp,
        feature_warmup_window=15,
    )
    res = pretrainer.fit(md_fe, scenario_data=scen_data, epochs=2)
    assert len(res.loss_history) == 2
    assert all(np.isfinite(x) for x in res.loss_history)
    assert res.ema_decay_history[-1] == pytest.approx(0.99, abs=1e-4)


def test_from_jepa_cross_cardinality_mdfp_and_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    jepa = MarketJEPA(
        n_features=2, hidden_dim=16, num_heads=2, num_inds=4, num_layers=1
    )
    policy = MarketJEPAPolicy.from_jepa(
        jepa,
        mandate="mdfp",
        mdfp_horizon=3,
        mdfp_max_iter=8,
        freeze_backbone=True,
    )
    assert policy.stage_provenance == ["stage1_jepa"]
    assert all(not p.requires_grad for p in policy.backbone.parameters())

    # Freeze/unfreeze + parameter groups
    policy.unfreeze_backbone()
    assert all(p.requires_grad for p in policy.backbone.parameters())
    groups = policy.parameter_groups(base_lr=1e-3, backbone_lr_scale=0.1)
    assert len(groups) == 2
    assert groups[0]["lr"] == pytest.approx(1e-4)

    # Size invariance: train shape N=5 vs test shape N=9, plus ragged mask + gradient through MDFP
    x5 = torch.randn(2, 12, 5, 2)
    w5 = policy(x5)
    assert w5.shape == (2, 5)
    assert torch.allclose(w5.sum(dim=-1), torch.ones(2), atol=1e-4)

    x9 = torch.randn(2, 12, 9, 2)
    mask9 = torch.ones((2, 9), dtype=torch.bool)
    mask9[:, 7:] = False
    w9 = policy(x9, mask=mask9)
    assert w9.shape == (2, 9)
    assert torch.allclose(w9[:, 7:], torch.zeros((2, 2)), atol=1e-6)
    assert torch.allclose(w9.sum(dim=-1), torch.ones(2), atol=1e-4)

    # Verify MDFP fixed-point gradient flow reaches backbone
    w9.pow(2).sum().backward()
    bb_grads = [p.grad for p in policy.backbone.parameters() if p.requires_grad]
    assert any(g is not None and torch.abs(g).sum() > 0 for g in bb_grads)

    # Self-describing checkpoint round-trip
    ckpt = policy.save_checkpoint(tmp_path / "jepa_policy.pt", metadata={"run": "test"})
    loaded = MarketJEPAPolicy.load_checkpoint(ckpt)
    assert isinstance(loaded, SetTransformerPolicyNet)
    assert loaded.stage_provenance == ["stage1_jepa"]
    assert loaded.checkpoint_metadata_["run"] == "test"
    policy.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(policy(x5), loaded(x5), atol=1e-5)

    # CSTAN legacy net satisfies BasePolicyNetwork contract
    cstan = ConstrainedSpatioTemporalAttentionNet(
        n_features=2, hidden_dim=16, num_heads=2
    )
    assert isinstance(cstan, BasePolicyNetwork)
    wc = cstan(x9, w_current=torch.full((2, 9), 1.0 / 9.0), mask=mask9)
    assert wc.shape == (2, 9)
    assert torch.allclose(wc[:, 7:], torch.zeros((2, 2)), atol=1e-6)


def test_stage2_trajectory_trainer_features_delisting_cash_and_objectives() -> None:
    md_vol = _make_market_data(n_days=60, n_assets=4, seed=31, include_volume=True)
    # 1. Verify 4D features + cash sleeve (N+1) + TorchCostAdapter(AlmgrenChriss) + all 4 objectives
    for obj in ("entropic", "evar", "sharpe", "cvar"):
        policy = SetTransformerPolicyNet(
            n_features=2,
            hidden_dim=16,
            num_heads=2,
            num_inds=4,
            num_layers=1,
            mandate="masked_dirichlet",
            include_cash=True,
        )
        trainer = DeepHedgingTrajectoryTrainer(
            policy=policy,
            horizon=4,
            lookback_window=8,
            cost_model=AlmgrenChrissCostModel(portfolio_aum=1e6),
            objective=obj,  # type: ignore[arg-type]
            backbone_warmup_epochs=1,
            backbone_lr_scale=0.25,
        )
        losses = trainer.fit_on_market_data(md_vol, epochs=2, batch_size=8)
        assert len(losses) == 2
        assert all(np.isfinite(v) for v in losses)
        assert "stage2_trajectory" in policy.stage_provenance

    # 2. Edge Case 3: Mid-trajectory delisting conserves wealth & charges liquidation cost
    policy_no_cash = SetTransformerPolicyNet(
        n_features=1,
        hidden_dim=16,
        num_heads=2,
        num_inds=4,
        num_layers=1,
        mandate="capped_simplex",
        max_weight=1.0,
    )
    trainer_flat = DeepHedgingTrajectoryTrainer(
        policy=policy_no_cash,
        horizon=3,
        lookback_window=5,
        cost_model=FlatBpsCostModel(
            bps=100.0
        ),  # 1% cost makes liquidation charge obvious
    )
    scen = torch.zeros(
        (1, 8, 3, 1), dtype=torch.float32
    )  # Zero asset returns -> any loss = TC!
    masks = torch.ones((1, 8, 3), dtype=torch.bool)
    # Asset 2 delists right after initial rebalance s=0
    masks[:, 5:, 2] = False
    w_init = torch.tensor(
        [[0.0, 0.0, 1.0]]
    )  # 100% concentrated in asset 2 before delisting!
    loss_delist = trainer_flat.compute_trajectory_loss(scen, w_init=w_init, masks=masks)
    assert torch.isfinite(loss_delist)
    # Liquidating 100% of asset 2 + buying active assets gives turnover = 2.0 -> cost ~ 2% > 0
    assert float(loss_delist.item()) > 0.005


def test_stage3_rl_gae_kl_invariance_and_rl_allocator() -> None:
    md = _make_market_data(n_days=70, n_assets=4, seed=41)

    # Edge Case 4: Masked Dirichlet KL ignores arbitrary dummy concentrations on padded slots
    ap1 = torch.tensor([[3.0, 2.0, 5.0, 99.0]])
    ap2 = torch.tensor([[3.0, 2.0, 5.0, 0.01]])
    aq = torch.tensor([[2.0, 2.5, 4.0, 42.0]])
    m_full = torch.tensor([[True, True, True, False]])
    kl1 = _masked_dirichlet_kl_divergence(ap1, aq, m_full)
    kl2 = _masked_dirichlet_kl_divergence(ap2, aq, m_full)
    assert torch.isclose(kl1, kl2, atol=1e-6)
    assert torch.allclose(
        _masked_dirichlet_kl_divergence(aq, aq, m_full), torch.zeros(1), atol=1e-6
    )

    # Stage 3 on SetTransformerPolicyNet with GAE, critic warmup, and KL anchor
    env = POMDPPortfolioEnv(
        scenario_data=md,
        lookback_window=10,
        include_cash=True,
        projection_mode="dirichlet",
        include_tradability_mask=True,
    )
    pol = SetTransformerPolicyNet(
        n_features=1,
        hidden_dim=16,
        num_heads=2,
        num_inds=4,
        num_layers=1,
        mandate="masked_dirichlet",
        include_cash=True,
    )
    agent = SB3PortfolioAgent(
        env=env,
        policy_net=pol,
        gae_lambda=0.92,
        critic_warmup_steps=16,
        kl_anchor_coeff=0.1,
    )
    agent.fit(total_timesteps=32, rollout_Horizon=16, ppo_epochs=2)
    assert "stage3_rl" in pol.stage_provenance
    assert len(agent.training_reward_history) >= 2

    # Generic BasePolicyNetwork (ConvTransformerAllocator) adapted seamlessly into SB3PortfolioAgent + RLAllocator
    cstan = ConvTransformerAllocator(n_features=1, d_model=16, num_heads=2, num_inds=4)
    env_nc = POMDPPortfolioEnv(
        scenario_data=md,
        lookback_window=10,
        include_cash=False,
        include_tradability_mask=True,
    )
    agent_gen = SB3PortfolioAgent(env=env_nc, policy_net=cstan, gae_lambda=0.95)
    agent_gen.fit(total_timesteps=24, rollout_Horizon=12, ppo_epochs=1)

    alloc = RLAllocator(policy=cstan, lookback_window=10)
    opt = alloc.allocate(md)
    assert opt.weights.sum() == pytest.approx(1.0, abs=1e-4)


def test_end_to_end_three_stage_pipeline_and_arena(tmp_path: Path) -> None:
    md_raw = _make_market_data(n_days=140, n_assets=4, seed=55)
    fp = FeaturePipeline().add(_RollingVolTransformer(window=8))
    train_slice = md_raw.slice_time(md_raw.prices.index[89])

    pipe = ThreeStageWorldModelPipeline(
        lookback_window=12,
        hidden_dim=16,
        num_heads=2,
        num_inds=4,
        num_layers=1,
        jepa_epochs=2,
        horizons=(1, 2),
        trajectory_epochs=2,
        trajectory_horizon=4,
        backbone_warmup_epochs=1,
        rl_timesteps=24,
        critic_warmup_steps=8,
        kl_anchor_coeff=0.05,
        mandate="masked_dirichlet",
        include_cash=False,
    )
    ckpt_file = tmp_path / "three_stage.pt"
    result = pipe.fit(
        train_slice,
        feature_pipeline=fp,
        checkpoint_path=ckpt_file,
    )
    assert ckpt_file.exists()
    assert result.policy.stage_provenance == [
        "stage1_jepa",
        "stage2_trajectory",
        "stage3_rl",
    ]

    # Backtest out-of-sample with WalkForwardEngine
    md_full_fe = fp.run(md_raw)
    alloc = pipe.to_allocator(result, use_rl_allocator=True)
    strat = StrategyPipeline(
        allocator=alloc,
        returns_estimator=_DummyMeanReturnEst(),
    )
    bt = WalkForwardEngine(
        pipeline=strat,
        splitter=RollingWindowSplitter(lookback_window=60),
        rebalance_freq="ME",
        track_trial=False,
    ).run(md_full_fe)
    assert len(bt.returns.dropna()) > 10

    # Unified Benchmark Arena with include_world_model=True
    arena = build_unified_arena(
        md_raw,
        include_classical=True,
        include_mpc=False,
        include_agents=False,
        include_world_model=True,
        splitter=RollingWindowSplitter(lookback_window=60),
        rebalance_freq="ME",
    )
    arena_res = arena.run(md_raw)
    assert "MarketJEPA_3Stage" in arena_res.leaderboard.index
