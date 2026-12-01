"""End-to-End 3-Stage Size-Invariant World-Model Training Pipeline (Pillars 3 & 4)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyalloq_backtest.costs import BaseCostModel, FlatBpsCostModel
from pyalloq_core.data import MarketData, ScenarioMarketData
from pyalloq_core.interfaces import BaseAllocator

from pyalloq.dl.dataset import UniverseSubsampler
from pyalloq.dl.estimators.e2e.deep_allocator import DeepAllocator
from pyalloq.dl.estimators.e2e.models.set_policy import (
    MandateHeadType,
    MarketJEPAPolicy,
    SetTransformerPolicyNet,
)
from pyalloq.dl.layers.set_transformer import (
    NormStyle,
    SetBlockType,
    TemporalEncoderType,
)
from pyalloq.dl.world_models.jepa import MarketJEPA
from pyalloq.dl.world_models.pretrainer import (
    JEPAPretrainer,
    JEPAPretrainResult,
    _extract_market_tensor_and_mask,
    _run_feature_pipeline,
)
from pyalloq.rl.agents.sb3_wrapper import SB3PortfolioAgent
from pyalloq.rl.allocator import RLAllocator
from pyalloq.rl.envs.pomdp_env import POMDPPortfolioEnv
from pyalloq.rl.rewards.functions import BaseRewardFunction, DifferentialSharpeReward
from pyalloq.rl.trajectory import DeepHedgingTrajectoryTrainer, TrajectoryObjective


@dataclass
class ThreeStageTrainingResult:
    """Artifacts and training diagnostics produced by :class:`ThreeStageWorldModelPipeline`."""

    jepa: MarketJEPA
    policy: SetTransformerPolicyNet
    rl_agent: SB3PortfolioAgent | None
    stage1_result: JEPAPretrainResult
    stage2_loss_history: list[float]
    stage3_reward_history: list[float]
    checkpoint_path: Path | None = None


class ThreeStageWorldModelPipeline:
    """
    Unified 3-Stage Size-Invariant World-Model Pipeline:
      - **Stage 1 (World-Model Pretraining)**: Multi-horizon ``MarketJEPA`` (``ISAB_m + PMA_1``
        + mask-aware ``VICRegLoss``) pretrained strictly within-sample on ``train_data`` and
        optional ``ScenarioMarketData`` stress paths.
      - **Stage 2 (Trajectory / DFL Fine-Tuning)**: Transfers ``context_encoder`` into
        ``MarketJEPAPolicy`` (``SetTransformerPolicyNet.from_jepa``) and unrolls pathwise
        net-of-cost optimization in ``DeepHedgingTrajectoryTrainer`` with ``TorchCostAdapter``.
      - **Stage 3 (Actor-Critic RL Fine-Tuning)**: Fine-tunes the shared ``PMA_1`` critic
        and Masked Dirichlet actor in ``POMDPPortfolioEnv`` with GAE(lambda), critic warmup,
        and active-subspace KL anchoring back to Stage 2 weights.
    """

    def __init__(
        self,
        *,
        lookback_window: int = 20,
        hidden_dim: int = 32,
        num_heads: int = 4,
        num_inds: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_ssmax: bool = True,
        block_type: SetBlockType = "isab",
        temporal_type: TemporalEncoderType = "lstm",
        norm_style: NormStyle = "pre",
        directed_delay: bool = False,
        # Stage 1
        jepa_epochs: int = 5,
        horizons: Sequence[int] = (1, 3, 5),
        jepa_lr: float = 1e-3,
        ema_decay_start: float = 0.99,
        ema_decay_end: float = 0.999,
        universe_subsampler: UniverseSubsampler | None = None,
        # Stage 2
        mandate: MandateHeadType = "masked_dirichlet",
        max_weight: float = 0.25,
        include_cash: bool = False,
        trajectory_epochs: int = 5,
        trajectory_horizon: int = 8,
        trajectory_objective: TrajectoryObjective = "entropic",
        trajectory_lr: float = 1e-3,
        risk_aversion: float = 2.0,
        cost_model: BaseCostModel | None = None,
        backbone_warmup_epochs: int = 1,
        backbone_lr_scale: float = 0.2,
        # Stage 3
        run_stage3: bool = True,
        rl_timesteps: int = 128,
        rl_lr: float = 5e-4,
        rl_gamma: float = 0.99,
        gae_lambda: float = 0.95,
        critic_warmup_steps: int = 32,
        kl_anchor_coeff: float = 0.05,
        reward_function: BaseRewardFunction | None = None,
        batch_size: int = 16,
        allow_zero_pad_scenarios: bool = False,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.lookback_window = max(2, int(lookback_window))
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_inds = int(num_inds)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.use_ssmax = bool(use_ssmax)
        self.block_type: SetBlockType = block_type
        self.temporal_type: TemporalEncoderType = temporal_type
        self.norm_style: NormStyle = norm_style
        self.directed_delay = bool(directed_delay)

        self.jepa_epochs = max(1, int(jepa_epochs))
        self.horizons = tuple(sorted({max(1, int(h)) for h in horizons}))
        self.jepa_lr = float(jepa_lr)
        self.ema_decay_start = float(ema_decay_start)
        self.ema_decay_end = float(ema_decay_end)
        self.universe_subsampler = universe_subsampler

        self.mandate: MandateHeadType = mandate
        self.max_weight = float(max_weight)
        self.include_cash = bool(include_cash)
        self.trajectory_epochs = max(1, int(trajectory_epochs))
        self.trajectory_horizon = max(1, int(trajectory_horizon))
        self.trajectory_objective: TrajectoryObjective = trajectory_objective
        self.trajectory_lr = float(trajectory_lr)
        self.risk_aversion = float(risk_aversion)
        self.cost_model: BaseCostModel = cost_model or FlatBpsCostModel(bps=10.0)
        self.backbone_warmup_epochs = max(0, int(backbone_warmup_epochs))
        self.backbone_lr_scale = float(backbone_lr_scale)

        self.run_stage3 = bool(run_stage3)
        self.rl_timesteps = max(8, int(rl_timesteps))
        self.rl_lr = float(rl_lr)
        self.rl_gamma = float(rl_gamma)
        self.gae_lambda = float(gae_lambda)
        self.critic_warmup_steps = max(0, int(critic_warmup_steps))
        self.kl_anchor_coeff = max(0.0, float(kl_anchor_coeff))
        self.reward_function: BaseRewardFunction = (
            reward_function or DifferentialSharpeReward()
        )

        self.batch_size = max(1, int(batch_size))
        self.allow_zero_pad_scenarios = bool(allow_zero_pad_scenarios)
        self.device = device
        self.seed = int(seed)

    def fit(
        self,
        train_data: MarketData,
        *,
        scenario_data: ScenarioMarketData | None = None,
        feature_pipeline: Any | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> ThreeStageTrainingResult:
        """
        Execute Stage 1 (JEPA) -> Stage 2 (Trajectory) -> Stage 3 (PPO RL) strictly
        within ``train_data`` boundaries.
        """
        eff_train = train_data
        if feature_pipeline is not None and not train_data.features:
            eff_train = _run_feature_pipeline(feature_pipeline, train_data)

        x_probe, _, _, _ = _extract_market_tensor_and_mask(eff_train, allow_ragged=True)
        n_features = int(x_probe.shape[-1])

        # Stage 1: Multi-Horizon Market-JEPA Pretraining
        jepa = MarketJEPA(
            n_features=n_features,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_inds=self.num_inds,
            num_layers=self.num_layers,
            dropout=self.dropout,
            ema_decay=self.ema_decay_start,
            use_ssmax=self.use_ssmax,
            block_type=self.block_type,
            temporal_type=self.temporal_type,
            norm_style=self.norm_style,
            directed_delay=self.directed_delay,
            max_horizon=max(self.horizons),
        )
        pretrainer = JEPAPretrainer(
            jepa,
            lookback_window=self.lookback_window,
            horizons=self.horizons,
            batch_size=self.batch_size,
            lr=self.jepa_lr,
            ema_decay_start=self.ema_decay_start,
            ema_decay_end=self.ema_decay_end,
            universe_subsampler=self.universe_subsampler,
            feature_pipeline=feature_pipeline,
            feature_warmup_window=self.lookback_window,
            allow_zero_pad_scenarios=self.allow_zero_pad_scenarios,
            device=self.device,
            seed=self.seed,
        )
        stage1_res = pretrainer.fit(
            eff_train, scenario_data=scenario_data, epochs=self.jepa_epochs
        )

        # Stage 2: Weight Handoff + Pathwise Differentiable Trajectory Optimization
        policy = MarketJEPAPolicy.from_jepa(
            jepa,
            mandate=self.mandate,
            max_weight=self.max_weight,
            include_cash=self.include_cash,
            dropout=self.dropout,
            freeze_backbone=False,
        )
        traj_trainer = DeepHedgingTrajectoryTrainer(
            policy=policy,
            horizon=self.trajectory_horizon,
            lookback_window=self.lookback_window,
            risk_aversion=self.risk_aversion,
            lr=self.trajectory_lr,
            device=self.device,
            cost_model=self.cost_model,
            objective=self.trajectory_objective,
            backbone_warmup_epochs=self.backbone_warmup_epochs,
            backbone_lr_scale=self.backbone_lr_scale,
            feature_pipeline=feature_pipeline,
            allow_zero_pad_scenarios=self.allow_zero_pad_scenarios,
        )
        stage2_losses = traj_trainer.fit_on_market_data(
            eff_train, epochs=self.trajectory_epochs, batch_size=self.batch_size
        )

        # Stage 3: Actor-Critic PPO Fine-Tuning inside POMDPPortfolioEnv
        rl_agent: SB3PortfolioAgent | None = None
        stage3_rewards: list[float] = []
        if self.run_stage3:
            env_input = (
                MarketData(prices=eff_train.prices)
                if feature_pipeline is not None and not train_data.features
                else eff_train
            )
            env = POMDPPortfolioEnv(
                scenario_data=env_input,
                feature_pipeline=(
                    feature_pipeline
                    if (feature_pipeline is not None and not train_data.features)
                    else None
                ),
                lookback_window=self.lookback_window,
                include_cash=self.include_cash,
                projection_mode="dirichlet",
                cost_model=self.cost_model,
                reward_function=self.reward_function,
                include_tradability_mask=True,
            )
            rl_agent = SB3PortfolioAgent(
                env=env,
                policy_net=policy,
                learning_rate=self.rl_lr,
                gamma=self.rl_gamma,
                hidden_dim=self.hidden_dim,
                device=self.device,
                seed=self.seed,
                gae_lambda=self.gae_lambda,
                critic_warmup_steps=self.critic_warmup_steps,
                kl_anchor_coeff=self.kl_anchor_coeff,
            )
            rl_agent.fit(
                total_timesteps=self.rl_timesteps,
                rollout_Horizon=min(32, self.rl_timesteps),
                ppo_epochs=2,
            )
            stage3_rewards = list(rl_agent.training_reward_history)

        saved_ckpt: Path | None = None
        if checkpoint_path is not None:
            saved_ckpt = policy.save_checkpoint(
                checkpoint_path,
                metadata={
                    "lookback_window": self.lookback_window,
                    "horizons": list(self.horizons),
                    "stage1_final_loss": stage1_res.loss_history[-1],
                    "stage2_final_loss": stage2_losses[-1],
                },
            )

        return ThreeStageTrainingResult(
            jepa=jepa,
            policy=policy,
            rl_agent=rl_agent,
            stage1_result=stage1_res,
            stage2_loss_history=stage2_losses,
            stage3_reward_history=stage3_rewards,
            checkpoint_path=saved_ckpt,
        )

    def to_allocator(
        self,
        trained: ThreeStageTrainingResult | SetTransformerPolicyNet,
        *,
        use_rl_allocator: bool = False,
        lookback_window: int | None = None,
        regime_gate: Any | None = None,
    ) -> BaseAllocator:
        """Convert trained policy into a plug-and-play ``DeepAllocator`` or ``RLAllocator``."""
        policy = (
            trained.policy if isinstance(trained, ThreeStageTrainingResult) else trained
        )
        lb = lookback_window if lookback_window is not None else self.lookback_window
        if use_rl_allocator:
            return RLAllocator(
                policy=policy,
                lookback_window=lb,
                include_cash=policy.include_cash,
                regime_gate=regime_gate,
                device=self.device,
            )
        return DeepAllocator(
            model=policy,
            lookback_window=lb,
            device=self.device,
        )


__all__ = ["ThreeStageTrainingResult", "ThreeStageWorldModelPipeline"]
