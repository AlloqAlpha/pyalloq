"""Offline example: Unified 3-Stage Size-Invariant World-Model Pipeline (JEPA -> DeepHedging -> PPO RL)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseReturnEstimator
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_features import FeaturePipeline, LogSignatureTransformer
from pyalloq_simulation import ReactionDiffusionGenerator

from pyalloq.dl import MarketJEPAPolicy, ThreeStageWorldModelPipeline


class _TrailingMeanReturn(BaseReturnEstimator):
    def fit(self, data: MarketData) -> _TrailingMeanReturn:
        return self

    def estimate(self, data: MarketData, **kwargs: object) -> pd.Series:
        return data.prices.pct_change().dropna().mean() * 252.0


def main() -> None:
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2023-01-03", periods=160)
    assets = ["EQ_US", "EQ_EU", "EQ_EM", "BONDS", "GOLD"]
    rets = rng.normal([0.0005, 0.0004, 0.0003, 0.00015, 0.0002], 0.011, size=(160, 5))
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=assets
    )
    raw_data = MarketData(prices=prices)

    # Strict PiT split: train Stages 1–3 only on the initial 90-day train window
    train_raw = raw_data.slice_time(dates[89])
    feat_pipe = FeaturePipeline().add(LogSignatureTransformer(window=10))
    scen_gen = ReactionDiffusionGenerator()
    scen_gen.fit(train_raw)
    stress_scenarios = scen_gen.generate(n_paths=3, horizon=40)

    pipeline = ThreeStageWorldModelPipeline(
        lookback_window=14,
        hidden_dim=24,
        num_heads=2,
        num_inds=4,
        num_layers=1,
        jepa_epochs=3,
        horizons=(1, 3),
        mandate="masked_dirichlet",
        trajectory_epochs=3,
        trajectory_horizon=5,
        cost_model=FlatBpsCostModel(bps=10.0),
        backbone_warmup_epochs=1,
        rl_timesteps=48,
        critic_warmup_steps=16,
        kl_anchor_coeff=0.05,
    )

    with tempfile.TemporaryDirectory(prefix="pyalloq_3stage_") as tmp_str:
        ckpt_path = Path(tmp_str) / "market_jepa_3stage.pt"
        res = pipeline.fit(
            train_raw,
            scenario_data=stress_scenarios,
            feature_pipeline=feat_pipe,
            checkpoint_path=ckpt_path,
        )
        print(
            f"Stage 1 losses : {[round(v, 4) for v in res.stage1_result.loss_history]}"
        )
        print(f"Stage 2 losses : {[round(v, 4) for v in res.stage2_loss_history]}")
        print(f"Stage 3 rewards: {[round(v, 4) for v in res.stage3_reward_history]}")
        print(f"Provenance     : {res.policy.stage_provenance}")

        reloaded = MarketJEPAPolicy.load_checkpoint(ckpt_path)
        full_md = feat_pipe.run(raw_data)

        alloc = pipeline.to_allocator(reloaded)
        wf = WalkForwardEngine(
            pipeline=StrategyPipeline(
                allocator=alloc, returns_estimator=_TrailingMeanReturn()
            ),
            splitter=RollingWindowSplitter(lookback_window=90),
            cost_model=FlatBpsCostModel(bps=10.0),
            rebalance_freq="ME",
            track_trial=False,
        ).run(full_md)
        print(
            f"OOS Walk-Forward Sharpe={wf.tear_sheet.loc['sharpe_ratio'].iloc[0]:.3f}, "
            f"TotalReturn={wf.tear_sheet.loc['total_return'].iloc[0]:.2%}"
        )


if __name__ == "__main__":
    main()
