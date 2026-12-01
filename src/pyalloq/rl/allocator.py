from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult

from pyalloq.dl.policy import BasePolicyNetwork
from pyalloq.rl.agents.base import BaseRLAgent
from pyalloq.rl.envs.pomdp_env import POMDPPortfolioEnv, ProjectionMode
from pyalloq.rl.envs.portfolio_env import PortfolioGymEnv
from pyalloq.rl.thermodynamics import WassersteinRegimeGate


class SB3CompatiblePolicy(Protocol):
    """Protocol matching Stable-Baselines3 (`PPO`, `SAC`, `DDPG`, `TD3`, `A2C`) and `BaseRLAgent` models."""

    def predict(
        self,
        observation: Any,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, Any]: ...


class RLAllocator(BaseAllocator):
    """
    Reinforcement Learning & Unified ``BasePolicyNetwork`` Portfolio Allocator.

    Supports:
    1. **Any unified ``BasePolicyNetwork``** (``MarketJEPAPolicy``, ``SetTransformerPolicyNet``,
       ``ConvTransformerAllocator``, ``TrajectoryPolicyNet``, ``UnifiedE2EPolicyNetwork``),
       extracting 4D ``(1, L, N, F)`` features, PiT ``mask``, ``w_current``, and optional cash sleeve;
    2. A ``BaseRLAgent`` / ``SB3PortfolioAgent`` trained on ``POMDPPortfolioEnv``; OR
    3. Any Stable-Baselines3 / FinRL agent trained on ``PortfolioGymEnv``.

    Optionally applies the ``WassersteinRegimeGate`` during inference to dampen or halt
    excessive frictional turnover.
    """

    def __init__(
        self,
        policy: BasePolicyNetwork | BaseRLAgent | SB3CompatiblePolicy,
        lookback_window: int = 20,
        feature_pipeline: Any | None = None,
        use_pomdp_obs: bool = False,
        include_cash: bool = False,
        projection_mode: ProjectionMode = "softmax",
        regime_gate: WassersteinRegimeGate | None = None,
        device: str = "cpu",
        tickers: list[str] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        self.policy = policy
        self.lookback_window = lookback_window
        self.feature_pipeline = feature_pipeline
        self.use_pomdp_obs = use_pomdp_obs
        self.include_cash = include_cash
        self.projection_mode: ProjectionMode = projection_mode
        self.regime_gate = regime_gate
        self.device = device
        self.last_cash_weight_: float = 0.0

    def _build_4d_tensor_and_mask(
        self,
        data: MarketData,
        tickers: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
        n_assets = len(tickers)
        raw_prices_win = data.prices[tickers].iloc[-self.lookback_window :]
        raw_rets_win = (
            data.prices[tickers]
            .pct_change(fill_method=None)
            .iloc[-self.lookback_window :]
        )
        if len(raw_rets_win) < self.lookback_window:
            pad_len = self.lookback_window - len(raw_rets_win)
            pad_df = pd.DataFrame(
                0.0, index=range(pad_len), columns=raw_rets_win.columns
            )
            returns_df = pd.concat(
                [pad_df, raw_rets_win.fillna(0.0)], ignore_index=True
            )
            active_mask_np = np.isfinite(
                data.prices[tickers].iloc[-1].to_numpy(dtype=np.float64)
            )
        else:
            active_mask_np = (
                raw_prices_win.notna().all(axis=0).to_numpy(dtype=bool)
                & np.isfinite(raw_prices_win.to_numpy(dtype=np.float64)).all(axis=0)
                & raw_rets_win.notna().all(axis=0).to_numpy(dtype=bool)
            )
            returns_df = raw_rets_win.fillna(0.0)

        if not active_mask_np.any():
            active_mask_np = np.ones(n_assets, dtype=bool)
        mask_t = torch.tensor(
            active_mask_np, dtype=torch.bool, device=self.device
        ).unsqueeze(0)

        tensor_list = [
            torch.tensor(returns_df.to_numpy(dtype=np.float32)).unsqueeze(-1)
        ]
        if data.features is not None:
            for df_feat in data.features.values():
                if (
                    df_feat.shape[1] == 1
                    and n_assets > 1
                    and df_feat.columns[0] not in tickers
                ):
                    col_ser = (
                        df_feat.iloc[:, 0]
                        .reindex(returns_df.index)
                        .ffill()
                        .bfill()
                        .fillna(0.0)
                    )
                    feat_np = col_ser.to_numpy(dtype=np.float32)[:, None].repeat(
                        n_assets, axis=1
                    )
                else:
                    feat_window = (
                        df_feat.reindex(index=returns_df.index, columns=tickers)
                        .ffill()
                        .fillna(0.0)
                    )
                    feat_np = feat_window.to_numpy(dtype=np.float32)
                tensor_list.append(
                    torch.tensor(feat_np, dtype=torch.float32).unsqueeze(-1)
                )

        x_t = torch.cat(tensor_list, dim=-1).unsqueeze(0).to(self.device)
        return x_t, mask_t, returns_df

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if not self.tickers and data.assets:
            self.tickers = list(data.assets)
        tickers = list(data.prices.columns)
        n_assets = len(tickers)

        returns_df = data.prices.pct_change().fillna(0.0)

        if current_weights is not None:
            w_curr_np = (
                current_weights.reindex(tickers)
                .fillna(1.0 / n_assets)
                .to_numpy(dtype=np.float32)
            )
            w_sum = float(w_curr_np.sum())
            if w_sum > 1e-12 and not self.include_cash:
                w_curr_np = w_curr_np / w_sum
        else:
            denom = n_assets + (1 if self.include_cash else 0)
            w_curr_np = np.full(n_assets, 1.0 / denom, dtype=np.float32)

        cash_weight = float(max(0.0, 1.0 - float(np.sum(w_curr_np))))

        if isinstance(self.policy, BasePolicyNetwork):
            self.policy.eval()
            with torch.no_grad():
                x_t, mask_t, _ = self._build_4d_tensor_and_mask(data, tickers)
                w_t = torch.tensor(
                    w_curr_np, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                pol_any: Any = self.policy
                try:
                    w_raw = pol_any(x_t, w_current=w_t, mask=mask_t)
                except TypeError:
                    try:
                        w_raw = pol_any(x_t, w_current=w_t)
                    except TypeError:
                        w_raw = pol_any(x_t)
                w_out_full = w_raw.squeeze(0).cpu().numpy()
            if len(w_out_full) == n_assets + 1:
                cash_weight = float(w_out_full[-1])
                w_out = w_out_full[:n_assets]
            else:
                w_out = w_out_full[:n_assets]
            self.last_cash_weight_ = cash_weight
        elif self.use_pomdp_obs or isinstance(self.policy, BaseRLAgent):
            pomdp_env = POMDPPortfolioEnv(
                scenario_data=data,
                feature_pipeline=self.feature_pipeline,
                lookback_window=self.lookback_window,
                include_cash=self.include_cash,
                projection_mode=self.projection_mode,
            )
            pomdp_env.current_step = len(data.prices)
            pomdp_env.current_weights = w_curr_np.astype(np.float64)
            pomdp_env.cash_reserve = cash_weight
            obs_dict = pomdp_env._get_obs_dict()
            raw_action, _ = self.policy.predict(obs_dict, deterministic=True)
            w_out, cash_weight = pomdp_env.project_action(
                raw_action, deterministic=True
            )
            self.last_cash_weight_ = float(cash_weight)
        else:
            env = PortfolioGymEnv(
                data=data,
                lookback_window=self.lookback_window,
                use_thermodynamic_gate=False,
            )
            env.current_step = len(data.prices)
            env.current_weights = w_curr_np.astype(np.float64)
            obs = env._get_observation()
            raw_action, _ = self.policy.predict(obs, deterministic=True)
            w_out = PortfolioGymEnv.project_action_to_simplex(raw_action)
            self.last_cash_weight_ = 0.0

        target_series = pd.Series(w_out, index=tickers, name="weights", dtype=float)
        metadata: dict[str, Any] = {
            "policy_type": type(self.policy).__name__,
            "cash_reserve": cash_weight,
        }

        if self.regime_gate is not None:
            target_series, diag = self.regime_gate.gate_weights(
                target_weights=target_series,
                current_weights=current_weights,
                returns=returns_df,
            )
            metadata.update(
                {
                    "wasserstein_distance": diag.wasserstein_distance,
                    "carnot_efficiency": diag.carnot_efficiency,
                    "damping_factor": diag.damping_factor,
                    "should_halt_rebalance": diag.should_halt_rebalance,
                }
            )

        return OptimizationResult(
            weights=target_series,
            status="OPTIMAL_RL_POLICY",
            metadata=metadata,
        )
