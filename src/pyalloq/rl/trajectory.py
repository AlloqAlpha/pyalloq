from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from pyalloq_backtest.costs import BaseCostModel
from pyalloq_core.data import MarketData, ScenarioMarketData
from torch import nn

from pyalloq.dl.costs import TorchCostAdapter
from pyalloq.dl.policy import BasePolicyNetwork
from pyalloq.dl.world_models.pretrainer import (
    _extract_market_tensor_and_mask,
    _run_feature_pipeline,
)

TrajectoryObjective = Literal["entropic", "evar", "sharpe", "cvar"]


class TrajectoryPolicyNet(BasePolicyNetwork):
    """
    Deep Hedging Recurrent Policy Network pi_theta(s_t, w_{t^-}) -> w_t in Delta^N
    (Buehler et al. 2019; Research Section 8.1).

    Processes the sequential market state together with the pre-trade drifted weights w_{t^-}
    so the policy explicitly learns the multi-period no-trade zone around current holdings.
    """

    def __init__(
        self,
        n_assets: int,
        lookback_window: int = 20,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.lookback_window = lookback_window
        input_dim = n_assets + lookback_window * n_assets
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_assets),
        )

    def forward(
        self,
        return_window: torch.Tensor,
        w_current: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        return_window : torch.Tensor
            Recent asset return window of shape (B, L, N, F), (B, L, N), or (B, L * N).
        w_current : torch.Tensor, optional
            Pre-trade drifted weights of shape (B, N). Defaults to uniform 1 / N.
        mask : torch.Tensor, optional
            Optional boolean tradability mask of shape (B, N).

        Returns
        -------
        torch.Tensor
            Target portfolio weights w_t on the simplex of shape (B, N).
        """
        if return_window.dim() == 4:
            return_window = return_window[:, :, :, 0]
        B = return_window.shape[0]
        if w_current is None:
            w_current = torch.full(
                (B, self.n_assets),
                1.0 / self.n_assets,
                device=return_window.device,
                dtype=return_window.dtype,
            )
        elif w_current.dim() == 1:
            w_current = w_current.unsqueeze(0).expand(B, self.n_assets)

        flat_ret = return_window.reshape(B, -1)
        x = torch.cat([w_current, flat_ret], dim=-1)
        logits = self.net(x)
        log_prior = torch.log(w_current.clamp(min=1e-6))
        total_logits = log_prior + logits
        if mask is not None:
            m_bool = mask.to(device=total_logits.device, dtype=torch.bool)
            if m_bool.dim() == 1:
                m_bool = m_bool.unsqueeze(0).expand(B, self.n_assets)
            total_logits = total_logits.masked_fill(~m_bool, -1e4)
            w = torch.softmax(total_logits, dim=-1) * m_bool.to(
                dtype=total_logits.dtype
            )
            denom = w.sum(dim=-1, keepdim=True)
            m_f = m_bool.to(dtype=w.dtype)
            n_act = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            return torch.where(denom > 1e-12, w / denom.clamp(min=1e-12), m_f / n_act)
        return torch.softmax(total_logits, dim=-1)


class DeepHedgingTrajectoryTrainer:
    """
    Stage 2 Pathwise Trajectory Trainer for Deep Hedging & Unified ``BasePolicyNetwork`` Control.

    Unrolls **any** ``BasePolicyNetwork`` (``MarketJEPAPolicy``, ``SetTransformerPolicyNet``,
    ``ConvTransformerAllocator``, ``TrajectoryPolicyNet``, ``UnifiedE2EPolicyNetwork``) across
    4D ``(B, L + H, N, F)`` feature windows and ragged ``tradability_mask`` sequences:
    - Evaluates exact friction parity via optional ``TorchCostAdapter(cost_model)`` (e.g.,
      ``AlmgrenChrissCostModel`` or ``FlatBpsCostModel``).
    - Conserves wealth under mid-trajectory delistings by charging full liquidation cost on
      ``w_target[:, delisted] = 0 - w_curr[:, delisted]`` and routing notional into active
      assets / optional ``(N + 1)`` cash sleeve.
    - Supports ``"entropic"``, ``"evar"``, ``"sharpe"``, and ``"cvar"`` objectives, plus
      ``backbone_warmup_epochs`` and ``backbone_lr_scale`` for Stage 1 -> Stage 2 JEPA transfer.
    """

    def __init__(
        self,
        policy: BasePolicyNetwork | nn.Module,
        horizon: int = 10,
        lookback_window: int | None = None,
        transaction_cost_bps: float = 10.0,
        risk_aversion: float = 2.0,
        lr: float = 1e-3,
        device: str = "cpu",
        *,
        cost_model: BaseCostModel | None = None,
        objective: TrajectoryObjective = "entropic",
        cvar_alpha: float = 0.05,
        risk_free_rate: float = 0.0,
        backbone_warmup_epochs: int = 0,
        backbone_lr_scale: float = 1.0,
        allow_ragged: bool = True,
        feature_pipeline: Any | None = None,
        allow_zero_pad_scenarios: bool = False,
    ) -> None:
        self.device = device
        self.policy = policy.to(self.device)
        self.horizon = max(1, int(horizon))
        self.lookback_window = int(
            lookback_window
            if lookback_window is not None
            else getattr(self.policy, "lookback_window", 20)
        )
        self.tc_rate = float(transaction_cost_bps) / 10000.0
        self.cost_adapter: TorchCostAdapter | None = (
            TorchCostAdapter(cost_model).to(self.device)
            if cost_model is not None
            else None
        )
        self.risk_aversion = float(risk_aversion)
        self.lr = float(lr)
        self.objective: TrajectoryObjective = objective
        self.cvar_alpha = float(np.clip(cvar_alpha, 1e-3, 0.5))
        self.risk_free_daily = float(risk_free_rate) / 252.0
        self.backbone_warmup_epochs = max(0, int(backbone_warmup_epochs))
        self.backbone_lr_scale = float(backbone_lr_scale)
        self.allow_ragged = bool(allow_ragged)
        self.feature_pipeline = feature_pipeline
        self.allow_zero_pad_scenarios = bool(allow_zero_pad_scenarios)

        self.optimizer = self._build_optimizer()

    def _build_optimizer(self) -> torch.optim.Optimizer:
        param_groups_fn = getattr(self.policy, "parameter_groups", None)
        if callable(param_groups_fn) and abs(self.backbone_lr_scale - 1.0) > 1e-9:
            groups = param_groups_fn(self.lr, backbone_lr_scale=self.backbone_lr_scale)
            if groups:
                return torch.optim.Adam(groups)
        trainable = [p for p in self.policy.parameters() if p.requires_grad]
        if not trainable:
            trainable = list(self.policy.parameters())
        return torch.optim.Adam(trainable, lr=self.lr)

    def _call_policy(
        self,
        x_win: torch.Tensor,
        w_curr: torch.Tensor,
        mask_s: torch.Tensor | None,
    ) -> torch.Tensor:
        policy_any: Any = self.policy
        if mask_s is not None:
            try:
                return policy_any(x_win, w_current=w_curr, mask=mask_s)
            except TypeError:
                pass
        try:
            return policy_any(x_win, w_current=w_curr)
        except TypeError:
            try:
                return policy_any(x_win, w_curr)
            except TypeError:
                return policy_any(x_win)

    def _compute_transaction_cost(
        self,
        delta_w: torch.Tensor,
        volume_s: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.cost_adapter is None:
            return self.tc_rate * torch.abs(delta_w).sum(dim=-1)
        raw_cost = self.cost_adapter(delta_w, volume=volume_s)
        if raw_cost.dim() == 0:
            return raw_cost.expand(delta_w.shape[0])
        if raw_cost.dim() == 1:
            return raw_cost
        return raw_cost.sum(dim=-1)

    def _compute_objective_loss(self, path_returns: torch.Tensor) -> torch.Tensor:
        B = path_returns.shape[0]
        cum_return = path_returns.sum(dim=1)  # (B,)

        if self.objective == "sharpe":
            mean_r = path_returns.mean()
            std_r = path_returns.std(unbiased=False) + 1e-6
            return -mean_r / std_r * float(np.sqrt(252.0))

        if self.objective == "cvar":
            k_tail = max(1, int(math_ceil(self.cvar_alpha * B)))
            worst_k, _ = torch.topk(-cum_return, k=k_tail, largest=True)
            return worst_k.mean()

        if self.objective == "evar":
            z_grid = torch.tensor(
                [0.5, 1.0, 2.0, 5.0, 10.0],
                device=path_returns.device,
                dtype=path_returns.dtype,
            )
            log_alpha = float(np.log(self.cvar_alpha))
            bounds: list[torch.Tensor] = []
            for z_val in z_grid:
                scaled_z = torch.clamp(-z_val * cum_return, min=-20.0, max=20.0)
                mgf_term = (
                    torch.logsumexp(scaled_z, dim=0) - float(np.log(B)) - log_alpha
                )
                bounds.append(mgf_term / z_val)
            bounds_t = torch.stack(bounds)
            weights_soft = torch.softmax(-5.0 * bounds_t, dim=0)
            return (weights_soft * bounds_t).sum()

        # Default: entropic risk measure + path variance penalty
        gamma = self.risk_aversion
        scaled = torch.clamp(-gamma * cum_return, min=-20.0, max=20.0)
        entropic_loss = (torch.logsumexp(scaled, dim=0) - float(np.log(B))) / max(
            gamma, 1e-6
        )
        var_penalty = 0.5 * gamma * path_returns.var(dim=1, unbiased=False).mean()
        return entropic_loss + var_penalty

    def compute_trajectory_loss(
        self,
        scenarios: torch.Tensor,
        w_init: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        volumes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Unroll policy along trajectories of shape ``(B, L + H, N)`` or ``(B, L + H, N, F)``
        and compute pathwise net-of-cost objective loss.
        """
        if scenarios.dim() == 3:
            scen_4d = scenarios.unsqueeze(-1)
        elif scenarios.dim() == 4:
            scen_4d = scenarios
        else:
            raise ValueError(
                f"Expected 3D or 4D scenarios tensor, got shape {tuple(scenarios.shape)}."
            )

        B, T_total, N, _ = scen_4d.shape
        device = scen_4d.device
        dtype = scen_4d.dtype
        L = self.lookback_window
        H = T_total - L
        if H <= 0:
            raise ValueError(
                f"Trajectory length {T_total} must exceed lookback_window {L}."
            )

        mask_seq = (
            masks.to(device=device, dtype=torch.bool) if masks is not None else None
        )

        if w_init is not None:
            w_init_t = w_init.to(device=device, dtype=dtype)
            if w_init_t.dim() == 1:
                w_init_t = w_init_t.unsqueeze(0).expand(B, -1)
            w_curr = w_init_t[:, :N].clone()
            w_cash_curr = (
                w_init_t[:, N : N + 1].clone()
                if w_init_t.shape[-1] == N + 1
                else torch.zeros((B, 1), device=device, dtype=dtype)
            )
        else:
            if mask_seq is not None:
                m0_f = mask_seq[:, L - 1, :].to(dtype=dtype)
                n_act0 = m0_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                any0 = m0_f.sum(dim=-1, keepdim=True) > 0.5
                w_curr = torch.where(
                    any0, m0_f / n_act0, torch.zeros((B, N), device=device, dtype=dtype)
                )
            else:
                w_curr = torch.full((B, N), 1.0 / N, device=device, dtype=dtype)
            w_cash_curr = torch.zeros((B, 1), device=device, dtype=dtype)

        net_returns_list: list[torch.Tensor] = []

        for s in range(H):
            x_win = scen_4d[:, s : s + L, :, :]  # (B, L, N, F)
            r_next = torch.nan_to_num(scen_4d[:, s + L, :, 0], nan=0.0)  # (B, N)
            mask_s = mask_seq[:, s + L - 1, :] if mask_seq is not None else None
            vol_s = (
                volumes[:, s + L, :].to(device=device, dtype=dtype)
                if volumes is not None
                else None
            )

            w_target_raw = self._call_policy(x_win, w_curr, mask_s)
            has_cash = w_target_raw.shape[-1] == N + 1
            if has_cash:
                w_assets_raw = w_target_raw[:, :N]
                w_cash = w_target_raw[:, N : N + 1].clamp(min=0.0, max=1.0)
            else:
                w_assets_raw = w_target_raw
                w_cash = torch.zeros((B, 1), device=device, dtype=dtype)

            # Enforce ragged PiT mask while preserving wealth conservation across delistings
            if mask_s is not None:
                m_f = mask_s.to(dtype=dtype)
                any_active = m_f.sum(dim=-1, keepdim=True) > 0.5
                w_masked = w_assets_raw.clamp(min=0.0) * m_f
                if has_cash:
                    asset_mass = (1.0 - w_cash).clamp(min=0.0)
                    w_cash = torch.where(any_active, w_cash, torch.ones_like(w_cash))
                else:
                    asset_mass = torch.ones((B, 1), device=device, dtype=dtype)

                w_sum = w_masked.sum(dim=-1, keepdim=True)
                n_act = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                uniform_active = asset_mass * (m_f / n_act)
                scaled_active = w_masked * (asset_mass / w_sum.clamp(min=1e-12))
                w_assets = torch.where(
                    any_active,
                    torch.where(w_sum > 1e-12, scaled_active, uniform_active),
                    torch.zeros_like(w_masked),
                )
            else:
                w_assets = w_assets_raw

            # CRITICAL: compute turnover against UNMASKED previous w_curr so delistings
            # charge full liquidation transaction costs without silently losing wealth.
            delta_w = w_assets - w_curr
            tc = self._compute_transaction_cost(delta_w, vol_s)

            gross_ret = (w_assets * r_next).sum(dim=-1) + (
                w_cash.squeeze(-1) * self.risk_free_daily
            )
            net_ret = (1.0 - tc.clamp(max=0.99)) * (1.0 + gross_ret) - 1.0
            net_returns_list.append(net_ret)

            # Differentiable post-return weight drift w_{(s+1)^-}
            grown_assets = w_assets * (1.0 + r_next).clamp(min=1e-4)
            grown_cash = w_cash * (1.0 + self.risk_free_daily)
            total_wealth = (grown_assets.sum(dim=-1, keepdim=True) + grown_cash).clamp(
                min=1e-8
            )
            w_curr = grown_assets / total_wealth
            w_cash_curr = grown_cash / total_wealth

        _ = w_cash_curr
        path_returns = torch.stack(net_returns_list, dim=1)  # (B, H)
        return self._compute_objective_loss(path_returns)

    def _run_epochs(
        self,
        dataset_x: torch.Tensor,
        *,
        dataset_masks: torch.Tensor | None,
        dataset_volumes: torch.Tensor | None,
        epochs: int,
        batch_size: int,
    ) -> list[float]:
        loss_history: list[float] = []
        n_samples = dataset_x.shape[0]
        bs = max(1, min(int(batch_size), n_samples))

        freeze_fn = getattr(self.policy, "freeze_backbone", None)
        unfreeze_fn = getattr(self.policy, "unfreeze_backbone", None)

        if self.backbone_warmup_epochs > 0 and callable(freeze_fn):
            freeze_fn()
            self.optimizer = self._build_optimizer()

        self.policy.train()
        for ep in range(int(epochs)):
            if (
                self.backbone_warmup_epochs > 0
                and ep == self.backbone_warmup_epochs
                and callable(unfreeze_fn)
            ):
                unfreeze_fn()
                self.optimizer = self._build_optimizer()

            perm = torch.randperm(n_samples, device=self.device)
            epoch_losses: list[float] = []
            for start in range(0, n_samples, bs):
                batch_idx = perm[start : start + bs]
                b_x = dataset_x[batch_idx]
                b_m = dataset_masks[batch_idx] if dataset_masks is not None else None
                b_v = (
                    dataset_volumes[batch_idx] if dataset_volumes is not None else None
                )

                self.optimizer.zero_grad()
                loss = self.compute_trajectory_loss(b_x, masks=b_m, volumes=b_v)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
                self.optimizer.step()
                epoch_losses.append(float(loss.item()))

            loss_history.append(float(np.mean(epoch_losses)))

        if self.backbone_warmup_epochs > 0 and callable(unfreeze_fn):
            unfreeze_fn()

        self.policy.eval()
        record_stage = getattr(self.policy, "record_stage", None)
        if callable(record_stage):
            record_stage("stage2_trajectory")
        return loss_history

    def fit_on_market_data(
        self,
        data: MarketData,
        epochs: int = 20,
        batch_size: int = 16,
    ) -> list[float]:
        """
        Slice rolling 4D ``(L + H, N, F)`` feature & PiT mask trajectories from ``MarketData``
        and train ``self.policy``.
        """
        x_full, m_full, assets, _ = _extract_market_tensor_and_mask(
            data, allow_ragged=self.allow_ragged, dtype=torch.float32
        )
        t_obs = x_full.shape[0]
        seq_len = self.lookback_window + self.horizon
        if t_obs <= seq_len:
            raise ValueError(
                f"Need more than {seq_len} observations in MarketData, got {t_obs}."
            )

        x_wins = torch.stack(
            [x_full[i : i + seq_len] for i in range(t_obs - seq_len + 1)], dim=0
        ).to(self.device)
        m_wins = torch.stack(
            [m_full[i : i + seq_len] for i in range(t_obs - seq_len + 1)], dim=0
        ).to(self.device)

        vol_wins: torch.Tensor | None = None
        if data.features and "volume" in data.features:
            vol_df = (
                data.features["volume"]
                .reindex(index=data.prices.index[-t_obs:], columns=assets)
                .ffill()
                .fillna(1e6)
            )
            vol_t = torch.tensor(
                np.maximum(vol_df.to_numpy(dtype=np.float32), 1.0),
                dtype=torch.float32,
                device=self.device,
            )
            vol_wins = torch.stack(
                [vol_t[i : i + seq_len] for i in range(t_obs - seq_len + 1)], dim=0
            )

        return self._run_epochs(
            x_wins,
            dataset_masks=m_wins,
            dataset_volumes=vol_wins,
            epochs=epochs,
            batch_size=batch_size,
        )

    def fit_on_scenarios(
        self,
        scenario_data: ScenarioMarketData,
        epochs: int = 20,
        batch_size: int = 16,
    ) -> list[float]:
        """
        Train ``self.policy`` directly on synthetic paths in ``ScenarioMarketData`` ``(M, T, N)``
        (with optional 4D ``feature_pipeline`` extraction matching Stage 1).
        """
        import pandas as pd

        n_paths = scenario_data.n_paths
        asset_names = list(scenario_data.asset_names)
        expected_f = int(getattr(self.policy, "n_features", 1))
        path_tensors: list[torch.Tensor] = []
        path_masks: list[torch.Tensor] = []

        for p_idx in range(n_paths):
            scen_p = np.asarray(scenario_data.prices[p_idx], dtype=np.float64)
            scen_r = np.asarray(scenario_data.returns[p_idx], dtype=np.float64)
            if self.feature_pipeline is not None:
                dates = pd.bdate_range("2020-01-01", periods=scen_p.shape[0])
                md = _run_feature_pipeline(
                    self.feature_pipeline,
                    MarketData(
                        prices=pd.DataFrame(scen_p, index=dates, columns=asset_names)
                    ),
                )
                x_p, m_p, _, auto_warm = _extract_market_tensor_and_mask(
                    md, allow_ragged=True, dtype=torch.float32
                )
                if auto_warm > 0:
                    x_p = x_p[auto_warm:]
                    m_p = m_p[auto_warm:]
            elif scenario_data.features:
                ch = [scen_r]
                for ft in scenario_data.features.values():
                    arr = np.asarray(ft, dtype=np.float64)
                    if arr.ndim == 3 and arr.shape[0] == n_paths:
                        ch.append(np.nan_to_num(arr[p_idx], nan=0.0))
                x_p = torch.tensor(
                    np.nan_to_num(np.stack(ch, axis=-1), nan=0.0),
                    dtype=torch.float32,
                )
                m_p = torch.tensor(
                    np.isfinite(scen_p) & np.isfinite(scen_r), dtype=torch.bool
                )
            else:
                base = np.nan_to_num(scen_r[:, :, None], nan=0.0)
                if expected_f > 1:
                    if not self.allow_zero_pad_scenarios:
                        raise ValueError(
                            f"Policy expects F={expected_f} features, while ScenarioMarketData has F=1. "
                            "Supply `feature_pipeline` or set `allow_zero_pad_scenarios=True`."
                        )
                    pad = np.zeros((*base.shape[:-1], expected_f - 1), dtype=np.float64)
                    base = np.concatenate([base, pad], axis=-1)
                x_p = torch.tensor(base, dtype=torch.float32)
                m_p = torch.tensor(
                    np.isfinite(scen_p) & np.isfinite(scen_r), dtype=torch.bool
                )
            path_tensors.append(x_p)
            path_masks.append(m_p)

        min_len = min(x.shape[0] for x in path_tensors)
        x_batch = torch.stack([x[-min_len:] for x in path_tensors], dim=0).to(
            self.device
        )
        m_batch = torch.stack([m[-min_len:] for m in path_masks], dim=0).to(self.device)
        return self._run_epochs(
            x_batch,
            dataset_masks=m_batch,
            dataset_volumes=None,
            epochs=epochs,
            batch_size=batch_size,
        )


def math_ceil(val: float) -> int:
    res = int(val)
    return res + (1 if val > float(res) else 0)


__all__ = ["DeepHedgingTrajectoryTrainer", "TrajectoryObjective", "TrajectoryPolicyNet"]
