"""Stage 1 Self-Supervised Market-JEPA Dataset & Cosine-EMA Pretrainer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from pyalloq_core.data import MarketData, ScenarioMarketData
from torch.utils.data import DataLoader, Dataset

from pyalloq.dl.dataset import UniverseSubsampler
from pyalloq.dl.world_models.jepa import MarketJEPA


def _extract_market_tensor_and_mask(
    data: MarketData,
    *,
    allow_ragged: bool = True,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, list[str], int]:
    """Convert ``MarketData`` into ``(X (T, N, F), step_mask (T, N), assets, warmup_rows)``."""
    raw_prices = data.prices
    raw_returns = raw_prices.pct_change(fill_method=None)

    if allow_ragged:
        valid_rows = raw_returns.notna().any(axis=1)
        if valid_rows.any():
            first_valid = int(np.argmax(valid_rows.to_numpy()))
            df_returns_raw = raw_returns.iloc[first_valid:]
            df_prices_aligned = raw_prices.loc[df_returns_raw.index]
        else:
            df_returns_raw = raw_returns.iloc[1:]
            df_prices_aligned = raw_prices.iloc[1:]
        finite_step_mask = (
            df_prices_aligned.notna().to_numpy(dtype=bool)
            & np.isfinite(df_prices_aligned.to_numpy(dtype=np.float64))
            & df_returns_raw.notna().to_numpy(dtype=bool)
            & np.isfinite(df_returns_raw.to_numpy(dtype=np.float64))
        )
        df_returns = df_returns_raw.fillna(0.0)
    else:
        df_returns = raw_returns.dropna()
        finite_step_mask = np.ones(df_returns.shape, dtype=bool)

    assets = df_returns.columns.tolist()
    n_assets = len(assets)
    features_list = [df_returns.to_numpy(dtype=np.float64)]
    nonfinite_feat_rows = np.zeros(len(df_returns), dtype=bool)

    if data.features is not None:
        for df_feature in data.features.values():
            if (
                df_feature.shape[1] == 1
                and n_assets > 1
                and df_feature.columns[0] not in assets
            ):
                reidx = df_feature.iloc[:, 0].reindex(df_returns.index)
                nonfinite_feat_rows |= reidx.isna().to_numpy(dtype=bool)
                col_series = reidx.ffill().bfill().fillna(0.0)
                aligned_np = np.repeat(
                    col_series.to_numpy(dtype=np.float64)[:, None],
                    n_assets,
                    axis=1,
                )
            else:
                reidx_df = df_feature.reindex(index=df_returns.index, columns=assets)
                nonfinite_feat_rows |= reidx_df.isna().all(axis=1).to_numpy(dtype=bool)
                aligned_feat = reidx_df.ffill()
                if not allow_ragged:
                    aligned_feat = aligned_feat.bfill()
                aligned_np = aligned_feat.fillna(0.0).to_numpy(dtype=np.float64)
            features_list.append(aligned_np)

    # Count leading warmup rows where raw feature channels were entirely NaN
    warmup_rows = 0
    for is_bad in nonfinite_feat_rows:
        if bool(is_bad):
            warmup_rows += 1
        else:
            break

    stacked = np.nan_to_num(
        np.stack(features_list, axis=-1), nan=0.0, posinf=0.0, neginf=0.0
    )
    return (
        torch.tensor(stacked, dtype=dtype),
        torch.tensor(finite_step_mask, dtype=torch.bool),
        assets,
        warmup_rows,
    )


def _run_feature_pipeline(feature_pipeline: Any, md: MarketData) -> MarketData:
    if hasattr(feature_pipeline, "run"):
        out: MarketData = feature_pipeline.run(md)
        return out
    if hasattr(feature_pipeline, "transform"):
        out = feature_pipeline.transform(md)
        return out
    raise TypeError(
        "feature_pipeline must implement `.run(MarketData)` or `.transform(MarketData)`."
    )


class JEPADataset(Dataset):
    """Strict Point-in-Time multi-horizon dataset for Stage 1 ``MarketJEPA`` pretraining.

    Yields ``(x_context, x_targets, mask_context, target_masks)`` where:
    - ``x_context`` has shape ``(L, N, F)``
    - ``x_targets`` has shape ``(H, L, N, F)`` for ``horizons = (h_1, ..., h_H)``
    - ``mask_context`` has shape ``(N,)`` (PiT tradability over context window)
    - ``target_masks`` has shape ``(H, N)`` (PiT tradability over each target window)

    Supports augmenting strictly within-sample historical ``MarketData`` with synthetic
    ``ScenarioMarketData`` stress paths (e.g., from ``ReactionDiffusionGenerator``) with
    full ``F``-channel feature parity via trailing historical prefix warmup splicing.
    """

    def __init__(
        self,
        data: MarketData | None = None,
        *,
        scenario_data: ScenarioMarketData | None = None,
        lookback_window: int = 20,
        horizons: Sequence[int] = (1, 3, 5),
        feature_pipeline: Any | None = None,
        feature_warmup_window: int | None = None,
        scenario_warmup_drop: int = 0,
        allow_zero_pad_scenarios: bool = False,
        allow_ragged: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if data is None and scenario_data is None:
            raise ValueError("JEPADataset requires `data`, `scenario_data`, or both.")

        self.lookback_window = max(2, int(lookback_window))
        self.horizons = tuple(sorted({max(1, int(h)) for h in horizons}))
        self.max_horizon = max(self.horizons)
        self._dtype = dtype

        self._sequences_x: list[torch.Tensor] = []
        self._sequences_mask: list[torch.Tensor] = []
        self._samples: list[tuple[int, int]] = []  # (seq_idx, start_offset)

        expected_n_features: int | None = None
        expected_n_assets: int | None = None
        hist_prices_tail: pd.DataFrame | None = None

        if data is not None:
            x_hist, mask_hist, assets, _ = _extract_market_tensor_and_mask(
                data, allow_ragged=allow_ragged, dtype=dtype
            )
            expected_n_assets = x_hist.shape[1]
            expected_n_features = x_hist.shape[2]
            self._append_sequence(x_hist, mask_hist)

            warmup_len = (
                int(feature_warmup_window)
                if feature_warmup_window is not None
                else self.lookback_window
            )
            if warmup_len > 0:
                hist_prices_tail = data.prices.iloc[-warmup_len:].copy()
                if len(assets) == data.prices.shape[1]:
                    hist_prices_tail = hist_prices_tail[assets]

        if scenario_data is not None:
            self._append_scenarios(
                scenario_data=scenario_data,
                expected_n_assets=expected_n_assets,
                expected_n_features=expected_n_features,
                hist_prices_tail=hist_prices_tail,
                feature_pipeline=feature_pipeline,
                scenario_warmup_drop=int(max(0, scenario_warmup_drop)),
                allow_zero_pad_scenarios=allow_zero_pad_scenarios,
            )

        if not self._samples:
            raise ValueError(
                "No valid JEPA multi-horizon windows could be built from inputs "
                f"(lookback={self.lookback_window}, max_horizon={self.max_horizon})."
            )

        self.n_features = int(self._sequences_x[0].shape[-1])
        self.n_assets = int(self._sequences_x[0].shape[1])

    def _append_sequence(self, x_seq: torch.Tensor, mask_seq: torch.Tensor) -> None:
        seq_idx = len(self._sequences_x)
        t_len = x_seq.shape[0]
        n_valid = t_len - self.lookback_window - self.max_horizon + 1
        if n_valid <= 0:
            return
        self._sequences_x.append(x_seq)
        self._sequences_mask.append(mask_seq)
        for offset in range(n_valid):
            self._samples.append((seq_idx, offset))

    def _append_scenarios(
        self,
        *,
        scenario_data: ScenarioMarketData,
        expected_n_assets: int | None,
        expected_n_features: int | None,
        hist_prices_tail: pd.DataFrame | None,
        feature_pipeline: Any | None,
        scenario_warmup_drop: int,
        allow_zero_pad_scenarios: bool,
    ) -> None:
        n_paths = scenario_data.n_paths
        n_assets = scenario_data.n_assets
        if expected_n_assets is not None and n_assets != expected_n_assets:
            raise ValueError(
                f"Scenario asset count ({n_assets}) does not match historical universe ({expected_n_assets})."
            )

        asset_names = list(scenario_data.asset_names)
        base_prices_3d = np.asarray(scenario_data.prices, dtype=np.float64)
        base_rets_3d = np.asarray(scenario_data.returns, dtype=np.float64)
        scen_feats = scenario_data.features or {}

        for p_idx in range(n_paths):
            scen_p = base_prices_3d[p_idx]
            scen_r = base_rets_3d[p_idx]
            scen_dates = pd.bdate_range("2020-01-01", periods=scen_p.shape[0])
            path_prices_df = pd.DataFrame(scen_p, index=scen_dates, columns=asset_names)

            if feature_pipeline is not None:
                if hist_prices_tail is not None and len(hist_prices_tail) > 0:
                    # Rescale historical tail cleanly onto scenario start so return continuity holds
                    tail_vals = hist_prices_tail.to_numpy(dtype=np.float64)
                    last_hist = np.where(
                        np.isfinite(tail_vals[-1]) & (np.abs(tail_vals[-1]) > 1e-12),
                        tail_vals[-1],
                        1.0,
                    )
                    first_scen = np.where(
                        np.isfinite(scen_p[0]) & (np.abs(scen_p[0]) > 1e-12),
                        scen_p[0],
                        100.0,
                    )
                    scaled_tail = tail_vals * (first_scen / last_hist)[None, :]
                    warm_len = scaled_tail.shape[0]
                    warm_dates = pd.bdate_range(
                        end=scen_dates[0] - pd.Timedelta(days=1),
                        periods=warm_len,
                    )
                    spliced_prices = pd.concat(
                        [
                            pd.DataFrame(
                                scaled_tail, index=warm_dates, columns=asset_names
                            ),
                            path_prices_df,
                        ],
                        axis=0,
                    )
                    fe_md = _run_feature_pipeline(
                        feature_pipeline, MarketData(prices=spliced_prices)
                    )
                    x_full, m_full, _, _ = _extract_market_tensor_and_mask(
                        fe_md, allow_ragged=True, dtype=self._dtype
                    )
                    # Note `_extract_market_tensor_and_mask` consumes row 0 for pct_change if all valid
                    offset_trim = max(0, x_full.shape[0] - scen_p.shape[0])
                    x_path = x_full[offset_trim:]
                    m_path = m_full[offset_trim:]
                else:
                    fe_md = _run_feature_pipeline(
                        feature_pipeline, MarketData(prices=path_prices_df)
                    )
                    x_raw, m_raw, _, auto_warm = _extract_market_tensor_and_mask(
                        fe_md, allow_ragged=True, dtype=self._dtype
                    )
                    drop_n = max(scenario_warmup_drop, auto_warm)
                    x_path = x_raw[drop_n:]
                    m_path = m_raw[drop_n:]
            elif scen_feats:
                channels = [scen_r]
                for f_tensor in scen_feats.values():
                    arr = np.asarray(f_tensor, dtype=np.float64)
                    if arr.ndim == 3 and arr.shape[0] == n_paths:
                        f_slice = arr[p_idx]
                    elif arr.ndim == 2:
                        f_slice = arr
                    else:
                        continue
                    channels.append(np.nan_to_num(f_slice, nan=0.0))
                stacked = np.nan_to_num(np.stack(channels, axis=-1), nan=0.0)
                drop_n = scenario_warmup_drop
                x_path = torch.tensor(stacked[drop_n:], dtype=self._dtype)
                m_path = torch.tensor(
                    (np.isfinite(scen_p) & np.isfinite(scen_r))[drop_n:],
                    dtype=torch.bool,
                )
            else:
                drop_n = scenario_warmup_drop
                base_arr = np.nan_to_num(scen_r[drop_n:, :, None], nan=0.0)
                target_f = expected_n_features if expected_n_features is not None else 1
                if target_f > 1:
                    if not allow_zero_pad_scenarios:
                        raise ValueError(
                            f"Historical MarketData has F={target_f} channels, while ScenarioMarketData "
                            "provides only return channel (F=1). Supply `feature_pipeline` so synthetic "
                            "stress paths match historical feature channels, or set "
                            "`allow_zero_pad_scenarios=True`."
                        )
                    pad = np.zeros(
                        (*base_arr.shape[:-1], target_f - 1), dtype=np.float64
                    )
                    base_arr = np.concatenate([base_arr, pad], axis=-1)
                x_path = torch.tensor(base_arr, dtype=self._dtype)
                m_path = torch.tensor(
                    (np.isfinite(scen_p) & np.isfinite(scen_r))[drop_n:],
                    dtype=torch.bool,
                )

            if (
                expected_n_features is not None
                and x_path.shape[-1] != expected_n_features
            ):
                if x_path.shape[-1] < expected_n_features and allow_zero_pad_scenarios:
                    pad_t = torch.zeros(
                        (*x_path.shape[:-1], expected_n_features - x_path.shape[-1]),
                        dtype=self._dtype,
                    )
                    x_path = torch.cat([x_path, pad_t], dim=-1)
                elif x_path.shape[-1] > expected_n_features:
                    x_path = x_path[..., :expected_n_features]
                else:
                    raise ValueError(
                        f"Scenario path {p_idx} produced {x_path.shape[-1]} feature channels, "
                        f"expected {expected_n_features} to match historical MarketData."
                    )

            self._append_sequence(x_path, m_path)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_idx, offset = self._samples[idx]
        x_seq = self._sequences_x[seq_idx]
        m_seq = self._sequences_mask[seq_idx]
        L = self.lookback_window

        x_ctx = x_seq[offset : offset + L]
        m_ctx = m_seq[offset : offset + L].all(dim=0)
        x_ctx_masked = torch.where(m_ctx.view(1, -1, 1), x_ctx, torch.zeros_like(x_ctx))

        tgt_xs: list[torch.Tensor] = []
        tgt_ms: list[torch.Tensor] = []
        for h in self.horizons:
            t_start = offset + h
            t_end = t_start + L
            x_h = x_seq[t_start:t_end]
            m_h = m_seq[t_start:t_end].all(dim=0)
            x_h_masked = torch.where(m_h.view(1, -1, 1), x_h, torch.zeros_like(x_h))
            tgt_xs.append(x_h_masked)
            tgt_ms.append(m_h)

        return (
            x_ctx_masked,
            torch.stack(tgt_xs, dim=0),
            m_ctx,
            torch.stack(tgt_ms, dim=0),
        )


@dataclass
class JEPAPretrainResult:
    """Summary returned by :meth:`JEPAPretrainer.fit`."""

    loss_history: list[float]
    ema_decay_history: list[float]
    n_windows: int
    n_features: int
    horizons: tuple[int, ...]


class JEPAPretrainer:
    """Stage 1 Self-Supervised World-Model Pretrainer with cosine EMA target updates."""

    def __init__(
        self,
        model: MarketJEPA,
        *,
        lookback_window: int = 20,
        horizons: Sequence[int] = (1, 3, 5),
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        ema_decay_start: float = 0.99,
        ema_decay_end: float = 0.999,
        universe_subsampler: UniverseSubsampler | None = None,
        feature_pipeline: Any | None = None,
        feature_warmup_window: int | None = None,
        allow_zero_pad_scenarios: bool = False,
        allow_ragged: bool = True,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.device = device
        self.model = model.to(self.device)
        self.lookback_window = max(2, int(lookback_window))
        self.horizons = tuple(sorted({max(1, int(h)) for h in horizons}))
        self.batch_size = max(1, int(batch_size))
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.ema_decay_start = float(ema_decay_start)
        self.ema_decay_end = float(ema_decay_end)
        self.universe_subsampler = universe_subsampler
        self.feature_pipeline = feature_pipeline
        self.feature_warmup_window = feature_warmup_window
        self.allow_zero_pad_scenarios = bool(allow_zero_pad_scenarios)
        self.allow_ragged = bool(allow_ragged)
        self.seed = int(seed)

        trainable = list(self.model.context_encoder.parameters()) + list(
            self.model.predictor.parameters()
        )
        self.optimizer = torch.optim.AdamW(
            trainable, lr=self.lr, weight_decay=self.weight_decay
        )

    def fit(
        self,
        data: MarketData | None = None,
        *,
        scenario_data: ScenarioMarketData | None = None,
        epochs: int = 10,
    ) -> JEPAPretrainResult:
        """Train ``MarketJEPA`` across PiT multi-horizon context/target windows."""
        torch.manual_seed(self.seed)
        dataset = JEPADataset(
            data=data,
            scenario_data=scenario_data,
            lookback_window=self.lookback_window,
            horizons=self.horizons,
            feature_pipeline=self.feature_pipeline,
            feature_warmup_window=self.feature_warmup_window,
            allow_zero_pad_scenarios=self.allow_zero_pad_scenarios,
            allow_ragged=self.allow_ragged,
        )
        if dataset.n_features != self.model.n_features:
            raise ValueError(
                f"Dataset produced n_features={dataset.n_features}, expected model.n_features={self.model.n_features}."
            )

        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        total_steps = max(1, int(epochs) * len(loader))
        step = 0
        loss_history: list[float] = []
        ema_history: list[float] = []

        self.model.train()
        self.model.target_encoder.eval()

        for _ in range(int(epochs)):
            epoch_losses: list[float] = []
            last_tau = self.ema_decay_start
            for x_ctx, x_tgts, m_ctx, m_tgts in loader:
                x_ctx = x_ctx.to(self.device)
                x_tgts = x_tgts.to(self.device)
                m_ctx = m_ctx.to(self.device)
                m_tgts = m_tgts.to(self.device)

                if self.universe_subsampler is not None:
                    x_ctx, sub_mask = self.universe_subsampler(x_ctx, m_ctx)
                    m_ctx = sub_mask
                    m_tgts = m_tgts & sub_mask.unsqueeze(1)
                    x_tgts = torch.where(
                        m_tgts.unsqueeze(2).unsqueeze(-1),
                        x_tgts,
                        torch.zeros_like(x_tgts),
                    )

                self.optimizer.zero_grad()
                loss = self.model.compute_multi_horizon_loss(
                    x_context=x_ctx,
                    x_targets=x_tgts,
                    horizons=self.horizons,
                    mask=m_ctx,
                    target_masks=m_tgts,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.context_encoder.parameters())
                    + list(self.model.predictor.parameters()),
                    max_norm=1.0,
                )
                self.optimizer.step()

                progress = min(1.0, float(step + 1) / float(total_steps))
                last_tau = self.ema_decay_end - 0.5 * (
                    self.ema_decay_end - self.ema_decay_start
                ) * (1.0 + math.cos(math.pi * progress))
                self.model.update_target_ema(decay=last_tau)

                step += 1
                epoch_losses.append(float(loss.item()))

            loss_history.append(float(np.mean(epoch_losses)))
            ema_history.append(float(last_tau))

        self.model.eval()
        return JEPAPretrainResult(
            loss_history=loss_history,
            ema_decay_history=ema_history,
            n_windows=len(dataset),
            n_features=dataset.n_features,
            horizons=self.horizons,
        )


__all__ = ["JEPADataset", "JEPAPretrainResult", "JEPAPretrainer"]
