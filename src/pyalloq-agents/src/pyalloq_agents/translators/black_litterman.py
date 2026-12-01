"""LLM-enhanced Black-Litterman view generator (Lee et al., CIKM 2025)."""

from __future__ import annotations

import logging
import math
import warnings
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseViewGenerator

from pyalloq_agents._runtime import gather_bounded, run_coro_sync
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import FallbackReason
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.models._invoke import (
    ainvoke_structured,
    invoke_structured_sync,
    record_fallback,
)
from pyalloq_agents.models.base import BaseModelAdapter, ModelResponse
from pyalloq_agents.models.coerce import ModelLike, coerce_models
from pyalloq_agents.models.structured import arun_chunked_universe, run_chunked_universe
from pyalloq_agents.pit.gate import FrozenSnapshot, PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import BL_ASSET_VIEW, BL_UNIVERSE_VIEWS
from pyalloq_agents.schemas.views import AssetView, CalibratedViewSet

logger = logging.getLogger("pyalloq_agents")


class LLMBlackLittermanViews(BaseViewGenerator):
    """Multi-sample, multi-LLM Black-Litterman ``(P, Q, Omega)`` translator.

    Implements Lee et al. (CIKM 2025, arXiv:2504.14345) and heterogeneous
    multi-LLM ensembling (Mantshimuli & Muteba Mwamba, IMFI 2025):
      - Populates view vector ``Q`` from cross-sample/cross-model sample means.
      - Populates diagonal uncertainty ``Omega`` directly from empirical sample variance
        (floored at ``omega_floor > 0``).
      - Provides :meth:`calibrate_tau_init` for validation-data ``tau`` scaling.
      - Degrades cleanly to the CAPM equilibrium prior ``Pi`` on abstention/failure.
    """

    def __init__(
        self,
        models: ModelLike | Sequence[ModelLike],
        *,
        context: AgentRunContext | None = None,
        n_samples: int = 3,
        temperature: float = 0.25,
        batch_mode: Literal["universe", "per_asset"] = "universe",
        max_assets_per_call: int = 25,
        omega_floor: float = 1e-4,
        single_sample_omega: float = 0.02,
        risk_aversion: float = 2.5,
        universe_prompt: PromptTemplate | None = None,
        asset_prompt: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        self.adapters: list[BaseModelAdapter] = coerce_models(models)
        self.context = context or AgentRunContext()
        self.n_samples = max(1, int(n_samples))
        self.temperature = float(max(0.0, temperature))
        self.batch_mode: Literal["universe", "per_asset"] = batch_mode
        self.max_assets_per_call = max(1, int(max_assets_per_call))
        self.omega_floor = float(max(1e-8, omega_floor))
        self.single_sample_omega = float(max(self.omega_floor, single_sample_omega))
        self.risk_aversion = float(max(0.1, risk_aversion))
        self.universe_prompt = universe_prompt or BL_UNIVERSE_VIEWS
        self.asset_prompt = asset_prompt or BL_ASSET_VIEW
        self.base_seed = int(base_seed)
        self.last_snapshot_: FrozenSnapshot | None = None

    @staticmethod
    def calibrate_tau_init(
        omega_history: Sequence[pd.DataFrame | np.ndarray],
        cov_history: Sequence[pd.DataFrame | np.ndarray],
    ) -> float:
        """Compute Lee et al. (2025) adaptive ``tau_init = mean(Omega_t) / mean(Sigma_t)``."""
        if not omega_history or not cov_history:
            return 0.05
        ratios: list[float] = []
        for om, cov in zip(omega_history, cov_history, strict=False):
            om_arr = np.asarray(om, dtype=np.float64)
            cov_arr = np.asarray(cov, dtype=np.float64)
            if om_arr.size == 0 or cov_arr.size == 0:
                continue
            mean_cov = float(np.mean(np.abs(cov_arr)))
            if mean_cov > 1e-12:
                ratios.append(
                    float(np.mean(np.diag(om_arr) if om_arr.ndim == 2 else om_arr))
                    / mean_cov
                )
        if not ratios:
            return 0.05
        return float(np.clip(np.mean(ratios), 1e-4, 1.0))

    def estimate_cost(self, data: MarketData, *, n_rebalances: int = 1) -> CostEstimate:
        """Estimate pre-flight call count, tokens, and USD spend."""
        n_assets = len(data.prices.columns)
        n_models = len(self.adapters)
        if self.batch_mode == "universe":
            chunks = max(1, math.ceil(n_assets / self.max_assets_per_call))
            calls_per_reb = n_models * self.n_samples * chunks
            avg_in, avg_out = 450, 220
        else:
            calls_per_reb = n_models * self.n_samples * n_assets
            avg_in, avg_out = 260, 75
        return build_cost_estimate(
            calls=calls_per_reb * max(1, int(n_rebalances)),
            avg_input_tokens=avg_in,
            avg_output_tokens=avg_out,
            model_ids=[a.model_id for a in self.adapters],
            pricing=self.context.pricing,
            component="LLMBlackLittermanViews",
        )

    def reset(self) -> None:
        """Clear transient snapshot state."""
        self.last_snapshot_ = None

    def _capm_fallback(
        self, data: MarketData
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        assets = list(data.prices.columns)
        n_assets = len(assets)
        rets = data.prices.pct_change().dropna()
        if len(rets) >= 2:
            cov = (
                rets.cov()
                .reindex(index=assets, columns=assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
                * 252.0
            )
        else:
            cov = 0.04 * np.eye(n_assets, dtype=np.float64)
        w_eq = np.full(n_assets, 1.0 / max(1, n_assets), dtype=np.float64)
        pi = self.risk_aversion * (cov @ w_eq)
        p_mat = pd.DataFrame(np.eye(n_assets), index=assets, columns=assets)
        q_ser = pd.Series(pi, index=assets, name="expected_returns")
        # Huge uncertainty leaves CAPM posterior equal to prior Pi
        om_df = pd.DataFrame(1e4 * np.eye(n_assets), index=assets, columns=assets)
        return p_mat, q_ser, om_df

    def _aggregate_samples(
        self,
        data: MarketData,
        snapshot: FrozenSnapshot,
        samples_by_asset: dict[str, list[float]],
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        assets = list(data.prices.columns)
        active_set = set(snapshot.active_assets)
        valid_assets = [
            a for a in assets if a in active_set and samples_by_asset.get(a)
        ]

        if not valid_assets:
            record_fallback(
                context=self.context,
                component="LLMBlackLittermanViews",
                model_id=",".join(a.model_id for a in self.adapters),
                model_family="ensemble",
                snapshot_hash=snapshot.snapshot_hash,
                prompt_template=self.universe_prompt,
                reason=FallbackReason.LOW_EVIDENCE_ABSTENTION,
                detail="All BL views abstained or failed; returning CAPM prior.",
            )
            return self._capm_fallback(data)

        total_expected_samples = len(self.adapters) * self.n_samples
        q_vals: list[float] = []
        om_diag: list[float] = []
        zero_var_count = 0

        for asset in valid_assets:
            vals = np.array(samples_by_asset[asset], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            q_vals.append(float(np.mean(vals)))
            if len(vals) > 1:
                var = float(np.var(vals, ddof=1))
                if var <= 1e-12:
                    zero_var_count += 1
                om_diag.append(max(self.omega_floor, var))
            else:
                om_diag.append(self.single_sample_omega)

        if total_expected_samples > 1 and zero_var_count == len(valid_assets):
            warnings.warn(
                "Zero empirical response variance across multi-sample BL queries; "
                "applying omega_floor. Check ReplayCache sample_index or temperature.",
                UserWarning,
                stacklevel=2,
            )

        p_arr = np.zeros((len(valid_assets), len(assets)), dtype=np.float64)
        asset_pos = {a: i for i, a in enumerate(assets)}
        for row_i, ticker in enumerate(valid_assets):
            p_arr[row_i, asset_pos[ticker]] = 1.0

        p_df = pd.DataFrame(p_arr, index=valid_assets, columns=assets)
        q_ser = pd.Series(q_vals, index=valid_assets, name="expected_returns")
        om_df = pd.DataFrame(np.diag(om_diag), index=valid_assets, columns=valid_assets)
        return p_df, q_ser, om_df

    def _collect_universe_sync(
        self, snapshot: FrozenSnapshot
    ) -> dict[str, list[float]]:
        samples: dict[str, list[float]] = defaultdict(list)
        active = list(snapshot.active_assets)
        if not active:
            return samples

        for m_idx, adapter in enumerate(self.adapters):
            for s_idx in range(self.n_samples):
                sample_id = m_idx * self.n_samples + s_idx

                def _call_chunk(
                    chunk: list[str],
                    *,
                    _adapter: BaseModelAdapter = adapter,
                    _sample_id: int = sample_id,
                ) -> ModelResponse[CalibratedViewSet] | None:
                    ctx_str = snapshot.to_prompt_context(subset_assets=chunk)
                    prompt = self.universe_prompt.render_user(
                        assets=", ".join(chunk), context=ctx_str
                    )
                    return invoke_structured_sync(
                        adapter=_adapter,
                        context=self.context,
                        prompt_template=self.universe_prompt,
                        user_prompt=prompt,
                        output_schema=CalibratedViewSet,
                        snapshot=snapshot,
                        component="LLMBlackLittermanViews",
                        temperature=self.temperature,
                        seed=self.base_seed + _sample_id,
                        sample_index=_sample_id,
                        role=f"bl_{_adapter.model_family}",
                        extra_metadata={"tickers": chunk},
                    )

                chunk_resps = run_chunked_universe(
                    active, _call_chunk, max_items_per_call=self.max_assets_per_call
                )
                for resp in chunk_resps:
                    if resp is None or resp.output.abstain:
                        continue
                    for view in resp.output.views:
                        if view.ticker in active:
                            samples[view.ticker].append(float(view.expected_return))
        return samples

    def _collect_per_asset_sync(
        self, snapshot: FrozenSnapshot
    ) -> dict[str, list[float]]:
        samples: dict[str, list[float]] = defaultdict(list)
        for ticker in snapshot.active_assets:
            ctx_str = snapshot.to_prompt_context(subset_assets=[ticker])
            prompt = self.asset_prompt.render_user(ticker=ticker, context=ctx_str)
            for m_idx, adapter in enumerate(self.adapters):
                for s_idx in range(self.n_samples):
                    sample_id = m_idx * self.n_samples + s_idx
                    resp = invoke_structured_sync(
                        adapter=adapter,
                        context=self.context,
                        prompt_template=self.asset_prompt,
                        user_prompt=prompt,
                        output_schema=AssetView,
                        snapshot=snapshot,
                        component="LLMBlackLittermanViews",
                        temperature=self.temperature,
                        seed=self.base_seed + sample_id,
                        sample_index=sample_id,
                        role=f"bl_{adapter.model_family}_{ticker}",
                        extra_metadata={"tickers": [ticker]},
                    )
                    if resp is not None:
                        samples[ticker].append(float(resp.output.expected_return))
        return samples

    async def _acollect_universe(
        self, snapshot: FrozenSnapshot
    ) -> dict[str, list[float]]:
        samples: dict[str, list[float]] = defaultdict(list)
        active = list(snapshot.active_assets)
        if not active:
            return samples

        async def _one_run(
            adapter: BaseModelAdapter, sample_id: int
        ) -> list[ModelResponse[CalibratedViewSet] | None]:
            async def _call_chunk(
                chunk: list[str],
            ) -> ModelResponse[CalibratedViewSet] | None:
                ctx_str = snapshot.to_prompt_context(subset_assets=chunk)
                prompt = self.universe_prompt.render_user(
                    assets=", ".join(chunk), context=ctx_str
                )
                return await ainvoke_structured(
                    adapter=adapter,
                    context=self.context,
                    prompt_template=self.universe_prompt,
                    user_prompt=prompt,
                    output_schema=CalibratedViewSet,
                    snapshot=snapshot,
                    component="LLMBlackLittermanViews",
                    temperature=self.temperature,
                    seed=self.base_seed + sample_id,
                    sample_index=sample_id,
                    role=f"bl_{adapter.model_family}",
                    extra_metadata={"tickers": chunk},
                )

            return await arun_chunked_universe(
                active, _call_chunk, max_items_per_call=self.max_assets_per_call
            )

        coros = [
            _one_run(adapter, m_idx * self.n_samples + s_idx)
            for m_idx, adapter in enumerate(self.adapters)
            for s_idx in range(self.n_samples)
        ]
        nested = await gather_bounded(
            coros, max_concurrency=self.context.max_concurrency
        )
        for chunk_list in nested:
            for resp in chunk_list:
                if resp is None or resp.output.abstain:
                    continue
                for view in resp.output.views:
                    if view.ticker in active:
                        samples[view.ticker].append(float(view.expected_return))
        return samples

    async def _acollect_per_asset(
        self, snapshot: FrozenSnapshot
    ) -> dict[str, list[float]]:
        samples: dict[str, list[float]] = defaultdict(list)
        active = list(snapshot.active_assets)

        async def _one(
            ticker: str, adapter: BaseModelAdapter, sample_id: int
        ) -> tuple[str, ModelResponse[AssetView] | None]:
            ctx_str = snapshot.to_prompt_context(subset_assets=[ticker])
            prompt = self.asset_prompt.render_user(ticker=ticker, context=ctx_str)
            resp = await ainvoke_structured(
                adapter=adapter,
                context=self.context,
                prompt_template=self.asset_prompt,
                user_prompt=prompt,
                output_schema=AssetView,
                snapshot=snapshot,
                component="LLMBlackLittermanViews",
                temperature=self.temperature,
                seed=self.base_seed + sample_id,
                sample_index=sample_id,
                role=f"bl_{adapter.model_family}_{ticker}",
                extra_metadata={"tickers": [ticker]},
            )
            return ticker, resp

        coros = [
            _one(ticker, adapter, m_idx * self.n_samples + s_idx)
            for ticker in active
            for m_idx, adapter in enumerate(self.adapters)
            for s_idx in range(self.n_samples)
        ]
        results = await gather_bounded(
            coros, max_concurrency=self.context.max_concurrency
        )
        for ticker, resp in results:
            if resp is not None:
                samples[ticker].append(float(resp.output.expected_return))
        return samples

    def generate(
        self, data: MarketData, **kwargs: Any
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Synchronously generate Black-Litterman ``(P, Q, Omega)`` matrices."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        self.last_snapshot_ = snapshot
        if self.batch_mode == "per_asset":
            samples = self._collect_per_asset_sync(snapshot)
        else:
            samples = self._collect_universe_sync(snapshot)
        return self._aggregate_samples(data, snapshot, samples)

    async def agenerate(
        self, data: MarketData, **kwargs: Any
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Asynchronously generate Black-Litterman ``(P, Q, Omega)`` matrices."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        self.last_snapshot_ = snapshot
        if self.batch_mode == "per_asset":
            samples = await self._acollect_per_asset(snapshot)
        else:
            samples = await self._acollect_universe(snapshot)
        return self._aggregate_samples(data, snapshot, samples)

    def generate_from_async(
        self, data: MarketData, **kwargs: Any
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Convenience wrapper running :meth:`agenerate` synchronously when no loop is active."""
        return run_coro_sync(lambda: self.agenerate(data, **kwargs))


__all__ = ["LLMBlackLittermanViews"]
