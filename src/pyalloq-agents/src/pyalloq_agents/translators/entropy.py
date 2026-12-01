"""Listwise ordinal ranking translator feeding Meucci Entropy Pooling (FinRankGRPO)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData, ScenarioMarketData
from pyalloq_core.interfaces import BaseReturnEstimator, BaseScenarioGenerator
from pyalloq_simulation.views.builder import RelativeView, ViewBuilder
from pyalloq_simulation.views.pooler import EntropyPooler, EntropyResult

from pyalloq_agents._runtime import gather_bounded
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
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import ORDINAL_RANKING
from pyalloq_agents.schemas.views import OrdinalRanking


class OrdinalEntropyRankingViews:
    """Listwise ordinal rankings translated into Meucci Entropy Pooling relative views.

    Implements FinRankGRPO + Entropy Pooling (Deng et al., 2026, arXiv:2609.24175):
      - Queries single or heterogeneous multi-LLM adapters for listwise ordinal
        rankings (avoiding cardinal scale hallucination).
      - Aggregates across models via Modified Borda Count.
      - Emits ``list[RelativeView]`` using either ``"tiered_buckets"`` (top vs bottom
        tier pairs, avoiding infeasibility on larger universes) or ``"adjacent"`` pairs.
      - Guards against infeasible or over-concentrated views via ``max_kl_divergence``,
        reverting to the uniform prior on failure.
    """

    def __init__(
        self,
        models: ModelLike | Sequence[ModelLike],
        *,
        context: AgentRunContext | None = None,
        ranking_mode: Literal["tiered_buckets", "adjacent"] = "tiered_buckets",
        min_spread_target: float = 0.005,
        max_kl_divergence: float = 2.5,
        temperature: float = 0.0,
        prompt_template: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        self.adapters: list[BaseModelAdapter] = coerce_models(models)
        self.context = context or AgentRunContext()
        self.ranking_mode: Literal["tiered_buckets", "adjacent"] = ranking_mode
        self.min_spread_target = float(max(0.0, min_spread_target))
        self.max_kl_divergence = float(max(0.05, max_kl_divergence))
        self.temperature = float(max(0.0, temperature))
        self.prompt_template = prompt_template or ORDINAL_RANKING
        self.base_seed = int(base_seed)
        self.last_ranking_: list[str] = []

    def estimate_cost(self, data: MarketData, *, n_rebalances: int = 1) -> CostEstimate:
        """Estimate pre-flight call count, tokens, and USD spend."""
        calls = len(self.adapters) * max(1, int(n_rebalances))
        return build_cost_estimate(
            calls=calls,
            avg_input_tokens=420,
            avg_output_tokens=150,
            model_ids=[a.model_id for a in self.adapters],
            pricing=self.context.pricing,
            component="OrdinalEntropyRankingViews",
        )

    def reset(self) -> None:
        """Reset transient state."""
        self.last_ranking_ = []

    @staticmethod
    def _borda_aggregate(
        rankings: Sequence[Sequence[str]],
        active_assets: Sequence[str],
    ) -> list[str]:
        if not rankings:
            return []
        scores: dict[str, float] = defaultdict(float)
        n_assets = len(active_assets)
        active_set = set(active_assets)
        for ranked in rankings:
            valid = [t for t in ranked if t in active_set]
            for pos, ticker in enumerate(valid):
                scores[ticker] += float(n_assets - pos)
        # Preserve deterministic tie-breaking by original asset order
        order_idx = {t: i for i, t in enumerate(active_assets)}
        scored_items = [t for t in active_assets if t in scores]
        scored_items.sort(key=lambda t: (-scores[t], order_idx[t]))
        return scored_items

    def _ranking_to_views(self, ranked: Sequence[str]) -> list[RelativeView]:
        if len(ranked) < 2:
            return []
        views: list[RelativeView] = []
        if self.ranking_mode == "adjacent":
            for i in range(len(ranked) - 1):
                views.append(
                    RelativeView(
                        asset_outperformer=ranked[i],
                        asset_underperformer=ranked[i + 1],
                        operator=">=",
                        target=self.min_spread_target,
                    )
                )
            return views

        # Tiered buckets: top-tier vs bottom-tier relative views for robust feasibility
        k = max(1, len(ranked) // 3)
        top_bucket = ranked[:k]
        bottom_bucket = ranked[-k:]
        for idx in range(min(len(top_bucket), len(bottom_bucket))):
            views.append(
                RelativeView(
                    asset_outperformer=top_bucket[idx],
                    asset_underperformer=bottom_bucket[idx],
                    operator=">=",
                    target=self.min_spread_target,
                )
            )
        return views

    def build_views(self, data: MarketData) -> list[RelativeView]:
        """Synchronously elicit ordinal rankings and convert to ``RelativeView`` list."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        active = list(snapshot.active_assets)
        if len(active) < 2:
            return []

        prompt = self.prompt_template.render_user(
            assets=", ".join(active), context=snapshot.to_prompt_context()
        )
        rankings: list[list[str]] = []
        for idx, adapter in enumerate(self.adapters):
            resp = invoke_structured_sync(
                adapter=adapter,
                context=self.context,
                prompt_template=self.prompt_template,
                user_prompt=prompt,
                output_schema=OrdinalRanking,
                snapshot=snapshot,
                component="OrdinalEntropyRankingViews",
                temperature=self.temperature,
                seed=self.base_seed + idx,
                sample_index=idx,
                role=f"ordinal_{adapter.model_family}",
            )
            if (
                resp is not None
                and not resp.output.abstain
                and resp.output.ranked_tickers
            ):
                rankings.append(resp.output.ranked_tickers)

        agg = self._borda_aggregate(rankings, active)
        self.last_ranking_ = agg
        return self._ranking_to_views(agg)

    async def abuild_views(self, data: MarketData) -> list[RelativeView]:
        """Async counterpart to :meth:`build_views`."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        active = list(snapshot.active_assets)
        if len(active) < 2:
            return []

        prompt = self.prompt_template.render_user(
            assets=", ".join(active), context=snapshot.to_prompt_context()
        )

        async def _call(
            idx: int, adapter: BaseModelAdapter
        ) -> ModelResponse[OrdinalRanking] | None:
            return await ainvoke_structured(
                adapter=adapter,
                context=self.context,
                prompt_template=self.prompt_template,
                user_prompt=prompt,
                output_schema=OrdinalRanking,
                snapshot=snapshot,
                component="OrdinalEntropyRankingViews",
                temperature=self.temperature,
                seed=self.base_seed + idx,
                sample_index=idx,
                role=f"ordinal_{adapter.model_family}",
            )

        resps = await gather_bounded(
            [_call(i, a) for i, a in enumerate(self.adapters)],
            max_concurrency=self.context.max_concurrency,
        )
        rankings = [
            r.output.ranked_tickers
            for r in resps
            if r is not None and not r.output.abstain and r.output.ranked_tickers
        ]
        agg = self._borda_aggregate(rankings, active)
        self.last_ranking_ = agg
        return self._ranking_to_views(agg)

    def _fit_pooler(
        self,
        scenario_data: ScenarioMarketData,
        views: list[RelativeView],
        *,
        prior: np.ndarray | None = None,
    ) -> EntropyResult:
        pooler = EntropyPooler(n_scenarios=scenario_data.n_paths, prior=prior)
        if not views:
            return pooler.fit()

        builder = ViewBuilder(scenario_data)
        try:
            a_ineq, b_ineq, c_eq, d_eq = builder.build(list(views))
            res = pooler.fit(A_ineq=a_ineq, b_ineq=b_ineq, C_eq=c_eq, d_eq=d_eq)
        except (ValueError, RuntimeError) as exc:
            record_fallback(
                context=self.context,
                component="OrdinalEntropyRankingViews",
                model_id=",".join(a.model_id for a in self.adapters),
                model_family="ensemble",
                snapshot_hash="",
                prompt_template=self.prompt_template,
                reason=FallbackReason.INFEASIBLE_SOLVER,
                detail=str(exc),
            )
            return pooler.fit()

        if (not res.success) or res.kl_divergence > self.max_kl_divergence:
            record_fallback(
                context=self.context,
                component="OrdinalEntropyRankingViews",
                model_id=",".join(a.model_id for a in self.adapters),
                model_family="ensemble",
                snapshot_hash="",
                prompt_template=self.prompt_template,
                reason=FallbackReason.INFEASIBLE_SOLVER,
                detail=f"EntropyPooler success={res.success} KL={res.kl_divergence:.3f}",
            )
            return pooler.fit()
        return res

    def pool(
        self,
        scenario_data: ScenarioMarketData,
        data: MarketData,
        *,
        prior: np.ndarray | None = None,
    ) -> EntropyResult:
        """Build ordinal relative views and compute Meucci posterior scenario weights."""
        views = self.build_views(data)
        return self._fit_pooler(scenario_data, views, prior=prior)

    async def apool(
        self,
        scenario_data: ScenarioMarketData,
        data: MarketData,
        *,
        prior: np.ndarray | None = None,
    ) -> EntropyResult:
        """Async counterpart to :meth:`pool`."""
        views = await self.abuild_views(data)
        return self._fit_pooler(scenario_data, views, prior=prior)

    @staticmethod
    def _moments_from_result(
        scenario_data: ScenarioMarketData,
        result: EntropyResult,
        *,
        annualization_factor: float = 12.0,
    ) -> tuple[pd.Series, pd.DataFrame]:
        cum_rets = scenario_data.get_cumulative_returns().astype(np.float64)  # (M, N)
        w = np.asarray(result.weights, dtype=np.float64)
        w = w / np.sum(w)
        mu = (w @ cum_rets) * annualization_factor
        centered = cum_rets - (w @ cum_rets)[None, :]
        cov = (centered.T * w[None, :]) @ centered * annualization_factor
        cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(len(scenario_data.asset_names))
        assets = list(scenario_data.asset_names)
        return (
            pd.Series(mu, index=assets, name="expected_returns"),
            pd.DataFrame(cov, index=assets, columns=assets),
        )

    def compute_posterior_moments(
        self,
        scenario_data: ScenarioMarketData,
        data: MarketData,
        *,
        prior: np.ndarray | None = None,
        annualization_factor: float = 12.0,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Compute posterior expected returns and covariance via Entropy Pooling."""
        res = self.pool(scenario_data, data, prior=prior)
        return self._moments_from_result(
            scenario_data, res, annualization_factor=annualization_factor
        )

    async def acompute_posterior_moments(
        self,
        scenario_data: ScenarioMarketData,
        data: MarketData,
        *,
        prior: np.ndarray | None = None,
        annualization_factor: float = 12.0,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Async counterpart to :meth:`compute_posterior_moments`."""
        res = await self.apool(scenario_data, data, prior=prior)
        return self._moments_from_result(
            scenario_data, res, annualization_factor=annualization_factor
        )


class OrdinalEntropyReturnEstimator(BaseReturnEstimator):
    """``BaseReturnEstimator`` wrapper around :class:`OrdinalEntropyRankingViews`."""

    def __init__(
        self,
        ranking_views: OrdinalEntropyRankingViews,
        *,
        scenario_generator: BaseScenarioGenerator | None = None,
        n_paths: int = 200,
        horizon: int = 21,
        random_state: int = 42,
    ) -> None:
        self.ranking_views = ranking_views
        self.scenario_generator = scenario_generator
        self.n_paths = max(20, int(n_paths))
        self.horizon = max(5, int(horizon))
        self.random_state = int(random_state)

    def _make_scenarios(self, data: MarketData) -> ScenarioMarketData:
        if self.scenario_generator is not None:
            self.scenario_generator.fit(data)
            return self.scenario_generator.generate(
                n_paths=self.n_paths, horizon=self.horizon
            )
        # Lightweight deterministic block-bootstrap scenarios when no generator supplied
        rets = data.prices.pct_change().dropna().to_numpy(dtype=np.float64)
        assets = list(data.prices.columns)
        n_assets = len(assets)
        if len(rets) < 2:
            rets = np.zeros((10, n_assets), dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        idx = rng.integers(0, len(rets), size=(self.n_paths, self.horizon))
        sim_rets = rets[idx]
        init_px = data.prices.iloc[-1].to_numpy(dtype=np.float64)
        sim_prices = init_px[None, None, :] * np.cumprod(1.0 + sim_rets, axis=1)
        return ScenarioMarketData(
            prices=sim_prices,
            returns=sim_rets,
            asset_names=assets,
            initial_prices=init_px,
        )

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.Series:
        """Synchronously estimate posterior expected returns via Entropy Pooling."""
        scenarios = self._make_scenarios(data)
        ann = 252.0 / float(self.horizon)
        mu, _ = self.ranking_views.compute_posterior_moments(
            scenarios, data, annualization_factor=ann
        )
        return mu

    async def aestimate(self, data: MarketData, **kwargs: Any) -> pd.Series:
        """Async counterpart to :meth:`estimate`."""
        scenarios = self._make_scenarios(data)
        ann = 252.0 / float(self.horizon)
        mu, _ = await self.ranking_views.acompute_posterior_moments(
            scenarios, data, annualization_factor=ann
        )
        return mu


__all__ = ["OrdinalEntropyRankingViews", "OrdinalEntropyReturnEstimator"]
