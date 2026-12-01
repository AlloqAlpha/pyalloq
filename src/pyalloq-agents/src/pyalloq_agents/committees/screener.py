"""Heterogeneous rational-inattention universe screener and pre-estimation pipeline."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import (
    BaseAllocator,
    BaseCovarianceEstimator,
    BaseReturnEstimator,
)
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import FallbackReason
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.models._invoke import (
    ainvoke_structured,
    invoke_structured_sync,
    record_fallback,
)
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.pit.documents import AgentMarketData
from pyalloq_agents.pit.gate import FrozenSnapshot, PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import UNIVERSE_SCREEN
from pyalloq_agents.schemas.screening import ScreeningDecision


@runtime_checkable
class BaseAssetScorer(Protocol):
    """Port for the second heterogeneous screening agent (e.g. FinBERT or quant)."""

    def score_assets(self, data: MarketData, snapshot: FrozenSnapshot) -> list[str]:
        """Return selected subset of ``snapshot.active_assets``."""
        ...


class QuantMomentumScorer:
    """Zero-LLM deterministic momentum + volatility scorer (default 2nd screener)."""

    def __init__(self, *, top_fraction: float = 0.60, lookback: int = 21) -> None:
        self.top_fraction = float(np.clip(top_fraction, 0.10, 1.0))
        self.lookback = max(2, int(lookback))

    def score_assets(self, data: MarketData, snapshot: FrozenSnapshot) -> list[str]:
        active = list(snapshot.active_assets)
        if not active:
            return []
        prices = data.prices[active]
        if len(prices) <= self.lookback:
            return active
        mom = (prices.iloc[-1] / prices.iloc[-1 - self.lookback]) - 1.0
        vol = prices.pct_change().iloc[-self.lookback :].std(ddof=1).clip(lower=1e-4)
        score = (mom / vol).fillna(0.0)
        k = max(1, min(len(active), int(np.ceil(len(active) * self.top_fraction))))
        top = score.sort_values(ascending=False).index[:k]
        return [str(t) for t in top]


class LLMSecondaryScorer:
    """Second heterogeneous LLM family used as the complementary screening agent."""

    def __init__(
        self,
        model: ModelLike,
        *,
        context: AgentRunContext | None = None,
        min_assets: int = 2,
        max_assets: int = 25,
        prompt_template: PromptTemplate | None = None,
    ) -> None:
        self.adapter = as_model_adapter(model)
        self.context = context or AgentRunContext()
        self.min_assets = max(1, int(min_assets))
        self.max_assets = max(self.min_assets, int(max_assets))
        self.prompt_template = prompt_template or UNIVERSE_SCREEN

    def score_assets(self, data: MarketData, snapshot: FrozenSnapshot) -> list[str]:
        active = list(snapshot.active_assets)
        if not active:
            return []
        prompt = self.prompt_template.render_user(
            min_assets=min(self.min_assets, len(active)),
            max_assets=min(self.max_assets, len(active)),
            assets=", ".join(active),
            context=snapshot.to_prompt_context(),
        )
        resp = invoke_structured_sync(
            adapter=self.adapter,
            context=self.context,
            prompt_template=self.prompt_template,
            user_prompt=prompt,
            output_schema=ScreeningDecision,
            snapshot=snapshot,
            component="LLMSecondaryScorer",
            role=f"screener_{self.adapter.model_family}",
        )
        if resp is None or resp.output.abstain:
            return active
        active_set = set(active)
        valid = [t for t in resp.output.selected_tickers if t in active_set]
        return valid or active


class OptionalFinBERTScorer:
    """Lazy HuggingFace FinBERT sentiment scorer falling back when ``transformers`` absent."""

    def __init__(
        self,
        *,
        model_name: str = "ProsusAI/finbert",
        top_fraction: float = 0.60,
    ) -> None:
        self.model_name = model_name
        self.top_fraction = float(np.clip(top_fraction, 0.10, 1.0))
        self._pipeline: Any | None = None

    def _load_pipeline(self) -> Any:
        if self._pipeline is None:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise ImportError(
                    "OptionalFinBERTScorer requires `transformers` + `torch`. Install via "
                    "`pip install 'pyalloq-agents[ml]'` or use `QuantMomentumScorer`."
                ) from exc
            self._pipeline = pipeline("sentiment-analysis", model=self.model_name)
        return self._pipeline

    def score_assets(self, data: MarketData, snapshot: FrozenSnapshot) -> list[str]:
        active = list(snapshot.active_assets)
        if not active:
            return []
        if not snapshot.documents:
            return active
        pipe = self._load_pipeline()
        scores: dict[str, list[float]] = {t: [] for t in active}
        for doc in snapshot.documents:
            res = pipe(f"{doc.title}. {doc.body[:400]}")[0]
            label = str(res.get("label", "neutral")).lower()
            conf = float(res.get("score", 0.5))
            val = conf if "pos" in label else (-conf if "neg" in label else 0.0)
            for t in doc.tickers:
                if t in scores:
                    scores[t].append(val)
        ranked = sorted(
            active,
            key=lambda t: float(np.mean(scores[t])) if scores[t] else 0.0,
            reverse=True,
        )
        k = max(1, min(len(active), int(np.ceil(len(active) * self.top_fraction))))
        return ranked[:k]


class HeterogeneousSensibleScreener:
    """Two-agent rational-inattention universe filter (Caner, Capponi, Sun & Tan, 2026).

    Layer 1 runs two heterogeneous screeners in parallel (general LLM ``A_1`` and
    complementary scorer ``A_2``). Layer 2 applies the formal
    **Intersection-with-Union-Fallback** rule: ``A_1 & A_2`` if non-empty (and at
    least ``min_assets``), else ``A_1 | A_2``.
    """

    def __init__(
        self,
        model: ModelLike,
        *,
        secondary_scorer: BaseAssetScorer | None = None,
        context: AgentRunContext | None = None,
        min_assets: int = 2,
        max_assets: int = 25,
        prompt_template: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        self.adapter: BaseModelAdapter = as_model_adapter(model)
        self.secondary_scorer: BaseAssetScorer = (
            secondary_scorer or QuantMomentumScorer()
        )
        self.context = context or AgentRunContext()
        self.min_assets = max(1, int(min_assets))
        self.max_assets = max(self.min_assets, int(max_assets))
        self.prompt_template = prompt_template or UNIVERSE_SCREEN
        self.base_seed = int(base_seed)
        self.last_selected_: list[str] = []
        self.last_rule_used_: str = "full"

    def estimate_cost(self, data: MarketData, *, n_rebalances: int = 1) -> CostEstimate:
        """Estimate pre-flight call count, tokens, and USD spend."""
        model_ids = [self.adapter.model_id]
        calls_per_reb = 1
        if isinstance(self.secondary_scorer, LLMSecondaryScorer):
            model_ids.append(self.secondary_scorer.adapter.model_id)
            calls_per_reb = 2
        return build_cost_estimate(
            calls=calls_per_reb * max(1, int(n_rebalances)),
            avg_input_tokens=420,
            avg_output_tokens=130,
            model_ids=model_ids,
            pricing=self.context.pricing,
            component="HeterogeneousSensibleScreener",
        )

    def reset(self) -> None:
        """Reset transient selection tracking."""
        self.last_selected_ = []
        self.last_rule_used_ = "full"

    def _combine_sets(
        self,
        a1: list[str],
        a2: list[str],
        active: list[str],
    ) -> list[str]:
        s1 = set(a1)
        s2 = set(a2)
        inter = [t for t in active if t in s1 and t in s2]
        eff_min = min(self.min_assets, len(active))
        if len(inter) >= eff_min:
            self.last_rule_used_ = "intersection"
            selected = inter[: self.max_assets]
        else:
            union = [t for t in active if t in (s1 | s2)]
            if len(union) >= eff_min:
                self.last_rule_used_ = "union_fallback"
                selected = union[: self.max_assets]
            else:
                self.last_rule_used_ = "full_fallback"
                selected = active[: self.max_assets]
        self.last_selected_ = selected
        return selected

    def screen(self, data: MarketData) -> list[str]:
        """Synchronously screen ``data`` and return selected ticker list."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        active = list(snapshot.active_assets)
        if len(active) <= self.min_assets:
            self.last_selected_ = active
            self.last_rule_used_ = "trivial_active"
            return active

        prompt = self.prompt_template.render_user(
            min_assets=min(self.min_assets, len(active)),
            max_assets=min(self.max_assets, len(active)),
            assets=", ".join(active),
            context=snapshot.to_prompt_context(),
        )
        resp = invoke_structured_sync(
            adapter=self.adapter,
            context=self.context,
            prompt_template=self.prompt_template,
            user_prompt=prompt,
            output_schema=ScreeningDecision,
            snapshot=snapshot,
            component="HeterogeneousSensibleScreener",
            seed=self.base_seed,
            role=f"screener_{self.adapter.model_family}",
        )
        active_set = set(active)
        if resp is None or resp.output.abstain:
            if resp is not None and resp.output.abstain:
                record_fallback(
                    context=self.context,
                    component="HeterogeneousSensibleScreener",
                    model_id=self.adapter.model_id,
                    model_family=self.adapter.model_family,
                    snapshot_hash=snapshot.snapshot_hash,
                    prompt_template=self.prompt_template,
                    reason=FallbackReason.LOW_EVIDENCE_ABSTENTION,
                    detail="Primary screener abstained.",
                )
            a1 = active
        else:
            a1 = [t for t in resp.output.selected_tickers if t in active_set] or active

        a2_raw = self.secondary_scorer.score_assets(data, snapshot)
        a2 = [t for t in a2_raw if t in active_set] or active
        return self._combine_sets(a1, a2, active)

    async def ascreen(self, data: MarketData) -> list[str]:
        """Async counterpart to :meth:`screen`."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        active = list(snapshot.active_assets)
        if len(active) <= self.min_assets:
            self.last_selected_ = active
            self.last_rule_used_ = "trivial_active"
            return active

        prompt = self.prompt_template.render_user(
            min_assets=min(self.min_assets, len(active)),
            max_assets=min(self.max_assets, len(active)),
            assets=", ".join(active),
            context=snapshot.to_prompt_context(),
        )
        resp = await ainvoke_structured(
            adapter=self.adapter,
            context=self.context,
            prompt_template=self.prompt_template,
            user_prompt=prompt,
            output_schema=ScreeningDecision,
            snapshot=snapshot,
            component="HeterogeneousSensibleScreener",
            seed=self.base_seed,
            role=f"screener_{self.adapter.model_family}",
        )
        active_set = set(active)
        if resp is None or resp.output.abstain:
            a1 = active
        else:
            a1 = [t for t in resp.output.selected_tickers if t in active_set] or active

        a2_raw = self.secondary_scorer.score_assets(data, snapshot)
        a2 = [t for t in a2_raw if t in active_set] or active
        return self._combine_sets(a1, a2, active)


class ScreenedPipeline(StrategyPipeline):
    """``StrategyPipeline`` subclass performing upstream screening *before* estimation.

    Slices ``MarketData`` to the screened asset subset before calling
    ``returns_estimator``, ``cov_estimator``, and ``allocator``, then reindexes
    output weights back to the full universe (zeros for unscreened assets).
    """

    def __init__(
        self,
        screener: HeterogeneousSensibleScreener,
        allocator: BaseAllocator,
        returns_estimator: BaseReturnEstimator | None = None,
        cov_estimator: BaseCovarianceEstimator | None = None,
        allocator_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if returns_estimator is None or cov_estimator is None:
            try:
                super().__init__(
                    allocator=allocator,
                    returns_estimator=returns_estimator,
                    cov_estimator=cov_estimator,
                    allocator_kwargs=allocator_kwargs,
                )
            except ImportError as exc:
                raise ImportError(
                    "ScreenedPipeline requires explicit `returns_estimator` and "
                    "`cov_estimator` when the `pyalloq` umbrella package is not installed."
                ) from exc
        else:
            self.allocator = allocator
            self.returns_estimator = returns_estimator
            self.cov_estimator = cov_estimator
            self.allocator_kwargs = allocator_kwargs or {}
        self.screener = screener

    @staticmethod
    def _slice_universe(data: MarketData, tickers: list[str]) -> MarketData:
        sub_prices = data.prices[tickers]
        sub_features: dict[str, pd.DataFrame] = {}
        for k, df in data.features.items():
            common = [t for t in tickers if t in df.columns]
            sub_features[k] = df[common] if common else df
        sub_cs = (
            data.cross_sectional.reindex(tickers)
            if data.cross_sectional is not None
            else None
        )
        if isinstance(data, AgentMarketData):
            return AgentMarketData(
                assets=list(tickers),
                prices=sub_prices,
                features=sub_features,
                future_features=dict(data.future_features),
                cross_sectional=sub_cs,
                risk_free_rate=data.risk_free_rate,
                risk_aversion=data.risk_aversion,
                corpus=data.corpus,
                clock=data.clock,
            )
        return MarketData(
            assets=list(tickers),
            prices=sub_prices,
            features=sub_features,
            future_features=dict(data.future_features),
            cross_sectional=sub_cs,
            risk_free_rate=data.risk_free_rate,
            risk_aversion=data.risk_aversion,
        )

    def _allocate_subset(
        self,
        data: MarketData,
        selected: list[str],
        current_weights: pd.Series | None,
    ) -> pd.Series:
        full_assets = list(data.prices.columns)
        sub_data = (
            self._slice_universe(data, selected)
            if len(selected) < len(full_assets)
            else data
        )
        expected_returns = self.returns_estimator.estimate(sub_data)
        cov_matrix = self.cov_estimator.estimate(sub_data)

        call_kwargs = dict(self.allocator_kwargs)
        if current_weights is not None and "current_weights" not in call_kwargs:
            call_kwargs["current_weights"] = current_weights.reindex(selected).fillna(
                0.0
            )

        result = self.allocator.allocate(
            sub_data,
            cov_matrix=cov_matrix,
            expected_returns=expected_returns,
            **call_kwargs,
        )
        sub_weights = (
            result.clean_weights()
            if hasattr(result, "clean_weights")
            else result.weights
        )
        return sub_weights.reindex(full_assets).fillna(0.0)

    def generate_weights(
        self,
        data: MarketData,
        current_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Screen universe first, optimize over screened subset, and reindex."""
        selected = self.screener.screen(data)
        return self._allocate_subset(data, selected, current_weights)

    async def agenerate_weights(
        self,
        data: MarketData,
        current_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Async counterpart to :meth:`generate_weights`."""
        selected = await self.screener.ascreen(data)
        return self._allocate_subset(data, selected, current_weights)


__all__ = [
    "BaseAssetScorer",
    "HeterogeneousSensibleScreener",
    "LLMSecondaryScorer",
    "OptionalFinBERTScorer",
    "QuantMomentumScorer",
    "ScreenedPipeline",
]
