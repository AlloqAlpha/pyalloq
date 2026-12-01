"""ContestTrade realized-Sharpe internal contest meta-strategy."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from pyalloq_core.data import MarketData
from pyalloq_core.meta import BaseMetaWeightingStrategy

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.models._invoke import invoke_structured_sync
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import CONTEST_JUDGE
from pyalloq_agents.schemas.routers import ContestJudgeScores


class ContestWeightingMetaStrategy(BaseMetaWeightingStrategy):
    """Two-level Quantify-Predict-Allocate internal contest meta-weighting (ContestTrade).

    Scores child allocators by trailing realized Sharpe ratio, optionally blended
    with a blinded 1-5 rubric LLM judge panel (``judge=None`` by default), and
    allocates capital proportionally across positive-Sharpe experts.
    """

    def __init__(
        self,
        *,
        judge: ModelLike | None = None,
        context: AgentRunContext | None = None,
        forgetting_factor: float = 0.96,
        judge_blend_weight: float = 0.25,
        min_sharpe_floor: float = 0.0,
        prompt_template: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        self.judge_adapter: BaseModelAdapter | None = (
            as_model_adapter(judge) if judge is not None else None
        )
        self.context = context or AgentRunContext()
        self.forgetting_factor = float(np.clip(forgetting_factor, 0.70, 1.0))
        self.judge_blend_weight = float(np.clip(judge_blend_weight, 0.0, 0.50))
        self.min_sharpe_floor = float(min_sharpe_floor)
        self.prompt_template = prompt_template or CONTEST_JUDGE
        self.base_seed = int(base_seed)
        self.last_expert_scores_: np.ndarray | None = None

    def estimate_cost(
        self, data: MarketData | None = None, *, n_rebalances: int = 1
    ) -> CostEstimate:
        """Estimate pre-flight LLM cost (0 calls when ``judge=None``)."""
        if self.judge_adapter is None:
            return build_cost_estimate(
                calls=0,
                avg_input_tokens=0,
                avg_output_tokens=0,
                model_ids=[],
                component="ContestWeightingMetaStrategy",
            )
        return build_cost_estimate(
            calls=max(1, int(n_rebalances)),
            avg_input_tokens=280,
            avg_output_tokens=70,
            model_ids=[self.judge_adapter.model_id],
            pricing=self.context.pricing,
            component="ContestWeightingMetaStrategy",
        )

    def reset(self) -> None:
        """Reset transient expert score history."""
        self.last_expert_scores_ = None

    def _compute_realized_sharpes(self, expert_returns: np.ndarray) -> np.ndarray:
        t_steps, _k_experts = expert_returns.shape
        decay = np.array(
            [self.forgetting_factor ** (t_steps - 1 - t) for t in range(t_steps)],
            dtype=np.float64,
        )
        decay /= np.sum(decay)
        mean_r = decay @ expert_returns
        centered = expert_returns - mean_r[None, :]
        vol_r = np.sqrt(np.maximum(decay @ (centered**2), 1e-8))
        sharpes: np.ndarray = (mean_r / vol_r) * np.sqrt(252.0)
        return sharpes

    def _query_judge_scores(
        self,
        sharpes: np.ndarray,
        expert_returns: np.ndarray,
        data: MarketData | None,
    ) -> np.ndarray | None:
        if self.judge_adapter is None:
            return None
        k_experts = len(sharpes)
        profiles: list[dict[str, Any]] = []
        for idx in range(k_experts):
            col = expert_returns[:, idx]
            cum = np.cumprod(1.0 + col)
            peak = np.maximum.accumulate(cum)
            mdd = float(np.min(cum / np.maximum(peak, 1e-12) - 1.0))
            profiles.append(
                {
                    "expert_id": f"Expert_{idx}",
                    "trailing_sharpe": round(float(sharpes[idx]), 4),
                    "mean_daily_bps": round(float(np.mean(col) * 10_000.0), 3),
                    "max_drawdown": round(mdd, 4),
                }
            )
        dummy_data = data
        if dummy_data is None:
            import pandas as pd

            dummy_data = MarketData(
                prices=pd.DataFrame(
                    np.ones((2, 1)),
                    columns=["INDEX"],
                )
            )
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(dummy_data, strict=self.context.fallback.strict)
        prompt = self.prompt_template.render_user(
            expert_profiles=json.dumps(profiles, separators=(",", ":"))
        )
        resp = invoke_structured_sync(
            adapter=self.judge_adapter,
            context=self.context,
            prompt_template=self.prompt_template,
            user_prompt=prompt,
            output_schema=ContestJudgeScores,
            snapshot=snapshot,
            component="ContestWeightingMetaStrategy",
            seed=self.base_seed,
        )
        if resp is None or resp.output.abstain:
            return None
        raw_scores = resp.output.expert_scores[:k_experts]
        if len(raw_scores) < k_experts:
            raw_scores = raw_scores + [3.0] * (k_experts - len(raw_scores))
        # Normalize 1..5 rubric onto [-1, +2] Sharpe-compatible scale
        return (np.array(raw_scores, dtype=np.float64) - 2.5) * 0.8

    def compute_meta_weights(
        self,
        expert_returns: np.ndarray,
        current_meta_weights: np.ndarray | None = None,
        *,
        data: MarketData | None = None,
        child_names: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute capital allocation weights across ``K`` child allocators."""
        if expert_returns.ndim != 2 or expert_returns.shape[1] == 0:
            return np.ones(1, dtype=np.float64)
        t_steps, k_experts = expert_returns.shape
        if k_experts == 1 or t_steps < 2:
            return np.full(k_experts, 1.0 / max(1, k_experts), dtype=np.float64)

        sharpes = self._compute_realized_sharpes(expert_returns)
        judge_scores = self._query_judge_scores(sharpes, expert_returns, data)

        if judge_scores is not None:
            combined = (
                1.0 - self.judge_blend_weight
            ) * sharpes + self.judge_blend_weight * judge_scores
        else:
            combined = sharpes

        self.last_expert_scores_ = combined.copy()
        excess = np.maximum(0.0, combined - self.min_sharpe_floor)
        tot = float(np.sum(excess))
        if tot > 1e-12:
            return np.asarray(excess / tot, dtype=np.float64)

        # If all experts underperform floor, fall back gracefully via softmax / equal
        if np.any(np.isfinite(combined)):
            shifted = combined - np.max(combined)
            w = np.exp(np.clip(shifted, -15.0, 0.0))
            return np.asarray(w / np.sum(w), dtype=np.float64)
        return np.full(k_experts, 1.0 / k_experts, dtype=np.float64)


__all__ = ["ContestWeightingMetaStrategy"]
