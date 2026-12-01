"""Empirically clamped retrieval-augmented expert router (Asadi & Safabakhsh, 2026)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.meta import BaseMetaWeightingStrategy, FixedShareStrategy

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.models._invoke import invoke_structured_sync
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import RETRIEVAL_META
from pyalloq_agents.schemas.routers import RetrievalExpertScores


class RetrievalLLMMetaStrategy(BaseMetaWeightingStrategy):
    """Empirically clamped historical episode router with switching-margin control.

    Implements Asadi & Safabakhsh (2026, arXiv:2608.28252):
      - Encodes the current return/volatility regime state from causal history.
      - Retrieves the top-``M`` strictly non-overlapping past market episodes.
      - Passes each child allocator's realized episode mean return and extreme
        drawdown to the LLM evaluator.
      - **Strictly clamps** LLM utility predictions inside the retrieved empirical
        ``[min_utility, max_utility]`` bounds (barring extrapolation).
      - Applies a deterministic ``switching_margin`` suppressing unnecessary churn,
        and falls back cleanly to :class:`FixedShareStrategy` on abstention/failure.
    """

    def __init__(
        self,
        model: ModelLike,
        *,
        context: AgentRunContext | None = None,
        episode_length: int = 10,
        top_m_episodes: int = 3,
        switching_margin: float = 0.002,
        risk_aversion: float = 2.0,
        temperature_softmax: float = 4.0,
        prompt_template: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        self.adapter: BaseModelAdapter = as_model_adapter(model)
        self.context = context or AgentRunContext()
        self.episode_length = max(3, int(episode_length))
        self.top_m_episodes = max(1, int(top_m_episodes))
        self.switching_margin = float(max(0.0, switching_margin))
        self.risk_aversion = float(max(0.1, risk_aversion))
        self.temperature_softmax = float(max(0.1, temperature_softmax))
        self.prompt_template = prompt_template or RETRIEVAL_META
        self.base_seed = int(base_seed)
        self._fallback_strategy = FixedShareStrategy()
        self.last_clamped_utilities_: np.ndarray | None = None
        self.last_switched_: bool = False

    def estimate_cost(
        self, data: MarketData | None = None, *, n_rebalances: int = 1
    ) -> CostEstimate:
        """Estimate pre-flight LLM cost for retrieval routing."""
        return build_cost_estimate(
            calls=max(1, int(n_rebalances)),
            avg_input_tokens=360,
            avg_output_tokens=80,
            model_ids=[self.adapter.model_id],
            pricing=self.context.pricing,
            component="RetrievalLLMMetaStrategy",
        )

    def reset(self) -> None:
        """Reset transient tracking."""
        self.last_clamped_utilities_ = None
        self.last_switched_ = False

    def _retrieve_episodes(
        self, expert_returns: np.ndarray, asset_returns: np.ndarray | None
    ) -> list[dict[str, Any]]:
        t_steps, k_experts = expert_returns.shape
        ep_len = self.episode_length
        ref = (
            asset_returns
            if asset_returns is not None and len(asset_returns) == t_steps
            else expert_returns
        )
        if t_steps < 2 * ep_len:
            return []

        curr_win = ref[-ep_len:]
        curr_vec = np.array(
            [float(np.mean(curr_win)), float(np.std(curr_win))], dtype=np.float64
        )
        candidates: list[tuple[float, int]] = []
        # Strictly non-overlapping causal episodes prior to current window
        for start in range(0, t_steps - 2 * ep_len + 1, ep_len):
            past_win = ref[start : start + ep_len]
            past_vec = np.array(
                [float(np.mean(past_win)), float(np.std(past_win))], dtype=np.float64
            )
            dist = float(np.linalg.norm(curr_vec - past_vec))
            candidates.append((dist, start))

        candidates.sort(key=lambda x: x[0])
        selected: list[dict[str, Any]] = []
        for dist, start in candidates[: self.top_m_episodes]:
            ep_exp = expert_returns[start : start + ep_len]
            per_expert: list[dict[str, float]] = []
            for j in range(k_experts):
                col = ep_exp[:, j]
                mean_r = float(np.mean(col))
                var_r = float(np.var(col))
                util = mean_r - 0.5 * self.risk_aversion * var_r
                cum = np.cumprod(1.0 + col)
                peak = np.maximum.accumulate(cum)
                mdd = float(np.min(cum / np.maximum(peak, 1e-12) - 1.0))
                per_expert.append(
                    {
                        "expert_idx": float(j),
                        "mean_return": round(mean_r, 6),
                        "utility": round(util, 6),
                        "max_drawdown": round(mdd, 5),
                    }
                )
            selected.append(
                {
                    "episode_start_idx": start,
                    "similarity_distance": round(dist, 6),
                    "experts": per_expert,
                }
            )
        return selected

    def compute_meta_weights(
        self,
        expert_returns: np.ndarray,
        current_meta_weights: np.ndarray | None = None,
        *,
        asset_returns: np.ndarray | None = None,
        data: MarketData | None = None,
        child_names: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute empirically clamped retrieval meta-weights across ``K`` experts."""
        if expert_returns.ndim != 2 or expert_returns.shape[1] == 0:
            return np.ones(1, dtype=np.float64)
        t_steps, k_experts = expert_returns.shape
        if k_experts == 1 or t_steps < 2:
            return np.full(k_experts, 1.0 / max(1, k_experts), dtype=np.float64)

        episodes = self._retrieve_episodes(expert_returns, asset_returns)
        if not episodes:
            return self._fallback_strategy.compute_meta_weights(
                expert_returns, current_meta_weights=current_meta_weights
            )

        # Compute empirical clamping bounds per expert across retrieved episodes
        emp_lows = np.zeros(k_experts, dtype=np.float64)
        emp_highs = np.zeros(k_experts, dtype=np.float64)
        for j in range(k_experts):
            vals = [ep["experts"][j]["utility"] for ep in episodes]
            emp_lows[j] = float(min(vals))
            emp_highs[j] = float(max(vals))

        names = (
            list(child_names)
            if child_names is not None
            else [f"Expert_{j}" for j in range(k_experts)]
        )
        dummy_data = data or MarketData(
            prices=pd.DataFrame(np.ones((2, 1)), columns=["INDEX"])
        )
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(dummy_data, strict=self.context.fallback.strict)
        prompt = self.prompt_template.render_user(
            expert_names=", ".join(names),
            episodes_json=json.dumps(episodes, separators=(",", ":")),
        )
        resp = invoke_structured_sync(
            adapter=self.adapter,
            context=self.context,
            prompt_template=self.prompt_template,
            user_prompt=prompt,
            output_schema=RetrievalExpertScores,
            snapshot=snapshot,
            component="RetrievalLLMMetaStrategy",
            seed=self.base_seed,
        )
        if resp is None or resp.output.abstain:
            return self._fallback_strategy.compute_meta_weights(
                expert_returns, current_meta_weights=current_meta_weights
            )

        raw = resp.output.expert_utilities[:k_experts]
        if len(raw) < k_experts:
            raw = raw + [float(np.mean(emp_lows))] * (k_experts - len(raw))
        raw_arr = np.array(raw, dtype=np.float64)

        # Strict empirical clamping: bar extrapolation outside retrieved episode bounds
        clamped = np.clip(raw_arr, emp_lows, emp_highs)
        self.last_clamped_utilities_ = clamped

        scale = max(float(np.std(clamped)), 1e-4)
        logits = (clamped - np.max(clamped)) / scale
        w_new = np.exp(np.clip(self.temperature_softmax * logits, -20.0, 0.0))
        w_new = w_new / np.sum(w_new)

        # Switching margin suppresses rotation unless utility gain clears friction
        if current_meta_weights is not None and len(current_meta_weights) == k_experts:
            w_prev = np.maximum(np.asarray(current_meta_weights, dtype=np.float64), 0.0)
            s_prev = float(np.sum(w_prev))
            if s_prev > 1e-12:
                w_prev = w_prev / s_prev
                u_new = float(w_new @ clamped)
                u_prev = float(w_prev @ clamped)
                if (u_new - u_prev) < self.switching_margin:
                    self.last_switched_ = False
                    return w_prev

        self.last_switched_ = True
        return np.asarray(w_new, dtype=np.float64)


__all__ = ["RetrievalLLMMetaStrategy"]
