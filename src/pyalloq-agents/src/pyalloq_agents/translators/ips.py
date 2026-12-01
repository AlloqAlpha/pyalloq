"""Qualitative-to-quantitative IPS constraint translator."""

from __future__ import annotations

from typing import Any

from pyalloq_core.data import MarketData

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.models._invoke import ainvoke_structured, invoke_structured_sync
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import IPS_CONSTRAINT_PATCH
from pyalloq_agents.schemas.ips import IPSConstraintPatch, IPSConstraintSchema


class IPSConstraintTranslator:
    """Translates qualitative risk memos into monotonically tightened IPS mandates."""

    def __init__(
        self,
        model: ModelLike,
        *,
        base_schema: IPSConstraintSchema | None = None,
        context: AgentRunContext | None = None,
        prompt_template: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        self.adapter: BaseModelAdapter = as_model_adapter(model)
        self.base_schema = base_schema or IPSConstraintSchema()
        self.context = context or AgentRunContext()
        self.prompt_template = prompt_template or IPS_CONSTRAINT_PATCH
        self.base_seed = int(base_seed)

    def estimate_cost(
        self, data: MarketData | None = None, *, n_rebalances: int = 1
    ) -> CostEstimate:
        """Estimate pre-flight cost for IPS translation calls."""
        return build_cost_estimate(
            calls=max(1, int(n_rebalances)),
            avg_input_tokens=320,
            avg_output_tokens=90,
            model_ids=[self.adapter.model_id],
            pricing=self.context.pricing,
            component="IPSConstraintTranslator",
        )

    def reset(self) -> None:
        """Reset transient state (stateless helper)."""

    def translate(
        self,
        data: MarketData,
        *,
        memo: str = "Standard mandate review.",
    ) -> IPSConstraintSchema:
        """Synchronously translate ``memo`` + market context into a tightened IPS."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        prompt = self.prompt_template.render_user(
            memo=memo, context=snapshot.to_prompt_context()
        )
        resp = invoke_structured_sync(
            adapter=self.adapter,
            context=self.context,
            prompt_template=self.prompt_template,
            user_prompt=prompt,
            output_schema=IPSConstraintPatch,
            snapshot=snapshot,
            component="IPSConstraintTranslator",
            seed=self.base_seed,
        )
        if resp is None:
            return self.base_schema
        return self.base_schema.tighten_with(resp.output)

    async def atranslate(
        self,
        data: MarketData,
        *,
        memo: str = "Standard mandate review.",
    ) -> IPSConstraintSchema:
        """Async counterpart to :meth:`translate`."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        prompt = self.prompt_template.render_user(
            memo=memo, context=snapshot.to_prompt_context()
        )
        resp = await ainvoke_structured(
            adapter=self.adapter,
            context=self.context,
            prompt_template=self.prompt_template,
            user_prompt=prompt,
            output_schema=IPSConstraintPatch,
            snapshot=snapshot,
            component="IPSConstraintTranslator",
            seed=self.base_seed,
        )
        if resp is None:
            return self.base_schema
        return self.base_schema.tighten_with(resp.output)

    @staticmethod
    def to_risk_certificate(schema: IPSConstraintSchema) -> Any:
        """Convert ``IPSConstraintSchema`` into ``pyalloq``'s ``RiskCertificate``."""
        try:
            from pyalloq.classical.optimizers.conformal import RiskCertificate
        except ImportError as exc:
            raise ImportError(
                "Converting to RiskCertificate requires the full `pyalloq` package."
            ) from exc

        return RiskCertificate(
            max_gross_leverage=schema.max_gross_leverage,
            max_turnover=schema.max_turnover,
            max_annual_volatility=schema.max_annual_volatility,
            min_cash_buffer=schema.min_cash_buffer,
            max_asset_weight=schema.max_asset_weight,
            min_asset_weight=schema.min_asset_weight,
            restricted_assets=schema.restricted_assets,
            rationale=schema.rationale,
        )


__all__ = ["IPSConstraintTranslator"]
