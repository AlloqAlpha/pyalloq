"""Optional Pydantic AI (``pydantic-ai``) Model and Agent adapter."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, TypeVar

from pydantic import BaseModel

from pyalloq_agents.config import ReasoningEffortConfig
from pyalloq_agents.errors import FallbackReason, ProviderError
from pyalloq_agents.models.base import (
    BaseModelAdapter,
    KnowledgeCutoff,
    ModelCapabilities,
    ModelResponse,
    TokenUsage,
    infer_model_family,
)

logger = logging.getLogger("pyalloq_agents")

T = TypeVar("T", bound=BaseModel)


class PydanticAIAdapter(BaseModelAdapter):
    """Wrap a ``pydantic_ai.models.Model`` or ``pydantic_ai.Agent`` instance."""

    def __init__(
        self,
        model_or_agent: Any,
        *,
        model_id: str | None = None,
        model_family: str | None = None,
        knowledge_cutoff: KnowledgeCutoff = None,
        reasoning_effort: ReasoningEffortConfig | None = None,
    ) -> None:
        self.model_or_agent = model_or_agent
        resolved_id = model_id or getattr(model_or_agent, "model_name", None)
        if not resolved_id and hasattr(model_or_agent, "model"):
            resolved_id = getattr(model_or_agent.model, "model_name", None)
        resolved_id_str = str(resolved_id or type(model_or_agent).__name__)
        super().__init__(
            provider="pydantic_ai",
            model_id=resolved_id_str,
            model_family=model_family
            or infer_model_family("pydantic_ai", resolved_id_str),
            knowledge_cutoff=knowledge_cutoff,
            reasoning_effort=reasoning_effort,
            capabilities=ModelCapabilities(
                native_json_schema=True,
                json_object_mode=True,
                supports_seed=False,
                supports_logprobs=False,
            ),
        )

    def _run_agent(self, output_schema: type[T], system_prompt: str) -> Any:
        try:
            from pydantic_ai import Agent
        except ImportError as exc:
            raise ImportError(
                "PydanticAIAdapter requires `pydantic-ai>=1.0`. Install via "
                "`pip install 'pyalloq-agents[pydantic-ai]'`."
            ) from exc

        if isinstance(self.model_or_agent, Agent):
            base_model = self.model_or_agent.model
            return Agent(
                base_model,
                output_type=output_schema,
                instructions=system_prompt or None,
            )
        return Agent(
            self.model_or_agent,
            output_type=output_schema,
            instructions=system_prompt or None,
        )

    @staticmethod
    def _extract_result(
        res: Any, output_schema: type[T]
    ) -> tuple[T, TokenUsage, tuple[dict[str, Any], ...]]:
        output = res.output
        parsed = (
            output
            if isinstance(output, output_schema)
            else output_schema.model_validate(
                output.model_dump() if isinstance(output, BaseModel) else output
            )
        )
        usage_obj = res.usage() if hasattr(res, "usage") else None
        usage = TokenUsage(
            input_tokens=int(
                getattr(usage_obj, "input_tokens", 0)
                or getattr(usage_obj, "request_tokens", 0)
                or 0
            ),
            output_tokens=int(
                getattr(usage_obj, "output_tokens", 0)
                or getattr(usage_obj, "response_tokens", 0)
                or 0
            ),
            total_tokens=getattr(usage_obj, "total_tokens", None),
        )
        msgs: tuple[dict[str, Any], ...] = ()
        if hasattr(res, "all_messages_json"):
            try:
                raw_msgs = json.loads(res.all_messages_json().decode("utf-8"))
                if isinstance(raw_msgs, list):
                    msgs = tuple(m for m in raw_msgs if isinstance(m, dict))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                logger.debug("Could not decode all_messages_json(): %s", exc)
        return parsed, usage, msgs

    def generate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        t0 = time.perf_counter()
        agent = self._run_agent(output_schema, system_prompt)
        try:
            res = agent.run_sync(prompt)
        except Exception as exc:
            raise ProviderError(
                f"Pydantic AI run_sync failed: {exc}",
                reason=FallbackReason.PROVIDER_ERROR,
                component="pydantic_ai",
                retryable=True,
            ) from exc
        parsed, usage, msgs = self._extract_result(res, output_schema)
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=usage,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            decode_tier="native_schema",
            raw_text=parsed.model_dump_json(),
            raw_messages=msgs,
        )

    async def agenerate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        t0 = time.perf_counter()
        agent = self._run_agent(output_schema, system_prompt)
        try:
            res = await agent.run(prompt)
        except Exception as exc:
            raise ProviderError(
                f"Pydantic AI run failed: {exc}",
                reason=FallbackReason.PROVIDER_ERROR,
                component="pydantic_ai",
                retryable=True,
            ) from exc
        parsed, usage, msgs = self._extract_result(res, output_schema)
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=usage,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            decode_tier="native_schema",
            raw_text=parsed.model_dump_json(),
            raw_messages=msgs,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["model_or_agent"] = self.model_or_agent
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self.model_or_agent = state["model_or_agent"]


__all__ = ["PydanticAIAdapter"]
