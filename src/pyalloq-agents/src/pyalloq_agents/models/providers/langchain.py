"""Optional LangChain (``langchain-core`` ``BaseChatModel``) adapter."""

from __future__ import annotations

import logging
import time
from typing import Any, TypeVar

from pydantic import BaseModel

from pyalloq_agents.config import ReasoningEffortConfig
from pyalloq_agents.errors import FallbackReason, ProviderError, SchemaValidationError
from pyalloq_agents.models.base import (
    BaseModelAdapter,
    KnowledgeCutoff,
    ModelCapabilities,
    ModelResponse,
    TokenUsage,
    infer_model_family,
)
from pyalloq_agents.models.structured import (
    build_schema_instruction,
    validate_raw_structured,
)

logger = logging.getLogger("pyalloq_agents")

T = TypeVar("T", bound=BaseModel)


class LangChainAdapter(BaseModelAdapter):
    """Wrap any ``langchain_core.language_models.BaseChatModel``."""

    def __init__(
        self,
        chat_model: Any,
        *,
        model_id: str | None = None,
        model_family: str | None = None,
        knowledge_cutoff: KnowledgeCutoff = None,
        reasoning_effort: ReasoningEffortConfig | None = None,
    ) -> None:
        self.chat_model = chat_model
        resolved_id = (
            model_id
            or getattr(chat_model, "model_name", None)
            or getattr(chat_model, "model", None)
            or type(chat_model).__name__
        )
        super().__init__(
            provider="langchain",
            model_id=str(resolved_id),
            model_family=model_family
            or infer_model_family("langchain", str(resolved_id)),
            knowledge_cutoff=knowledge_cutoff,
            reasoning_effort=reasoning_effort,
            capabilities=ModelCapabilities(
                native_json_schema=True,
                json_object_mode=True,
                supports_seed=False,
                supports_logprobs=False,
            ),
        )

    @staticmethod
    def _build_messages(
        prompt: str,
        output_schema: type[BaseModel],
        system_prompt: str,
        *,
        include_schema_hint: bool,
    ) -> list[Any]:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
        except ImportError as exc:
            raise ImportError(
                "LangChainAdapter requires `langchain-core>=0.3`. Install via "
                "`pip install 'pyalloq-agents[langchain]'`."
            ) from exc
        sys_parts = [system_prompt] if system_prompt else []
        if include_schema_hint:
            sys_parts.append(build_schema_instruction(output_schema))
        msgs: list[Any] = []
        if sys_parts:
            msgs.append(SystemMessage(content="\n\n".join(sys_parts)))
        msgs.append(HumanMessage(content=prompt))
        return msgs

    @staticmethod
    def _extract_usage(raw_msg: Any) -> TokenUsage:
        meta = getattr(raw_msg, "usage_metadata", None) or {}
        if isinstance(meta, dict) and meta:
            return TokenUsage(
                input_tokens=int(meta.get("input_tokens", 0) or 0),
                output_tokens=int(meta.get("output_tokens", 0) or 0),
                total_tokens=meta.get("total_tokens"),
            )
        return TokenUsage()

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
        # Try native LangChain with_structured_output first; fallback to raw JSON invocation
        try:
            structured = self.chat_model.with_structured_output(
                output_schema, include_raw=True
            )
            msgs = self._build_messages(
                prompt, output_schema, system_prompt, include_schema_hint=False
            )
            res = structured.invoke(msgs)
            if isinstance(res, dict) and res.get("parsed") is not None:
                parsed = output_schema.model_validate(res["parsed"].model_dump())
                raw_msg = res.get("raw")
                usage = self._extract_usage(raw_msg)
                return ModelResponse(
                    output=parsed,
                    model_id=self.model_id,
                    provider=self.provider,
                    model_family=self.model_family,
                    usage=usage,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    decode_tier="native_schema",
                    raw_text=parsed.model_dump_json(),
                )
        except (
            NotImplementedError,
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
        ) as exc:
            # Fall through to raw prompt + Pydantic extraction if structured binding failed
            logger.debug("LangChain structured binding fallback: %s", exc)
            last_structured_err: Exception | None = exc
        else:
            last_structured_err = None

        msgs = self._build_messages(
            prompt, output_schema, system_prompt, include_schema_hint=True
        )
        try:
            raw_msg = self.chat_model.invoke(msgs)
        except Exception as exc:
            raise ProviderError(
                f"LangChain invoke error: {exc} (prior: {last_structured_err})",
                reason=FallbackReason.PROVIDER_ERROR,
                component="langchain",
                retryable=True,
            ) from exc
        content = getattr(raw_msg, "content", "")
        text = content if isinstance(content, str) else str(content)
        parsed = validate_raw_structured(text, output_schema, component="langchain")
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=self._extract_usage(raw_msg),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            decode_tier="text_extract",
            raw_text=text,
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
        try:
            structured = self.chat_model.with_structured_output(
                output_schema, include_raw=True
            )
            msgs = self._build_messages(
                prompt, output_schema, system_prompt, include_schema_hint=False
            )
            res = await structured.ainvoke(msgs)
            if isinstance(res, dict) and res.get("parsed") is not None:
                parsed = output_schema.model_validate(res["parsed"].model_dump())
                raw_msg = res.get("raw")
                return ModelResponse(
                    output=parsed,
                    model_id=self.model_id,
                    provider=self.provider,
                    model_family=self.model_family,
                    usage=self._extract_usage(raw_msg),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    decode_tier="native_schema",
                    raw_text=parsed.model_dump_json(),
                )
        except (
            NotImplementedError,
            SchemaValidationError,
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
        ) as exc:
            logger.debug("LangChain async structured binding fallback: %s", exc)

        msgs = self._build_messages(
            prompt, output_schema, system_prompt, include_schema_hint=True
        )
        try:
            raw_msg = await self.chat_model.ainvoke(msgs)
        except Exception as exc:
            raise ProviderError(
                f"LangChain ainvoke error: {exc}",
                reason=FallbackReason.PROVIDER_ERROR,
                component="langchain",
                retryable=True,
            ) from exc
        content = getattr(raw_msg, "content", "")
        text = content if isinstance(content, str) else str(content)
        parsed = validate_raw_structured(text, output_schema, component="langchain")
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=self._extract_usage(raw_msg),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            decode_tier="text_extract",
            raw_text=text,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["chat_model"] = self.chat_model
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self.chat_model = state["chat_model"]


__all__ = ["LangChainAdapter"]
