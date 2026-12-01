"""Optional native OpenAI Python SDK adapter."""

from __future__ import annotations

import time
from typing import Any, TypeVar

from pydantic import BaseModel, SecretStr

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
from pyalloq_agents.models.structured import (
    DecodeTier,
    arun_three_tier,
    build_schema_instruction,
    run_three_tier_sync,
)
from pyalloq_agents.schemas.lint import to_provider_json_schema

T = TypeVar("T", bound=BaseModel)


class OpenAIAdapter(BaseModelAdapter):
    """Wrap an ``openai.OpenAI`` / ``openai.AsyncOpenAI`` client or model spec."""

    def __init__(
        self,
        *,
        model_id: str = "gpt-4o-mini",
        client: Any | None = None,
        async_client: Any | None = None,
        api_key: str | SecretStr | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        base_url: str | None = None,
        model_family: str | None = None,
        knowledge_cutoff: KnowledgeCutoff = None,
        reasoning_effort: ReasoningEffortConfig | None = None,
    ) -> None:
        super().__init__(
            provider="openai",
            model_id=model_id,
            model_family=model_family or infer_model_family("openai", model_id),
            knowledge_cutoff=knowledge_cutoff,
            api_key=api_key,
            api_key_env=api_key_env,
            reasoning_effort=reasoning_effort,
            capabilities=ModelCapabilities(
                native_json_schema=True,
                json_object_mode=True,
                supports_seed=True,
                supports_logprobs=True,
            ),
        )
        self.base_url = base_url
        self._sync_client = client
        self._owns_sync = client is None
        self._async_client = async_client
        self._owns_async = async_client is None

    def _get_sync_client(self) -> Any:
        if self._sync_client is None:
            try:
                import openai
            except ImportError as exc:
                raise ImportError(
                    "OpenAIAdapter requires `openai>=1.50`. Install via "
                    "`pip install 'pyalloq-agents[openai]'` or use `OpenAICompatibleAdapter`."
                ) from exc
            kwargs: dict[str, Any] = {}
            key = self._get_api_key_value()
            if key:
                kwargs["api_key"] = key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._sync_client = openai.OpenAI(**kwargs)
            self._owns_sync = True
        return self._sync_client

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            try:
                import openai
            except ImportError as exc:
                raise ImportError(
                    "OpenAIAdapter requires `openai>=1.50`. Install via "
                    "`pip install 'pyalloq-agents[openai]'`."
                ) from exc
            kwargs: dict[str, Any] = {}
            key = self._get_api_key_value()
            if key:
                kwargs["api_key"] = key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._async_client = openai.AsyncOpenAI(**kwargs)
            self._owns_async = True
        return self._async_client

    def _build_kwargs(
        self,
        *,
        prompt: str,
        output_schema: type[BaseModel],
        system_prompt: str,
        temperature: float,
        seed: int | None,
        max_tokens: int | None,
        tier: DecodeTier,
        repair_hint: str | None,
    ) -> dict[str, Any]:
        sys_parts = [
            p for p in (system_prompt, build_schema_instruction(output_schema)) if p
        ]
        if repair_hint:
            sys_parts.append(repair_hint)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": "\n\n".join(sys_parts)},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(temperature),
        }
        if seed is not None:
            kwargs["seed"] = int(seed)
        if max_tokens is not None:
            kwargs["max_tokens"] = int(max_tokens)
        if self.reasoning_effort.effort != "none":
            kwargs["reasoning_effort"] = self.reasoning_effort.effort
        if tier == "native_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": output_schema.__name__,
                    "strict": True,
                    "schema": to_provider_json_schema(
                        output_schema, strict_objects=True
                    ),
                },
            }
        elif tier == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    @staticmethod
    def _extract_response(resp: Any) -> tuple[str, str, dict[str, Any]]:
        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise ProviderError(
                "OpenAI returned no choices.",
                reason=FallbackReason.REFUSAL,
                component="openai",
                retryable=True,
            )
        choice = choices[0]
        finish_reason = str(getattr(choice, "finish_reason", "stop") or "stop")
        msg = choice.message
        if getattr(msg, "refusal", None):
            raise ProviderError(
                f"OpenAI refused request: {msg.refusal}",
                reason=FallbackReason.REFUSAL,
                component="openai",
                retryable=True,
            )
        text = getattr(msg, "content", "") or ""
        usage_obj = getattr(resp, "usage", None)
        usage = TokenUsage(
            input_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
            total_tokens=getattr(usage_obj, "total_tokens", None),
        )
        return text, finish_reason, {"usage": usage}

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
        client = self._get_sync_client()

        def _invoke(
            tier: DecodeTier, repair_hint: str | None
        ) -> tuple[str, str, dict[str, Any]]:
            kwargs = self._build_kwargs(
                prompt=prompt,
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                tier=tier,
                repair_hint=repair_hint,
            )
            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception as exc:
                raise ProviderError(
                    f"OpenAI SDK error: {exc}",
                    reason=FallbackReason.PROVIDER_ERROR,
                    component="openai",
                    retryable=True,
                ) from exc
            return self._extract_response(resp)

        parsed, raw_text, finish_reason, used_tier, meta = run_three_tier_sync(
            provider=self.provider,
            model_id=self.model_id,
            output_schema=output_schema,
            supports_native=self.capabilities.native_json_schema,
            supports_json_object=self.capabilities.json_object_mode,
            invoke_tier=_invoke,
        )
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=meta.get("usage", TokenUsage()),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            finish_reason=finish_reason,
            decode_tier=used_tier,
            raw_text=raw_text,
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
        client = self._get_async_client()

        async def _invoke(
            tier: DecodeTier, repair_hint: str | None
        ) -> tuple[str, str, dict[str, Any]]:
            kwargs = self._build_kwargs(
                prompt=prompt,
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                tier=tier,
                repair_hint=repair_hint,
            )
            try:
                resp = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                raise ProviderError(
                    f"OpenAI async SDK error: {exc}",
                    reason=FallbackReason.PROVIDER_ERROR,
                    component="openai",
                    retryable=True,
                ) from exc
            return self._extract_response(resp)

        parsed, raw_text, finish_reason, used_tier, meta = await arun_three_tier(
            provider=self.provider,
            model_id=self.model_id,
            output_schema=output_schema,
            supports_native=self.capabilities.native_json_schema,
            supports_json_object=self.capabilities.json_object_mode,
            invoke_tier=_invoke,
        )
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=meta.get("usage", TokenUsage()),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            finish_reason=finish_reason,
            decode_tier=used_tier,
            raw_text=raw_text,
        )

    def close(self) -> None:
        if (
            self._sync_client is not None
            and self._owns_sync
            and hasattr(self._sync_client, "close")
        ):
            self._sync_client.close()
        self._sync_client = None

    async def aclose(self) -> None:
        self.close()
        if (
            self._async_client is not None
            and self._owns_async
            and hasattr(self._async_client, "close")
        ):
            await self._async_client.close()
        self._async_client = None

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["base_url"] = self.base_url
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self.base_url = state["base_url"]
        self._sync_client = None
        self._owns_sync = True
        self._async_client = None
        self._owns_async = True


__all__ = ["OpenAIAdapter"]
