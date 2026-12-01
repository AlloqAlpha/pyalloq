"""Optional native Google Gemini (``google-genai``) adapter."""

from __future__ import annotations

import os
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
)
from pyalloq_agents.models.structured import (
    DecodeTier,
    arun_three_tier,
    build_schema_instruction,
    run_three_tier_sync,
)
from pyalloq_agents.schemas.lint import to_provider_json_schema

T = TypeVar("T", bound=BaseModel)


class GeminiAdapter(BaseModelAdapter):
    """Wrap a ``google.genai.Client`` or Gemini model string."""

    def __init__(
        self,
        *,
        model_id: str = "gemini-2.5-flash",
        client: Any | None = None,
        api_key: str | SecretStr | None = None,
        api_key_env: str | None = "GEMINI_API_KEY",
        model_family: str = "google",
        knowledge_cutoff: KnowledgeCutoff = None,
        reasoning_effort: ReasoningEffortConfig | None = None,
    ) -> None:
        super().__init__(
            provider="gemini",
            model_id=model_id,
            model_family=model_family,
            knowledge_cutoff=knowledge_cutoff,
            api_key=api_key,
            api_key_env=api_key_env,
            reasoning_effort=reasoning_effort,
            capabilities=ModelCapabilities(
                native_json_schema=True,
                json_object_mode=True,
                supports_seed=True,
                supports_logprobs=False,
            ),
        )
        if self.api_key is None and os.environ.get("GOOGLE_API_KEY"):
            self.api_key = SecretStr(os.environ["GOOGLE_API_KEY"])
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise ImportError(
                    "GeminiAdapter requires `google-genai>=1.0`. Install via "
                    "`pip install 'pyalloq-agents[gemini]'`."
                ) from exc
            key = self._get_api_key_value()
            self._client = genai.Client(api_key=key) if key else genai.Client()
            self._owns_client = True
        return self._client

    def _build_config(
        self,
        *,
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
        cfg: dict[str, Any] = {
            "temperature": float(temperature),
            "system_instruction": "\n\n".join(sys_parts),
        }
        if seed is not None:
            cfg["seed"] = int(seed)
        if max_tokens is not None:
            cfg["max_output_tokens"] = int(max_tokens)
        if tier in ("native_schema", "json_object"):
            cfg["response_mime_type"] = "application/json"
        if tier == "native_schema":
            # Gemini response_schema prefers flattened nullable fields without additionalProperties
            cfg["response_schema"] = to_provider_json_schema(
                output_schema, strict_objects=False, flatten_nullable=True
            )
        return cfg

    @staticmethod
    def _extract_response(resp: Any) -> tuple[str, str, dict[str, Any]]:
        text = getattr(resp, "text", None) or ""
        usage_meta = getattr(resp, "usage_metadata", None)
        usage = TokenUsage(
            input_tokens=int(getattr(usage_meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage_meta, "candidates_token_count", 0) or 0),
            total_tokens=getattr(usage_meta, "total_token_count", None),
        )
        finish_reason = "stop"
        cands = getattr(resp, "candidates", None) or []
        if cands:
            fr = getattr(cands[0], "finish_reason", None)
            if fr is not None:
                finish_reason = str(fr).lower()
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
        client = self._get_client()

        def _invoke(
            tier: DecodeTier, repair_hint: str | None
        ) -> tuple[str, str, dict[str, Any]]:
            cfg = self._build_config(
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                tier=tier,
                repair_hint=repair_hint,
            )
            try:
                resp = client.models.generate_content(
                    model=self.model_id, contents=prompt, config=cfg
                )
            except Exception as exc:
                raise ProviderError(
                    f"Gemini SDK error: {exc}",
                    reason=FallbackReason.PROVIDER_ERROR,
                    component="gemini",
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
        client = self._get_client()

        async def _invoke(
            tier: DecodeTier, repair_hint: str | None
        ) -> tuple[str, str, dict[str, Any]]:
            cfg = self._build_config(
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                tier=tier,
                repair_hint=repair_hint,
            )
            try:
                resp = await client.aio.models.generate_content(
                    model=self.model_id, contents=prompt, config=cfg
                )
            except Exception as exc:
                raise ProviderError(
                    f"Gemini async SDK error: {exc}",
                    reason=FallbackReason.PROVIDER_ERROR,
                    component="gemini",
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

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._client = None
        self._owns_client = True


__all__ = ["GeminiAdapter"]
