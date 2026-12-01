"""Zero-SDK OpenAI-compatible HTTP adapter (OpenRouter, Ollama, vLLM, LM Studio)."""

from __future__ import annotations

import math
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, SecretStr

from pyalloq_agents._runtime import (
    ProviderCircuitBreaker,
    TokenBucketRateLimiter,
    compute_backoff_delay,
)
from pyalloq_agents.config import (
    CircuitBreakerConfig,
    RateLimitConfig,
    ReasoningEffortConfig,
    RetryPolicy,
)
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


class OpenAICompatibleAdapter(BaseModelAdapter):
    """Zero-SDK ``httpx`` adapter for any OpenAI-compatible ``/chat/completions`` API.

    Supports OpenRouter, Ollama, vLLM, LM Studio, Together, Groq, and OpenAI-compatible
    endpoints for Gemini and Mistral using only ``httpx`` + ``pydantic``.
    Also satisfies :class:`LogitProvider` when ``capabilities.supports_logprobs=True``.
    """

    def __init__(
        self,
        *,
        model_id: str,
        base_url: str = "https://openrouter.ai/api/v1",
        provider: str = "openai_compatible",
        model_family: str | None = None,
        knowledge_cutoff: KnowledgeCutoff = None,
        api_key: str | SecretStr | None = None,
        api_key_env: str | None = "OPENROUTER_API_KEY",
        extra_headers: dict[str, str] | None = None,
        retry_policy: RetryPolicy | None = None,
        rate_limit: RateLimitConfig | None = None,
        circuit_breaker: CircuitBreakerConfig | None = None,
        reasoning_effort: ReasoningEffortConfig | None = None,
        capabilities: ModelCapabilities | None = None,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            provider=provider,
            model_id=model_id,
            model_family=model_family or infer_model_family(provider, model_id),
            knowledge_cutoff=knowledge_cutoff,
            api_key=api_key,
            api_key_env=api_key_env,
            reasoning_effort=reasoning_effort,
            capabilities=capabilities
            or ModelCapabilities(
                native_json_schema=True,
                json_object_mode=True,
                supports_seed=True,
                supports_logprobs=False,
            ),
        )
        self.base_url = base_url.rstrip("/")
        self.extra_headers = dict(extra_headers or {})
        self.retry_policy = retry_policy or RetryPolicy()
        self.rate_limit = rate_limit or RateLimitConfig()
        self.circuit_breaker_config = circuit_breaker or CircuitBreakerConfig()
        self._rate_limiter = TokenBucketRateLimiter(self.rate_limit)
        self._circuit_breaker = ProviderCircuitBreaker(self.circuit_breaker_config)
        self._sync_client: httpx.Client | None = http_client
        self._owns_sync_client: bool = http_client is None
        self._async_client: httpx.AsyncClient | None = async_http_client
        self._owns_async_client: bool = async_http_client is None

    def _get_sync_client(self) -> httpx.Client:
        if self._sync_client is None:
            timeout = httpx.Timeout(
                connect=self.retry_policy.connect_timeout_seconds,
                read=self.retry_policy.read_timeout_seconds,
                write=self.retry_policy.read_timeout_seconds,
                pool=self.retry_policy.connect_timeout_seconds,
            )
            self._sync_client = httpx.Client(base_url=self.base_url, timeout=timeout)
            self._owns_sync_client = True
        return self._sync_client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            timeout = httpx.Timeout(
                connect=self.retry_policy.connect_timeout_seconds,
                read=self.retry_policy.read_timeout_seconds,
                write=self.retry_policy.read_timeout_seconds,
                pool=self.retry_policy.connect_timeout_seconds,
            )
            self._async_client = httpx.AsyncClient(
                base_url=self.base_url, timeout=timeout
            )
            self._owns_async_client = True
        return self._async_client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        key = self._get_api_key_value()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _endpoint_url(self) -> str:
        # Handle clients with or without base_url configured
        return f"{self.base_url}/chat/completions"

    def _build_payload(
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
        messages: list[dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(sys_parts)},
            {"role": "user", "content": prompt},
        ]
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": float(temperature),
        }
        if seed is not None and self.capabilities.supports_seed:
            payload["seed"] = int(seed)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if self.reasoning_effort.effort != "none":
            payload["reasoning_effort"] = self.reasoning_effort.effort

        if tier == "native_schema":
            payload["response_format"] = {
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
            payload["response_format"] = {"type": "json_object"}
        return payload

    @staticmethod
    def _parse_http_response(
        resp: httpx.Response, *, provider: str
    ) -> tuple[str, str, dict[str, Any]]:
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                f"{provider} returned empty choices.",
                reason=FallbackReason.REFUSAL,
                component=provider,
                retryable=True,
            )
        choice = choices[0]
        finish_reason = str(choice.get("finish_reason") or "stop")
        msg = choice.get("message") or {}
        if msg.get("refusal"):
            raise ProviderError(
                f"{provider} refused request: {msg['refusal']}",
                reason=FallbackReason.REFUSAL,
                component=provider,
                retryable=True,
            )
        raw_content = msg.get("content")
        text = raw_content if isinstance(raw_content, str) else ""
        usage_raw = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
            total_tokens=(
                int(usage_raw["total_tokens"])
                if usage_raw.get("total_tokens") is not None
                else None
            ),
        )
        return text, finish_reason, {"usage": usage, "raw": data}

    @staticmethod
    def _parse_retry_after(resp: httpx.Response) -> float | None:
        val = resp.headers.get("Retry-After")
        if val is None:
            return None
        try:
            return float(val)
        except ValueError:
            return None

    def _post_with_retry_sync(self, payload: dict[str, Any]) -> httpx.Response:
        self._circuit_breaker.check(self.provider)
        client = self._get_sync_client()
        url = self._endpoint_url()
        last_exc: Exception | None = None

        for attempt in range(self.retry_policy.max_retries + 1):
            self._rate_limiter.acquire()
            try:
                resp = client.post(url, json=payload, headers=self._headers())
            except httpx.TimeoutException as exc:
                last_exc = exc
                self._circuit_breaker.record_failure(self.provider)
                if attempt < self.retry_policy.max_retries:
                    time.sleep(compute_backoff_delay(attempt, self.retry_policy))
                    continue
                raise ProviderError(
                    f"{self.provider} request timed out: {exc}",
                    reason=FallbackReason.TIMEOUT,
                    component=self.provider,
                    retryable=True,
                ) from exc
            except httpx.HTTPError as exc:
                last_exc = exc
                self._circuit_breaker.record_failure(self.provider)
                if attempt < self.retry_policy.max_retries:
                    time.sleep(compute_backoff_delay(attempt, self.retry_policy))
                    continue
                raise ProviderError(
                    f"{self.provider} HTTP transport error: {exc}",
                    reason=FallbackReason.PROVIDER_ERROR,
                    component=self.provider,
                    retryable=True,
                ) from exc

            if resp.status_code < 400:
                self._circuit_breaker.record_success(self.provider)
                return resp

            if resp.status_code in self.retry_policy.retryable_status_codes:
                self._circuit_breaker.record_failure(self.provider)
                if attempt < self.retry_policy.max_retries:
                    delay = compute_backoff_delay(
                        attempt,
                        self.retry_policy,
                        retry_after=self._parse_retry_after(resp),
                    )
                    time.sleep(delay)
                    continue
                reason = (
                    FallbackReason.RATE_LIMITED
                    if resp.status_code == 429
                    else FallbackReason.PROVIDER_ERROR
                )
                raise ProviderError(
                    f"{self.provider} HTTP {resp.status_code}: {resp.text[:300]}",
                    reason=reason,
                    component=self.provider,
                    retryable=True,
                )

            # Non-retryable 4xx (e.g., HTTP 400 unsupported json_schema)
            raise ProviderError(
                f"{self.provider} HTTP {resp.status_code}: {resp.text[:300]}",
                reason=FallbackReason.PROVIDER_ERROR,
                component=self.provider,
                retryable=(resp.status_code == 400),
                downgrade_tier=(resp.status_code == 400),
            )

        raise ProviderError(
            f"{self.provider} failed after retries: {last_exc}",
            reason=FallbackReason.PROVIDER_ERROR,
            component=self.provider,
            retryable=True,
        )

    async def _apost_with_retry(self, payload: dict[str, Any]) -> httpx.Response:
        import asyncio

        self._circuit_breaker.check(self.provider)
        client = self._get_async_client()
        url = self._endpoint_url()
        last_exc: Exception | None = None

        for attempt in range(self.retry_policy.max_retries + 1):
            await self._rate_limiter.aacquire()
            try:
                resp = await client.post(url, json=payload, headers=self._headers())
            except httpx.TimeoutException as exc:
                last_exc = exc
                self._circuit_breaker.record_failure(self.provider)
                if attempt < self.retry_policy.max_retries:
                    await asyncio.sleep(
                        compute_backoff_delay(attempt, self.retry_policy)
                    )
                    continue
                raise ProviderError(
                    f"{self.provider} async request timed out: {exc}",
                    reason=FallbackReason.TIMEOUT,
                    component=self.provider,
                    retryable=True,
                ) from exc
            except httpx.HTTPError as exc:
                last_exc = exc
                self._circuit_breaker.record_failure(self.provider)
                if attempt < self.retry_policy.max_retries:
                    await asyncio.sleep(
                        compute_backoff_delay(attempt, self.retry_policy)
                    )
                    continue
                raise ProviderError(
                    f"{self.provider} async HTTP error: {exc}",
                    reason=FallbackReason.PROVIDER_ERROR,
                    component=self.provider,
                    retryable=True,
                ) from exc

            if resp.status_code < 400:
                self._circuit_breaker.record_success(self.provider)
                return resp

            if resp.status_code in self.retry_policy.retryable_status_codes:
                self._circuit_breaker.record_failure(self.provider)
                if attempt < self.retry_policy.max_retries:
                    delay = compute_backoff_delay(
                        attempt,
                        self.retry_policy,
                        retry_after=self._parse_retry_after(resp),
                    )
                    await asyncio.sleep(delay)
                    continue
                reason = (
                    FallbackReason.RATE_LIMITED
                    if resp.status_code == 429
                    else FallbackReason.PROVIDER_ERROR
                )
                raise ProviderError(
                    f"{self.provider} HTTP {resp.status_code}: {resp.text[:300]}",
                    reason=reason,
                    component=self.provider,
                    retryable=True,
                )

            raise ProviderError(
                f"{self.provider} HTTP {resp.status_code}: {resp.text[:300]}",
                reason=FallbackReason.PROVIDER_ERROR,
                component=self.provider,
                retryable=(resp.status_code == 400),
                downgrade_tier=(resp.status_code == 400),
            )

        raise ProviderError(
            f"{self.provider} async failed after retries: {last_exc}",
            reason=FallbackReason.PROVIDER_ERROR,
            component=self.provider,
            retryable=True,
        )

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

        def _invoke(
            tier: DecodeTier, repair_hint: str | None
        ) -> tuple[str, str, dict[str, Any]]:
            payload = self._build_payload(
                prompt=prompt,
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                tier=tier,
                repair_hint=repair_hint,
            )
            resp = self._post_with_retry_sync(payload)
            return self._parse_http_response(resp, provider=self.provider)

        parsed, raw_text, finish_reason, used_tier, meta = run_three_tier_sync(
            provider=self.provider,
            model_id=self.model_id,
            output_schema=output_schema,
            supports_native=self.capabilities.native_json_schema,
            supports_json_object=self.capabilities.json_object_mode,
            invoke_tier=_invoke,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage: TokenUsage = meta.get("usage", TokenUsage())
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=usage,
            latency_ms=latency_ms,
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

        async def _invoke(
            tier: DecodeTier, repair_hint: str | None
        ) -> tuple[str, str, dict[str, Any]]:
            payload = self._build_payload(
                prompt=prompt,
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                tier=tier,
                repair_hint=repair_hint,
            )
            resp = await self._apost_with_retry(payload)
            return self._parse_http_response(resp, provider=self.provider)

        parsed, raw_text, finish_reason, used_tier, meta = await arun_three_tier(
            provider=self.provider,
            model_id=self.model_id,
            output_schema=output_schema,
            supports_native=self.capabilities.native_json_schema,
            supports_json_object=self.capabilities.json_object_mode,
            invoke_tier=_invoke,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage: TokenUsage = meta.get("usage", TokenUsage())
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            decode_tier=used_tier,
            raw_text=raw_text,
        )

    def get_label_logprobs(
        self,
        prompt: str,
        candidate_labels: list[str],
        *,
        system_prompt: str = "",
    ) -> dict[str, float]:
        """Request next-token logprobs over ``candidate_labels`` (FinCAD support)."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": min(20, max(5, len(candidate_labels) * 2)),
        }
        resp = self._post_with_retry_sync(payload)
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                f"{self.provider} returned no choices for logprobs.",
                component=self.provider,
            )
        lp_info = choices[0].get("logprobs") or {}
        content_lp = lp_info.get("content") or []
        top_map: dict[str, float] = {}
        if content_lp:
            for item in content_lp[0].get("top_logprobs") or []:
                tok = str(item.get("token", "")).strip()
                val = item.get("logprob")
                if tok and isinstance(val, (int, float)) and math.isfinite(float(val)):
                    top_map[tok] = max(top_map.get(tok, -100.0), float(val))
        return {label: top_map.get(label, -30.0) for label in candidate_labels}

    def close(self) -> None:
        if self._sync_client is not None and self._owns_sync_client:
            self._sync_client.close()
        self._sync_client = None

    async def aclose(self) -> None:
        if self._sync_client is not None and self._owns_sync_client:
            self._sync_client.close()
        self._sync_client = None
        if self._async_client is not None and self._owns_async_client:
            await self._async_client.aclose()
        self._async_client = None

    def __getstate__(self) -> dict[str, Any]:
        base_state = super().__getstate__()
        base_state.update(
            {
                "base_url": self.base_url,
                "extra_headers": self.extra_headers,
                "retry_policy": self.retry_policy,
                "rate_limit": self.rate_limit,
                "circuit_breaker_config": self.circuit_breaker_config,
            }
        )
        return base_state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self.base_url = state["base_url"]
        self.extra_headers = state["extra_headers"]
        self.retry_policy = state["retry_policy"]
        self.rate_limit = state["rate_limit"]
        self.circuit_breaker_config = state["circuit_breaker_config"]
        self._rate_limiter = TokenBucketRateLimiter(self.rate_limit)
        self._circuit_breaker = ProviderCircuitBreaker(self.circuit_breaker_config)
        self._sync_client = None
        self._owns_sync_client = True
        self._async_client = None
        self._owns_async_client = True


def openrouter_adapter(
    model_id: str,
    *,
    api_key: str | SecretStr | None = None,
    api_key_env: str = "OPENROUTER_API_KEY",
    knowledge_cutoff: KnowledgeCutoff = None,
    site_url: str | None = None,
    app_name: str | None = "pyalloq-agents",
    **kwargs: Any,
) -> OpenAICompatibleAdapter:
    """Create a zero-SDK OpenRouter adapter using ``OpenAICompatibleAdapter``."""
    headers: dict[str, str] = {}
    if site_url:
        headers["HTTP-Referer"] = site_url
    if app_name:
        headers["X-Title"] = app_name
    return OpenAICompatibleAdapter(
        model_id=model_id,
        base_url="https://openrouter.ai/api/v1",
        provider="openrouter",
        api_key=api_key,
        api_key_env=api_key_env,
        knowledge_cutoff=knowledge_cutoff,
        extra_headers=headers,
        **kwargs,
    )


def ollama_adapter(
    model_id: str,
    *,
    base_url: str = "http://localhost:11434/v1",
    knowledge_cutoff: KnowledgeCutoff = None,
    **kwargs: Any,
) -> OpenAICompatibleAdapter:
    """Create a local Ollama OpenAI-compatible adapter."""
    return OpenAICompatibleAdapter(
        model_id=model_id,
        base_url=base_url,
        provider="ollama",
        api_key="ollama",  # pragma: allowlist secret
        api_key_env=None,
        knowledge_cutoff=knowledge_cutoff,
        capabilities=ModelCapabilities(
            native_json_schema=True,
            json_object_mode=True,
            supports_seed=True,
            supports_logprobs=True,
        ),
        **kwargs,
    )


def vllm_adapter(
    model_id: str,
    *,
    base_url: str = "http://localhost:8000/v1",
    api_key: str | SecretStr | None = "EMPTY",
    knowledge_cutoff: KnowledgeCutoff = None,
    **kwargs: Any,
) -> OpenAICompatibleAdapter:
    """Create a local vLLM OpenAI-compatible adapter with logprobs enabled."""
    return OpenAICompatibleAdapter(
        model_id=model_id,
        base_url=base_url,
        provider="vllm",
        api_key=api_key,
        api_key_env=None,
        knowledge_cutoff=knowledge_cutoff,
        capabilities=ModelCapabilities(
            native_json_schema=True,
            json_object_mode=True,
            supports_seed=True,
            supports_logprobs=True,
        ),
        **kwargs,
    )


def lmstudio_adapter(
    model_id: str,
    *,
    base_url: str = "http://localhost:1234/v1",
    knowledge_cutoff: KnowledgeCutoff = None,
    **kwargs: Any,
) -> OpenAICompatibleAdapter:
    """Create a local LM Studio OpenAI-compatible adapter."""
    return OpenAICompatibleAdapter(
        model_id=model_id,
        base_url=base_url,
        provider="lmstudio",
        api_key="lm-studio",  # pragma: allowlist secret
        api_key_env=None,
        knowledge_cutoff=knowledge_cutoff,
        capabilities=ModelCapabilities(
            native_json_schema=True,
            json_object_mode=True,
            supports_seed=True,
            supports_logprobs=True,
        ),
        **kwargs,
    )


__all__ = [
    "OpenAICompatibleAdapter",
    "lmstudio_adapter",
    "ollama_adapter",
    "openrouter_adapter",
    "vllm_adapter",
]
