"""Adapter wrapping plain Python callables (sync or async)."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from pyalloq_agents._runtime import run_coro_sync
from pyalloq_agents.errors import FallbackReason, ProviderError, SchemaValidationError
from pyalloq_agents.models.base import (
    BaseModelAdapter,
    KnowledgeCutoff,
    ModelCapabilities,
    ModelResponse,
    TokenUsage,
    extract_json_payload,
)

T = TypeVar("T", bound=BaseModel)

CallableModelFn = Callable[
    [str, type[BaseModel], str, float, int | None],
    BaseModel | dict[str, Any] | str | Awaitable[BaseModel | dict[str, Any] | str],
]


class CallableModelAdapter(BaseModelAdapter):
    """Wrap any user-provided Python function into a :class:`BaseModelAdapter`."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        model_id: str | None = None,
        model_family: str = "unknown",
        knowledge_cutoff: KnowledgeCutoff = None,
    ) -> None:
        self.fn = fn
        inferred_id = str(model_id or getattr(fn, "__name__", None) or "callable_model")
        super().__init__(
            provider="callable",
            model_id=inferred_id,
            model_family=model_family,
            knowledge_cutoff=knowledge_cutoff,
            capabilities=ModelCapabilities(
                native_json_schema=True,
                json_object_mode=True,
                supports_seed=True,
                supports_logprobs=False,
            ),
        )

    def _invoke_callable(
        self,
        prompt: str,
        output_schema: type[T],
        system_prompt: str,
        temperature: float,
        seed: int | None,
        metadata: dict[str, Any] | None,
    ) -> Any:
        sig = inspect.signature(self.fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        for name, param in (
            ("system_prompt", system_prompt),
            ("temperature", temperature),
            ("seed", seed),
            ("metadata", metadata),
        ):
            if name in params:
                kwargs[name] = param

        n_pos = len(
            [
                p
                for p in params.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
        )
        if n_pos >= 2:
            return self.fn(prompt, output_schema, **kwargs)
        return self.fn(prompt, **kwargs)

    @staticmethod
    def _coerce_result(raw: Any, output_schema: type[T]) -> tuple[T, str]:
        if isinstance(raw, output_schema):
            return raw, raw.model_dump_json()
        if isinstance(raw, BaseModel):
            obj = output_schema.model_validate(raw.model_dump())
            return obj, obj.model_dump_json()
        if isinstance(raw, dict):
            obj = output_schema.model_validate(raw)
            return obj, obj.model_dump_json()
        if isinstance(raw, str):
            payload = extract_json_payload(raw)
            obj = output_schema.model_validate_json(payload)
            return obj, raw
        raise SchemaValidationError(
            f"Callable returned unsupported type {type(raw).__name__}.",
            reason=FallbackReason.SCHEMA_VALIDATION_FAILED,
            component="callable",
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
        raw = self._invoke_callable(
            prompt, output_schema, system_prompt, temperature, seed, metadata
        )
        if inspect.isawaitable(raw):
            coro = raw
            try:
                raw = run_coro_sync(lambda: coro)  # type: ignore[arg-type, return-value]
            except BaseException:
                close_fn = getattr(coro, "close", None)
                if callable(close_fn):
                    close_fn()
                raise
        try:
            parsed, raw_text = self._coerce_result(raw, output_schema)
        except Exception as exc:
            if isinstance(exc, SchemaValidationError):
                raise
            raise ProviderError(
                f"Callable model validation failed: {exc}",
                reason=FallbackReason.SCHEMA_VALIDATION_FAILED,
                component=self.model_id,
            ) from exc
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=TokenUsage(),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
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
        raw = self._invoke_callable(
            prompt, output_schema, system_prompt, temperature, seed, metadata
        )
        if inspect.isawaitable(raw):
            raw = await raw
        try:
            parsed, raw_text = self._coerce_result(raw, output_schema)
        except Exception as exc:
            if isinstance(exc, SchemaValidationError):
                raise
            raise ProviderError(
                f"Callable model validation failed: {exc}",
                reason=FallbackReason.SCHEMA_VALIDATION_FAILED,
                component=self.model_id,
            ) from exc
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=TokenUsage(),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            raw_text=raw_text,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["fn"] = self.fn
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self.fn = state["fn"]


__all__ = ["CallableModelAdapter", "CallableModelFn"]
