"""Three-tier structured decoding, capability downgrade cache, and chunk splitting."""

from __future__ import annotations

import logging
import threading
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from pyalloq_agents.errors import FallbackReason, ProviderError, SchemaValidationError
from pyalloq_agents.models.base import (
    extract_json_payload,
    looks_truncated_json,
)
from pyalloq_agents.schemas.lint import to_provider_json_schema

logger = logging.getLogger("pyalloq_agents")

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

DecodeTier = Literal["native_schema", "json_object", "text_extract"]

_TIER_ORDER: tuple[DecodeTier, ...] = ("native_schema", "json_object", "text_extract")


class CapabilityDowngradeRegistry:
    """Thread-safe session cache remembering models that reject native schemas."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._downgraded_tier: dict[tuple[str, str], DecodeTier] = {}

    def preferred_tier(
        self, provider: str, model_id: str, default: DecodeTier
    ) -> DecodeTier:
        with self._lock:
            recorded = self._downgraded_tier.get((provider, model_id))
        if recorded is None:
            return default
        if _TIER_ORDER.index(recorded) > _TIER_ORDER.index(default):
            return recorded
        return default

    def downgrade(self, provider: str, model_id: str, to_tier: DecodeTier) -> None:
        with self._lock:
            self._downgraded_tier[(provider, model_id)] = to_tier

    def clear(self) -> None:
        with self._lock:
            self._downgraded_tier.clear()


_GLOBAL_DOWNGRADE_REGISTRY = CapabilityDowngradeRegistry()


def build_schema_instruction(output_schema: type[BaseModel]) -> str:
    """Render a compact JSON-schema instruction appended for JSON/text tiers."""
    schema = to_provider_json_schema(output_schema, strict_objects=True)
    import json

    return (
        "Respond strictly with a single valid JSON object conforming to this JSON Schema "
        "(no markdown fences, no commentary):\n"
        f"{json.dumps(schema, separators=(',', ':'))}"
    )


def validate_raw_structured(
    raw_text: str,
    output_schema: type[T],
    *,
    finish_reason: str = "stop",
    component: str = "structured_decoding",
) -> T:
    """Validate raw model text into ``output_schema``, classifying truncation."""
    if not raw_text.strip():
        raise ProviderError(
            "Model returned empty output.",
            reason=FallbackReason.REFUSAL,
            component=component,
            retryable=True,
        )
    if looks_truncated_json(raw_text, finish_reason=finish_reason):
        raise SchemaValidationError(
            f"Truncated JSON response (finish_reason={finish_reason!r}).",
            reason=FallbackReason.TRUNCATED_OUTPUT,
            component=component,
            retryable=True,
        )
    payload = extract_json_payload(raw_text)
    try:
        return output_schema.model_validate_json(payload)
    except ValidationError as exc:
        raise SchemaValidationError(
            f"Output failed {output_schema.__name__} validation: {exc}",
            reason=FallbackReason.SCHEMA_VALIDATION_FAILED,
            component=component,
            retryable=True,
        ) from exc


def run_three_tier_sync(
    *,
    provider: str,
    model_id: str,
    output_schema: type[T],
    supports_native: bool,
    supports_json_object: bool,
    invoke_tier: Callable[[DecodeTier, str | None], tuple[str, str, dict[str, Any]]],
    repair_retries: int = 1,
) -> tuple[T, str, str, DecodeTier, dict[str, Any]]:
    """Run 3-tier structured decoding synchronously with bounded repair."""
    start_tier: DecodeTier = (
        "native_schema"
        if supports_native
        else ("json_object" if supports_json_object else "text_extract")
    )
    effective_start = _GLOBAL_DOWNGRADE_REGISTRY.preferred_tier(
        provider, model_id, start_tier
    )
    tiers = _TIER_ORDER[_TIER_ORDER.index(effective_start) :]

    last_err: Exception | None = None
    for idx, tier in enumerate(tiers):
        if tier == "json_object" and not supports_json_object:
            continue
        repair_hint: str | None = None
        for attempt in range(repair_retries + 1):
            try:
                raw_text, finish_reason, meta = invoke_tier(tier, repair_hint)
                parsed = validate_raw_structured(
                    raw_text,
                    output_schema,
                    finish_reason=finish_reason,
                    component=f"{provider}:{model_id}",
                )
                return parsed, raw_text, finish_reason, tier, meta
            except SchemaValidationError as exc:
                last_err = exc
                if exc.reason == FallbackReason.TRUNCATED_OUTPUT:
                    raise
                if attempt < repair_retries:
                    repair_hint = (
                        f"Your previous JSON failed validation ({exc}). "
                        f"Fix it and return ONLY valid JSON matching {output_schema.__name__}."
                    )
                    continue
                break
            except ProviderError as exc:
                last_err = exc
                # Unsupported schema HTTP 400 -> permanently downgrade tier for this model
                if exc.downgrade_tier and idx + 1 < len(tiers):
                    next_tier = tiers[idx + 1]
                    logger.info(
                        "Downgrading %s/%s from %s to %s after provider error: %s",
                        provider,
                        model_id,
                        tier,
                        next_tier,
                        exc,
                    )
                    _GLOBAL_DOWNGRADE_REGISTRY.downgrade(provider, model_id, next_tier)
                    break
                raise
    assert last_err is not None
    raise last_err


async def arun_three_tier(
    *,
    provider: str,
    model_id: str,
    output_schema: type[T],
    supports_native: bool,
    supports_json_object: bool,
    invoke_tier: Callable[
        [DecodeTier, str | None], Awaitable[tuple[str, str, dict[str, Any]]]
    ],
    repair_retries: int = 1,
) -> tuple[T, str, str, DecodeTier, dict[str, Any]]:
    """Run 3-tier structured decoding asynchronously with bounded repair."""
    start_tier: DecodeTier = (
        "native_schema"
        if supports_native
        else ("json_object" if supports_json_object else "text_extract")
    )
    effective_start = _GLOBAL_DOWNGRADE_REGISTRY.preferred_tier(
        provider, model_id, start_tier
    )
    tiers = _TIER_ORDER[_TIER_ORDER.index(effective_start) :]

    last_err: Exception | None = None
    for idx, tier in enumerate(tiers):
        if tier == "json_object" and not supports_json_object:
            continue
        repair_hint: str | None = None
        for attempt in range(repair_retries + 1):
            try:
                raw_text, finish_reason, meta = await invoke_tier(tier, repair_hint)
                parsed = validate_raw_structured(
                    raw_text,
                    output_schema,
                    finish_reason=finish_reason,
                    component=f"{provider}:{model_id}",
                )
                return parsed, raw_text, finish_reason, tier, meta
            except SchemaValidationError as exc:
                last_err = exc
                if exc.reason == FallbackReason.TRUNCATED_OUTPUT:
                    raise
                if attempt < repair_retries:
                    repair_hint = (
                        f"Your previous JSON failed validation ({exc}). "
                        f"Fix it and return ONLY valid JSON matching {output_schema.__name__}."
                    )
                    continue
                break
            except ProviderError as exc:
                last_err = exc
                if exc.downgrade_tier and idx + 1 < len(tiers):
                    next_tier = tiers[idx + 1]
                    _GLOBAL_DOWNGRADE_REGISTRY.downgrade(provider, model_id, next_tier)
                    break
                raise
    assert last_err is not None
    raise last_err


def run_chunked_universe(
    items: Sequence[str],
    call_fn: Callable[[list[str]], R],
    *,
    max_items_per_call: int = 25,
) -> list[R]:
    """Split large asset universes into bounded chunks and halve on truncation."""
    chunk_size = max(1, int(max_items_per_call))
    results: list[R] = []

    def _run_slice(sub: list[str]) -> None:
        if not sub:
            return
        try:
            results.append(call_fn(sub))
        except SchemaValidationError as exc:
            if exc.reason == FallbackReason.TRUNCATED_OUTPUT and len(sub) > 1:
                mid = len(sub) // 2
                _run_slice(sub[:mid])
                _run_slice(sub[mid:])
            else:
                raise

    for i in range(0, len(items), chunk_size):
        _run_slice(list(items[i : i + chunk_size]))
    return results


async def arun_chunked_universe(
    items: Sequence[str],
    call_fn: Callable[[list[str]], Awaitable[R]],
    *,
    max_items_per_call: int = 25,
) -> list[R]:
    """Async counterpart to :func:`run_chunked_universe`."""
    chunk_size = max(1, int(max_items_per_call))
    results: list[R] = []

    async def _run_slice(sub: list[str]) -> None:
        if not sub:
            return
        try:
            results.append(await call_fn(sub))
        except SchemaValidationError as exc:
            if exc.reason == FallbackReason.TRUNCATED_OUTPUT and len(sub) > 1:
                mid = len(sub) // 2
                await _run_slice(sub[:mid])
                await _run_slice(sub[mid:])
            else:
                raise

    for i in range(0, len(items), chunk_size):
        await _run_slice(list(items[i : i + chunk_size]))
    return results


__all__ = [
    "CapabilityDowngradeRegistry",
    "DecodeTier",
    "arun_chunked_universe",
    "arun_three_tier",
    "build_schema_instruction",
    "run_chunked_universe",
    "run_three_tier_sync",
    "validate_raw_structured",
]
