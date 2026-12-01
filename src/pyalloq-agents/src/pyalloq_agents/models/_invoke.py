"""Shared audited invocation helper wiring cache, usage limits, telemetry, and ledger."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import AgentError, FallbackReason
from pyalloq_agents.models.base import BaseModelAdapter, ModelResponse
from pyalloq_agents.pit.cache import ReplayCacheModel
from pyalloq_agents.pit.gate import FrozenSnapshot
from pyalloq_agents.prompts.base import PromptTemplate

T = TypeVar("T", bound=BaseModel)


def _wrap_cache(
    adapter: BaseModelAdapter, context: AgentRunContext
) -> BaseModelAdapter:
    if context.cache is None or isinstance(adapter, ReplayCacheModel):
        return adapter
    return ReplayCacheModel(adapter, context.cache)


def _record_success(
    *,
    resp: ModelResponse[T],
    context: AgentRunContext,
    component: str,
    snapshot: FrozenSnapshot,
    prompt_template: PromptTemplate,
    sample_index: int,
    temporal_mode: str,
    contaminated: bool,
) -> None:
    cost_usd = context.pricing.estimate_usd(
        resp.model_id, resp.usage.input_tokens, resp.usage.output_tokens
    )
    context.record_usage(
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        cost_usd=cost_usd,
        count_request=not resp.cache_hit,
        component=component,
    )
    context.get_ledger().append(
        component=component,
        model_id=resp.model_id,
        model_family=resp.model_family,
        snapshot_hash=snapshot.snapshot_hash,
        prompt_name=prompt_template.name,
        prompt_version=prompt_template.version,
        prompt_hash=prompt_template.sha256,
        sample_index=sample_index,
        cache_hit=resp.cache_hit,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        cost_usd=cost_usd,
        temporal_mode=temporal_mode,
        contaminated=contaminated,
        fallback_reason=FallbackReason.NONE,
        injection_flags=snapshot.injection_flags,
    )
    context.trace.record_audit(
        decision_time=snapshot.decision_time_utc,
        component=component,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        cost_usd=float(cost_usd or 0.0),
        cache_hit=resp.cache_hit,
        fallback_reason=FallbackReason.NONE.value,
        injection_flags_count=len(snapshot.injection_flags),
    )
    context.telemetry.on_llm_end(
        component=component,
        model_id=resp.model_id,
        snapshot_hash=snapshot.snapshot_hash,
        cache_hit=resp.cache_hit,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        latency_ms=resp.latency_ms,
        cost_usd=cost_usd,
    )


def record_fallback(
    *,
    context: AgentRunContext,
    component: str,
    model_id: str,
    model_family: str,
    snapshot_hash: str,
    prompt_template: PromptTemplate | None,
    reason: FallbackReason,
    detail: str = "",
    sample_index: int = 0,
    injection_flags: tuple[str, ...] = (),
) -> None:
    """Record a deterministic fallback event into ledger and telemetry."""
    context.get_ledger().append(
        component=component,
        model_id=model_id,
        model_family=model_family,
        snapshot_hash=snapshot_hash,
        prompt_name=prompt_template.name if prompt_template else "",
        prompt_version=prompt_template.version if prompt_template else "",
        prompt_hash=prompt_template.sha256 if prompt_template else "",
        sample_index=sample_index,
        fallback_reason=reason,
        injection_flags=injection_flags,
        metadata={"detail": detail} if detail else {},
    )
    context.trace.record_audit(
        decision_time=None,
        component=component,
        fallback_reason=reason.value,
        injection_flags_count=len(injection_flags),
    )
    context.telemetry.on_fallback(
        component=component, reason=reason.value, detail=detail
    )


def invoke_structured_sync(
    *,
    adapter: BaseModelAdapter,
    context: AgentRunContext,
    prompt_template: PromptTemplate,
    user_prompt: str,
    output_schema: type[T],
    snapshot: FrozenSnapshot,
    component: str,
    temperature: float = 0.0,
    seed: int | None = None,
    max_tokens: int | None = None,
    sample_index: int = 0,
    role: str = "default",
    extra_metadata: dict[str, Any] | None = None,
) -> ModelResponse[T] | None:
    """Invoke ``adapter`` synchronously with full caching, budgets, and audit logging."""
    effective = _wrap_cache(adapter, context)
    meta: dict[str, Any] = {
        "snapshot_hash": snapshot.snapshot_hash,
        "prompt_version": prompt_template.version,
        "sample_index": sample_index,
        "role": role,
        "tickers": list(snapshot.active_assets),
        "decision_time": snapshot.decision_time_utc,
        **(extra_metadata or {}),
    }
    try:
        context.check_before_request(component=component)
        context.telemetry.on_llm_start(
            component=component,
            model_id=effective.model_id,
            snapshot_hash=snapshot.snapshot_hash,
        )
        resp = effective.generate_structured(
            user_prompt,
            output_schema,
            system_prompt=prompt_template.system,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=meta,
        )
        _record_success(
            resp=resp,
            context=context,
            component=component,
            snapshot=snapshot,
            prompt_template=prompt_template,
            sample_index=sample_index,
            temporal_mode="strict_post_cutoff",
            contaminated=False,
        )
        return resp
    except AgentError as exc:
        record_fallback(
            context=context,
            component=component,
            model_id=effective.model_id,
            model_family=effective.model_family,
            snapshot_hash=snapshot.snapshot_hash,
            prompt_template=prompt_template,
            reason=exc.reason,
            detail=str(exc),
            sample_index=sample_index,
            injection_flags=snapshot.injection_flags,
        )
        if context.fallback.strict:
            raise
        return None


async def ainvoke_structured(
    *,
    adapter: BaseModelAdapter,
    context: AgentRunContext,
    prompt_template: PromptTemplate,
    user_prompt: str,
    output_schema: type[T],
    snapshot: FrozenSnapshot,
    component: str,
    temperature: float = 0.0,
    seed: int | None = None,
    max_tokens: int | None = None,
    sample_index: int = 0,
    role: str = "default",
    extra_metadata: dict[str, Any] | None = None,
) -> ModelResponse[T] | None:
    """Async counterpart to :func:`invoke_structured_sync`."""
    effective = _wrap_cache(adapter, context)
    meta: dict[str, Any] = {
        "snapshot_hash": snapshot.snapshot_hash,
        "prompt_version": prompt_template.version,
        "sample_index": sample_index,
        "role": role,
        "tickers": list(snapshot.active_assets),
        "decision_time": snapshot.decision_time_utc,
        **(extra_metadata or {}),
    }
    try:
        context.check_before_request(component=component)
        context.telemetry.on_llm_start(
            component=component,
            model_id=effective.model_id,
            snapshot_hash=snapshot.snapshot_hash,
        )
        resp = await effective.agenerate_structured(
            user_prompt,
            output_schema,
            system_prompt=prompt_template.system,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=meta,
        )
        _record_success(
            resp=resp,
            context=context,
            component=component,
            snapshot=snapshot,
            prompt_template=prompt_template,
            sample_index=sample_index,
            temporal_mode="strict_post_cutoff",
            contaminated=False,
        )
        return resp
    except AgentError as exc:
        record_fallback(
            context=context,
            component=component,
            model_id=effective.model_id,
            model_family=effective.model_family,
            snapshot_hash=snapshot.snapshot_hash,
            prompt_template=prompt_template,
            reason=exc.reason,
            detail=str(exc),
            sample_index=sample_index,
            injection_flags=snapshot.injection_flags,
        )
        if context.fallback.strict:
            raise
        return None


__all__ = [
    "ainvoke_structured",
    "invoke_structured_sync",
    "record_fallback",
]
