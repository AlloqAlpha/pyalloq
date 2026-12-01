"""Zero-dependency observability hooks for ``pyalloq-agents``."""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger("pyalloq_agents")


@runtime_checkable
class TelemetryHook(Protocol):
    """Protocol for attaching OpenTelemetry, Logfire, Langfuse, or custom metrics."""

    def on_llm_start(
        self, *, component: str, model_id: str, snapshot_hash: str
    ) -> None:
        """Called before an LLM structured-generation request begins."""
        ...

    def on_llm_end(
        self,
        *,
        component: str,
        model_id: str,
        snapshot_hash: str,
        cache_hit: bool,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_usd: float | None,
    ) -> None:
        """Called after an LLM structured-generation request finishes."""
        ...

    def on_fallback(self, *, component: str, reason: str, detail: str = "") -> None:
        """Called whenever a component degrades to its neutral anchor."""
        ...

    def on_rebalance_end(self, *, component: str, metadata: dict[str, Any]) -> None:
        """Called after a pipeline rebalance step completes."""
        ...


class LoggingTelemetryHook:
    """Default lightweight telemetry hook emitting structured Python logs."""

    def __init__(self, level: int = logging.INFO) -> None:
        self.level = level

    def on_llm_start(
        self, *, component: str, model_id: str, snapshot_hash: str
    ) -> None:
        logger.log(
            logging.DEBUG,
            "llm_start component=%s model=%s snapshot=%s",
            component,
            model_id,
            snapshot_hash[:12],
            extra={
                "component": component,
                "model_id": model_id,
                "snapshot_hash": snapshot_hash,
            },
        )

    def on_llm_end(
        self,
        *,
        component: str,
        model_id: str,
        snapshot_hash: str,
        cache_hit: bool,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_usd: float | None,
    ) -> None:
        logger.log(
            self.level,
            "llm_end component=%s model=%s cache_hit=%s in_tok=%d out_tok=%d latency_ms=%.1f",
            component,
            model_id,
            cache_hit,
            input_tokens,
            output_tokens,
            latency_ms,
            extra={
                "component": component,
                "model_id": model_id,
                "snapshot_hash": snapshot_hash,
                "cache_hit": cache_hit,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
                "cost_usd": cost_usd,
            },
        )

    def on_fallback(self, *, component: str, reason: str, detail: str = "") -> None:
        logger.warning(
            "agent_fallback component=%s reason=%s detail=%s",
            component,
            reason,
            detail,
            extra={"component": component, "reason": reason, "detail": detail},
        )

    def on_rebalance_end(self, *, component: str, metadata: dict[str, Any]) -> None:
        logger.log(
            logging.DEBUG,
            "rebalance_end component=%s",
            component,
            extra={"component": component, "metadata": metadata},
        )


class CompositeTelemetryHook:
    """Fans telemetry callbacks out to multiple registered hooks."""

    def __init__(self, hooks: list[TelemetryHook] | None = None) -> None:
        self.hooks: list[TelemetryHook] = list(hooks) if hooks else []

    def on_llm_start(
        self, *, component: str, model_id: str, snapshot_hash: str
    ) -> None:
        for hook in self.hooks:
            hook.on_llm_start(
                component=component, model_id=model_id, snapshot_hash=snapshot_hash
            )

    def on_llm_end(
        self,
        *,
        component: str,
        model_id: str,
        snapshot_hash: str,
        cache_hit: bool,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_usd: float | None,
    ) -> None:
        for hook in self.hooks:
            hook.on_llm_end(
                component=component,
                model_id=model_id,
                snapshot_hash=snapshot_hash,
                cache_hit=cache_hit,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
            )

    def on_fallback(self, *, component: str, reason: str, detail: str = "") -> None:
        for hook in self.hooks:
            hook.on_fallback(component=component, reason=reason, detail=detail)

    def on_rebalance_end(self, *, component: str, metadata: dict[str, Any]) -> None:
        for hook in self.hooks:
            hook.on_rebalance_end(component=component, metadata=metadata)


__all__ = [
    "CompositeTelemetryHook",
    "LoggingTelemetryHook",
    "TelemetryHook",
]
