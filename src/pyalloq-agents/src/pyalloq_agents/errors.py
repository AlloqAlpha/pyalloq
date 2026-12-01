"""Typed exception hierarchy and fallback reason taxonomy for ``pyalloq-agents``.

Note:
    ``AgentError`` intentionally subclasses ``Exception`` directly rather than
    ``RuntimeError`` or ``ValueError`` so that ``EnsembleAllocator`` (which catches
    ``(ValueError, KeyError, RuntimeError, TypeError)`` around child allocators)
    never silently swallows ``strict=True`` agent errors.
"""

from __future__ import annotations

from enum import Enum


class FallbackReason(str, Enum):
    """Canonical machine-readable reason codes for deterministic fallbacks."""

    NONE = "none"
    PROVIDER_ERROR = "provider_error"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    CIRCUIT_OPEN = "circuit_open"
    USAGE_LIMIT_EXCEEDED = "usage_limit_exceeded"
    SCHEMA_VALIDATION_FAILED = "schema_validation_failed"
    REFUSAL = "refusal"
    TRUNCATED_OUTPUT = "truncated_output"
    LEAKAGE_VIOLATION = "leakage_violation"
    CONTAMINATION_DETECTED = "contamination_detected"
    EMPTY_CORPUS = "empty_corpus"
    INFEASIBLE_SOLVER = "infeasible_solver"
    SYCOPHANCY_COLLAPSE = "sycophancy_collapse"
    LOW_EVIDENCE_ABSTENTION = "low_evidence_abstention"
    DRAWDOWN_CIRCUIT_BREAKER = "drawdown_circuit_breaker"
    CACHE_MISS_REPLAY_ONLY = "cache_miss_replay_only"
    UNSUPPORTED_EVENT_LOOP = "unsupported_event_loop"


class AgentError(Exception):
    """Base exception for all ``pyalloq-agents`` operational and safety errors.

    Args:
        message: Human-readable diagnostic message.
        reason: Structured :class:`FallbackReason` identifying the failure category.
        component: Name of the component or adapter where the error occurred.
        retryable: Whether an automatic retry or model fallback may succeed.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: FallbackReason = FallbackReason.PROVIDER_ERROR,
        component: str = "pyalloq_agents",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.component = component
        self.retryable = retryable


class UsageLimitExceededError(AgentError):
    """Raised when request, token, or USD budget limits are exhausted."""

    def __init__(self, message: str, *, component: str = "usage_limits") -> None:
        super().__init__(
            message,
            reason=FallbackReason.USAGE_LIMIT_EXCEEDED,
            component=component,
            retryable=False,
        )


class SchemaValidationError(AgentError):
    """Raised when model output fails Pydantic or domain validation after retries."""

    def __init__(
        self,
        message: str,
        *,
        reason: FallbackReason = FallbackReason.SCHEMA_VALIDATION_FAILED,
        component: str = "structured_decoding",
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message, reason=reason, component=component, retryable=retryable
        )


class ProviderError(AgentError):
    """Raised when an upstream LLM provider call fails or refuses."""

    def __init__(
        self,
        message: str,
        *,
        reason: FallbackReason = FallbackReason.PROVIDER_ERROR,
        component: str = "provider",
        retryable: bool = True,
        downgrade_tier: bool = False,
    ) -> None:
        super().__init__(
            message, reason=reason, component=component, retryable=retryable
        )
        self.downgrade_tier = downgrade_tier


class CircuitOpenError(AgentError):
    """Raised when a provider circuit breaker is open due to repeated failures."""

    def __init__(self, message: str, *, component: str = "circuit_breaker") -> None:
        super().__init__(
            message,
            reason=FallbackReason.CIRCUIT_OPEN,
            component=component,
            retryable=False,
        )


class LeakageViolationError(AgentError):
    """Raised when point-in-time causality constraints are violated."""

    def __init__(self, message: str, *, component: str = "pit_gate") -> None:
        super().__init__(
            message,
            reason=FallbackReason.LEAKAGE_VIOLATION,
            component=component,
            retryable=False,
        )


class ContaminationError(AgentError):
    """Raised under ``strict=True`` when a backtest overlaps model training cutoffs."""

    def __init__(self, message: str, *, component: str = "contamination") -> None:
        super().__init__(
            message,
            reason=FallbackReason.CONTAMINATION_DETECTED,
            component=component,
            retryable=False,
        )


__all__ = [
    "AgentError",
    "CircuitOpenError",
    "ContaminationError",
    "FallbackReason",
    "LeakageViolationError",
    "ProviderError",
    "SchemaValidationError",
    "UsageLimitExceededError",
]
