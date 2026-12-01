"""Explicit, thread-safe, picklable runtime context for ``pyalloq-agents``."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

from pyalloq_core.telemetry import AgentTrace

from pyalloq_agents._runtime import ProviderCircuitBreaker, TokenBucketRateLimiter
from pyalloq_agents.config import (
    CircuitBreakerConfig,
    DecisionClock,
    FallbackPolicy,
    PricingTable,
    RateLimitConfig,
    ReasoningEffortConfig,
    RetryPolicy,
    UsageLimits,
)
from pyalloq_agents.errors import UsageLimitExceededError
from pyalloq_agents.telemetry import LoggingTelemetryHook, TelemetryHook

if TYPE_CHECKING:
    from pyalloq_agents.evaluation.ledger import AuditLedger
    from pyalloq_agents.pit.cache import ReplayCache
    from pyalloq_agents.pit.gate import PiTContextGate


@dataclass
class AgentRunContext:
    """Explicit dependency and telemetry container bound to agent components.

    Replacing ambient ``contextvars`` with an explicit ``AgentRunContext``
    ensures audit records, usage limits, and replay caches work reliably across
    ``MultiStrategyComparator``'s ``ThreadPoolExecutor`` and
    ``ParallelMonteCarloEngine``'s ``ProcessPoolExecutor``.
    """

    clock: DecisionClock = field(default_factory=DecisionClock)
    limits: UsageLimits = field(default_factory=UsageLimits)
    fallback: FallbackPolicy = field(default_factory=FallbackPolicy)
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    circuit_breaker_config: CircuitBreakerConfig = field(
        default_factory=CircuitBreakerConfig
    )
    reasoning_effort: ReasoningEffortConfig = field(
        default_factory=ReasoningEffortConfig
    )
    pricing: PricingTable = field(default_factory=PricingTable)
    telemetry: TelemetryHook = field(default_factory=LoggingTelemetryHook)
    gate: PiTContextGate | None = None
    cache: ReplayCache | None = None
    ledger: AuditLedger | None = None
    trace: AgentTrace = field(default_factory=AgentTrace)
    max_concurrency: int = 8

    # Internal thread-safe counters and runtime helpers
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _rate_limiter: TokenBucketRateLimiter | None = field(
        default=None, init=False, repr=False
    )
    _circuit_breaker: ProviderCircuitBreaker | None = field(
        default=None, init=False, repr=False
    )
    _requests_used: int = field(default=0, init=False, repr=False)
    _input_tokens_used: int = field(default=0, init=False, repr=False)
    _output_tokens_used: int = field(default=0, init=False, repr=False)
    _cost_usd_used: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.max_concurrency = max(1, int(self.max_concurrency))
        if self._rate_limiter is None:
            self._rate_limiter = TokenBucketRateLimiter(self.rate_limit)
        if self._circuit_breaker is None:
            self._circuit_breaker = ProviderCircuitBreaker(self.circuit_breaker_config)

    @property
    def rate_limiter(self) -> TokenBucketRateLimiter:
        """Return the context's token-bucket rate limiter."""
        with self._lock:
            if self._rate_limiter is None:
                self._rate_limiter = TokenBucketRateLimiter(self.rate_limit)
            return self._rate_limiter

    @property
    def circuit_breaker(self) -> ProviderCircuitBreaker:
        """Return the context's per-provider circuit breaker."""
        with self._lock:
            if self._circuit_breaker is None:
                self._circuit_breaker = ProviderCircuitBreaker(
                    self.circuit_breaker_config
                )
            return self._circuit_breaker

    def get_ledger(self) -> AuditLedger:
        """Return the attached :class:`AuditLedger`, creating one lazily if needed."""
        with self._lock:
            if self.ledger is None:
                from pyalloq_agents.evaluation.ledger import AuditLedger

                self.ledger = AuditLedger()
            return self.ledger

    def check_before_request(self, *, component: str = "context") -> None:
        """Assert request budget has not already been exhausted."""
        with self._lock:
            if (
                self.limits.max_requests is not None
                and self._requests_used >= self.limits.max_requests
            ):
                raise UsageLimitExceededError(
                    f"Request limit reached ({self._requests_used}/{self.limits.max_requests}).",
                    component=component,
                )
            if (
                self.limits.max_cost_usd is not None
                and self._cost_usd_used >= self.limits.max_cost_usd
            ):
                raise UsageLimitExceededError(
                    f"USD budget reached (${self._cost_usd_used:.4f}/${self.limits.max_cost_usd:.4f}).",
                    component=component,
                )

    def record_usage(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float | None = None,
        count_request: bool = True,
        component: str = "context",
    ) -> None:
        """Update cumulative usage counters and enforce token/spend ceilings."""
        with self._lock:
            if count_request:
                self._requests_used += 1
            self._input_tokens_used += max(0, int(input_tokens))
            self._output_tokens_used += max(0, int(output_tokens))
            if cost_usd is not None:
                self._cost_usd_used += max(0.0, float(cost_usd))

            total_tok = self._input_tokens_used + self._output_tokens_used
            if (
                self.limits.max_requests is not None
                and self._requests_used > self.limits.max_requests
            ):
                raise UsageLimitExceededError(
                    f"Exceeded max_requests ({self._requests_used}/{self.limits.max_requests}).",
                    component=component,
                )
            if (
                self.limits.max_input_tokens is not None
                and self._input_tokens_used > self.limits.max_input_tokens
            ):
                raise UsageLimitExceededError(
                    f"Exceeded max_input_tokens ({self._input_tokens_used}/{self.limits.max_input_tokens}).",
                    component=component,
                )
            if (
                self.limits.max_output_tokens is not None
                and self._output_tokens_used > self.limits.max_output_tokens
            ):
                raise UsageLimitExceededError(
                    f"Exceeded max_output_tokens ({self._output_tokens_used}/{self.limits.max_output_tokens}).",
                    component=component,
                )
            if (
                self.limits.max_total_tokens is not None
                and total_tok > self.limits.max_total_tokens
            ):
                raise UsageLimitExceededError(
                    f"Exceeded max_total_tokens ({total_tok}/{self.limits.max_total_tokens}).",
                    component=component,
                )
            if (
                self.limits.max_cost_usd is not None
                and self._cost_usd_used > self.limits.max_cost_usd
            ):
                raise UsageLimitExceededError(
                    f"Exceeded max_cost_usd (${self._cost_usd_used:.4f}/${self.limits.max_cost_usd:.4f}).",
                    component=component,
                )

    def usage_snapshot(self) -> dict[str, int | float]:
        """Return a thread-safe snapshot of cumulative requests, tokens, and USD."""
        with self._lock:
            return {
                "requests": self._requests_used,
                "input_tokens": self._input_tokens_used,
                "output_tokens": self._output_tokens_used,
                "total_tokens": self._input_tokens_used + self._output_tokens_used,
                "cost_usd": self._cost_usd_used,
            }

    def reset_usage(self) -> None:
        """Reset cumulative usage counters."""
        with self._lock:
            self._requests_used = 0
            self._input_tokens_used = 0
            self._output_tokens_used = 0
            self._cost_usd_used = 0.0

    def fork(
        self,
        *,
        gate: PiTContextGate | None = None,
        fresh_ledger: bool = True,
        fresh_trace: bool = True,
    ) -> AgentRunContext:
        """Create an isolated context for parallel control/ablation runs.

        Shares configuration and cache settings (never mutable usage counters
        or audit/trace state unless explicitly requested).
        """
        from pyalloq_agents.evaluation.ledger import AuditLedger

        new_ledger = AuditLedger() if fresh_ledger else self.ledger
        new_trace = AgentTrace() if fresh_trace else self.trace
        return AgentRunContext(
            clock=self.clock,
            limits=self.limits,
            fallback=self.fallback,
            retry_policy=self.retry_policy,
            rate_limit=self.rate_limit,
            circuit_breaker_config=self.circuit_breaker_config,
            reasoning_effort=self.reasoning_effort,
            pricing=self.pricing,
            telemetry=self.telemetry,
            gate=gate if gate is not None else self.gate,
            cache=self.cache,
            ledger=new_ledger,
            trace=new_trace,
            max_concurrency=self.max_concurrency,
        )

    def close(self) -> None:
        """Release attached cache resources cleanly."""
        if self.cache is not None and hasattr(self.cache, "close"):
            self.cache.close()

    async def aclose(self) -> None:
        """Asynchronously release attached cache resources cleanly."""
        self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def __getstate__(self) -> dict[str, Any]:
        return {
            "clock": self.clock,
            "limits": self.limits,
            "fallback": self.fallback,
            "retry_policy": self.retry_policy,
            "rate_limit": self.rate_limit,
            "circuit_breaker_config": self.circuit_breaker_config,
            "reasoning_effort": self.reasoning_effort,
            "pricing": self.pricing,
            "telemetry": self.telemetry,
            "gate": self.gate,
            "cache": self.cache,
            "ledger": self.ledger,
            "trace": self.trace,
            "max_concurrency": self.max_concurrency,
            "_requests_used": self._requests_used,
            "_input_tokens_used": self._input_tokens_used,
            "_output_tokens_used": self._output_tokens_used,
            "_cost_usd_used": self._cost_usd_used,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.clock = state["clock"]
        self.limits = state["limits"]
        self.fallback = state["fallback"]
        self.retry_policy = state["retry_policy"]
        self.rate_limit = state["rate_limit"]
        self.circuit_breaker_config = state["circuit_breaker_config"]
        self.reasoning_effort = state["reasoning_effort"]
        self.pricing = state["pricing"]
        self.telemetry = state["telemetry"]
        self.gate = state["gate"]
        self.cache = state["cache"]
        self.ledger = state["ledger"]
        self.trace = state.get("trace", AgentTrace())
        self.max_concurrency = state["max_concurrency"]
        self._lock = threading.RLock()
        self._rate_limiter = TokenBucketRateLimiter(self.rate_limit)
        self._circuit_breaker = ProviderCircuitBreaker(self.circuit_breaker_config)
        self._requests_used = state["_requests_used"]
        self._input_tokens_used = state["_input_tokens_used"]
        self._output_tokens_used = state["_output_tokens_used"]
        self._cost_usd_used = state["_cost_usd_used"]


__all__ = ["AgentRunContext"]
