"""Internal concurrency, rate-limiting, retry, and circuit-breaker primitives."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Callable, Coroutine, Sequence
from typing import Any, TypeVar

from pyalloq_agents.config import CircuitBreakerConfig, RateLimitConfig, RetryPolicy
from pyalloq_agents.errors import CircuitOpenError, FallbackReason, ProviderError

T = TypeVar("T")


def run_coro_sync(coro_factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Execute an async coroutine synchronously without nesting on user loops.

    If no event loop is running in the current thread, runs ``asyncio.run``.
    If an event loop is already running (e.g. inside Jupyter or an async app),
    raises ``ProviderError(reason=UNSUPPORTED_EVENT_LOOP)`` rather than binding
    a user's ``AsyncClient`` to a conflicting background loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    raise ProviderError(
        "Cannot invoke sync helper over an async-only client inside an active "
        "event loop; use the async `a*` method or pass a sync client.",
        reason=FallbackReason.UNSUPPORTED_EVENT_LOOP,
        component="runtime",
        retryable=False,
    )


async def gather_bounded(
    coros: Sequence[Coroutine[Any, Any, T]],
    *,
    max_concurrency: int = 8,
) -> list[T]:
    """Run coroutines concurrently with a bounded ``asyncio.Semaphore``."""
    limit = max(1, int(max_concurrency))
    sem = asyncio.Semaphore(limit)

    async def _run_one(coro: Coroutine[Any, Any, T]) -> T:
        async with sem:
            return await coro

    return list(await asyncio.gather(*(_run_one(c) for c in coros)))


class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter supporting sync and async waits."""

    def __init__(self, config: RateLimitConfig) -> None:
        self.config = config
        self._tokens = float(config.burst_capacity)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _consume_or_wait_time(self) -> float:
        with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last_refill)
            self._tokens = min(
                float(self.config.burst_capacity),
                self._tokens + elapsed * self.config.requests_per_second,
            )
            self._last_refill = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return 0.0
            needed = 1.0 - self._tokens
            return needed / self.config.requests_per_second

    def acquire(self) -> None:
        """Block until a request token is available."""
        while True:
            wait = self._consume_or_wait_time()
            if wait <= 0.0:
                return
            time.sleep(wait)

    async def aacquire(self) -> None:
        """Asynchronously wait until a request token is available."""
        while True:
            wait = self._consume_or_wait_time()
            if wait <= 0.0:
                return
            await asyncio.sleep(wait)

    def __getstate__(self) -> dict[str, Any]:
        return {"config": self.config}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.config = state["config"]
        self._tokens = float(self.config.burst_capacity)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()


class ProviderCircuitBreaker:
    """Thread-safe per-provider circuit breaker."""

    def __init__(self, config: CircuitBreakerConfig) -> None:
        self.config = config
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Raise ``CircuitOpenError`` if the circuit for ``key`` is currently open."""
        with self._lock:
            until = self._open_until.get(key)
            if until is not None:
                now = time.monotonic()
                if now < until:
                    raise CircuitOpenError(
                        f"Circuit breaker open for '{key}' for {until - now:.1f}s.",
                        component=key,
                    )
                # Half-open transition: allow probe
                self._open_until.pop(key, None)
                self._failures[key] = max(0, self.config.failure_threshold - 1)

    def record_success(self, key: str) -> None:
        """Reset consecutive failure count for ``key``."""
        with self._lock:
            self._failures[key] = 0
            self._open_until.pop(key, None)

    def record_failure(self, key: str) -> None:
        """Increment failure counter and open circuit when threshold is reached."""
        with self._lock:
            count = self._failures.get(key, 0) + 1
            self._failures[key] = count
            if count >= self.config.failure_threshold:
                self._open_until[key] = (
                    time.monotonic() + self.config.recovery_timeout_seconds
                )

    def __getstate__(self) -> dict[str, Any]:
        return {"config": self.config}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.config = state["config"]
        self._failures = {}
        self._open_until = {}
        self._lock = threading.Lock()


def compute_backoff_delay(
    attempt: int,
    policy: RetryPolicy,
    *,
    retry_after: float | None = None,
) -> float:
    """Compute bounded exponential backoff delay with symmetric jitter."""
    if retry_after is not None and retry_after >= 0.0:
        return min(policy.max_delay_seconds, retry_after)
    raw = policy.base_delay_seconds * (2.0**attempt)
    capped = min(policy.max_delay_seconds, raw)
    jitter = capped * policy.jitter_fraction * (2.0 * random.random() - 1.0)
    return max(0.0, capped + jitter)


__all__ = [
    "ProviderCircuitBreaker",
    "TokenBucketRateLimiter",
    "compute_backoff_delay",
    "gather_bounded",
    "run_coro_sync",
]
