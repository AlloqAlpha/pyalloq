"""Model fallback router and heterogeneous family validation."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

from pyalloq_agents.errors import AgentError, FallbackReason, ProviderError
from pyalloq_agents.models.base import (
    BaseModelAdapter,
    ModelCapabilities,
    ModelResponse,
)

logger = logging.getLogger("pyalloq_agents")

T = TypeVar("T", bound=BaseModel)


def assert_heterogeneous_families(
    adapters: Sequence[BaseModelAdapter],
    *,
    strict: bool = False,
    context_label: str = "committee",
) -> bool:
    """Verify at least two distinct foundation model families are present.

    Args:
        adapters: Sequence of adapters assigned to opposing roles or ensembles.
        strict: When ``True``, raise ``ProviderError`` if homogeneous or unknown.
        context_label: Human-readable label for warning/error messages.

    Returns:
        ``True`` if strictly heterogeneous (>= 2 distinct non-``unknown`` families).
    """
    if len(adapters) <= 1:
        return True
    families = [a.model_family for a in adapters]
    known_distinct = {f for f in families if f != "unknown"}
    has_unknown = any(f == "unknown" for f in families)
    is_heterogeneous = len(known_distinct) >= 2 and not has_unknown
    if not is_heterogeneous:
        msg = (
            f"Homogeneous or unknown model families in {context_label}: {families}. "
            "Empirical audits warn that single-family committees suffer same-model "
            "affirmation bias."
        )
        if strict:
            raise ProviderError(
                msg,
                reason=FallbackReason.PROVIDER_ERROR,
                component=context_label,
                retryable=False,
            )
        warnings.warn(msg, UserWarning, stacklevel=2)
    return is_heterogeneous


class ModelFallbackRouter(BaseModelAdapter):
    """Ordered failover router across multiple :class:`BaseModelAdapter` instances."""

    def __init__(self, adapters: Sequence[BaseModelAdapter]) -> None:
        if not adapters:
            raise ValueError("ModelFallbackRouter requires at least one adapter.")
        self.adapters = list(adapters)
        primary = self.adapters[0]
        super().__init__(
            provider="fallback_router",
            model_id="->".join(a.model_id for a in self.adapters),
            model_family=primary.model_family,
            knowledge_cutoff=primary.knowledge_cutoff,
            reasoning_effort=primary.reasoning_effort,
            capabilities=ModelCapabilities(
                native_json_schema=any(
                    a.capabilities.native_json_schema for a in self.adapters
                ),
                json_object_mode=any(
                    a.capabilities.json_object_mode for a in self.adapters
                ),
                supports_seed=all(a.capabilities.supports_seed for a in self.adapters),
                supports_logprobs=any(
                    a.capabilities.supports_logprobs for a in self.adapters
                ),
            ),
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
        last_err: Exception | None = None
        for idx, adapter in enumerate(self.adapters):
            try:
                return adapter.generate_structured(
                    prompt,
                    output_schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    seed=seed,
                    max_tokens=max_tokens,
                    metadata=metadata,
                )
            except AgentError as exc:
                last_err = exc
                logger.warning(
                    "Fallback adapter %d/%d (%s) failed: %s",
                    idx + 1,
                    len(self.adapters),
                    adapter.model_id,
                    exc,
                )
        assert last_err is not None
        raise last_err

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
        last_err: Exception | None = None
        for idx, adapter in enumerate(self.adapters):
            try:
                return await adapter.agenerate_structured(
                    prompt,
                    output_schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    seed=seed,
                    max_tokens=max_tokens,
                    metadata=metadata,
                )
            except AgentError as exc:
                last_err = exc
                logger.warning(
                    "Async fallback adapter %d/%d (%s) failed: %s",
                    idx + 1,
                    len(self.adapters),
                    adapter.model_id,
                    exc,
                )
        assert last_err is not None
        raise last_err

    def close(self) -> None:
        for adapter in self.adapters:
            adapter.close()

    async def aclose(self) -> None:
        for adapter in self.adapters:
            await adapter.aclose()

    def __getstate__(self) -> dict[str, Any]:
        return {"adapters": self.adapters}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.adapters = list(state["adapters"])
        primary = self.adapters[0]
        super().__init__(
            provider="fallback_router",
            model_id="->".join(a.model_id for a in self.adapters),
            model_family=primary.model_family,
            knowledge_cutoff=primary.knowledge_cutoff,
            reasoning_effort=primary.reasoning_effort,
            capabilities=ModelCapabilities(
                native_json_schema=any(
                    a.capabilities.native_json_schema for a in self.adapters
                ),
                json_object_mode=any(
                    a.capabilities.json_object_mode for a in self.adapters
                ),
                supports_seed=all(a.capabilities.supports_seed for a in self.adapters),
                supports_logprobs=any(
                    a.capabilities.supports_logprobs for a in self.adapters
                ),
            ),
        )


__all__ = ["ModelFallbackRouter", "assert_heterogeneous_families"]
