"""Base model adapter port, response contracts, and FinCAD logit protocol."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, Self, TypeVar, runtime_checkable

from pydantic import BaseModel, SecretStr

from pyalloq_agents.config import ReasoningEffortConfig
from pyalloq_agents.errors import FallbackReason, ProviderError

T = TypeVar("T", bound=BaseModel)

KnowledgeCutoff = dt.date | Literal["unknown"] | None


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized token accounting across all LLM providers."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int | None = None

    @property
    def resolved_total(self) -> int:
        if self.total_tokens is not None:
            return max(0, int(self.total_tokens))
        return max(0, int(self.input_tokens)) + max(0, int(self.output_tokens))


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """Advertised structured-output and reproducibility capabilities of an adapter."""

    native_json_schema: bool = True
    json_object_mode: bool = True
    supports_seed: bool = False
    supports_logprobs: bool = False
    supports_system_role: bool = True


@dataclass(frozen=True, slots=True)
class ModelResponse(Generic[T]):
    """Typed structured response emitted by any :class:`BaseModelAdapter`."""

    output: T
    model_id: str
    provider: str
    model_family: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    decode_tier: str = "native_schema"
    raw_text: str = ""
    raw_messages: tuple[dict[str, Any], ...] = ()
    cache_hit: bool = False


@runtime_checkable
class LogitProvider(Protocol):
    """Port for local open-weight models exposing next-token log-probabilities.

    Used by :class:`FinCADLogitAdapter` (Li, Wang & Ma, EMNLP 2026) for
    inference-time parametric memory subtraction.
    """

    def get_label_logprobs(
        self,
        prompt: str,
        candidate_labels: list[str],
        *,
        system_prompt: str = "",
    ) -> dict[str, float]:
        """Return log-probability score for each label in ``candidate_labels``."""
        ...


def infer_model_family(provider: str, model_id: str) -> str:
    """Infer foundation model family from ``provider`` and ``model_id``."""
    mid = model_id.lower()
    if "/" in mid:
        vendor = mid.split("/", 1)[0]
        mapping = {
            "anthropic": "anthropic",
            "openai": "openai",
            "google": "google",
            "mistralai": "mistral",
            "meta-llama": "llama",
            "qwen": "qwen",
            "deepseek": "deepseek",
            "x-ai": "xai",
        }
        if vendor in mapping:
            return mapping[vendor]
        return vendor
    if mid.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if mid.startswith("claude"):
        return "anthropic"
    if mid.startswith(("gemini", "gemma")):
        return "google"
    if mid.startswith(("mistral", "mixtral", "codestral", "ministral")):
        return "mistral"
    if mid.startswith("llama"):
        return "llama"
    if mid.startswith("qwen"):
        return "qwen"
    if provider in ("openai", "gemini", "mistral", "anthropic"):
        return provider
    return "unknown"


def extract_json_payload(text: str) -> str:
    """Extract a JSON object substring from raw model text or markdown fences."""
    stripped = text.strip()
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        return fence_match.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def looks_truncated_json(text: str, finish_reason: str = "") -> bool:
    """Heuristically detect truncated JSON outputs due to token-limit cutoff."""
    if finish_reason.lower() in ("length", "max_tokens", "max_output_tokens"):
        return True
    s = text.strip()
    if not s:
        return False
    if s.startswith("{") and not s.endswith("}"):
        return True
    try:
        json.loads(extract_json_payload(s))
        return False
    except json.JSONDecodeError as exc:
        msg = exc.msg.lower()
        return "eof" in msg or "unterminated" in msg or s.count("{") > s.count("}")


class BaseModelAdapter(ABC):
    """Port interface implemented by every BYOM LLM provider adapter."""

    def __init__(
        self,
        *,
        provider: str,
        model_id: str,
        model_family: str | None = None,
        knowledge_cutoff: KnowledgeCutoff = None,
        api_key: str | SecretStr | None = None,
        api_key_env: str | None = None,
        reasoning_effort: ReasoningEffortConfig | None = None,
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        self.provider = provider
        self.model_id = model_id
        self.model_family = (
            model_family
            if model_family is not None
            else infer_model_family(provider, model_id)
        )
        self.knowledge_cutoff: KnowledgeCutoff = knowledge_cutoff
        if isinstance(api_key, SecretStr):
            self.api_key: SecretStr | None = api_key
        elif isinstance(api_key, str) and api_key:
            self.api_key = SecretStr(api_key)
        else:
            env_val = os.environ.get(api_key_env, "") if api_key_env else ""
            self.api_key = SecretStr(env_val) if env_val else None
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort or ReasoningEffortConfig()
        self.capabilities = capabilities or ModelCapabilities()

    def _get_api_key_value(self) -> str | None:
        if self.api_key is not None:
            return self.api_key.get_secret_value()
        if self.api_key_env:
            val = os.environ.get(self.api_key_env, "")
            return val or None
        return None

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(provider={self.provider!r}, "
            f"model_id={self.model_id!r}, family={self.model_family!r})"
        )

    @abstractmethod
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
        """Synchronously generate a validated ``output_schema`` instance."""
        ...

    @abstractmethod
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
        """Asynchronously generate a validated ``output_schema`` instance."""
        ...

    def close(self) -> None:
        """Close underlying sync transport resources if owned by this adapter."""

    async def aclose(self) -> None:
        """Close underlying async transport resources if owned by this adapter."""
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
        """Serialize only picklable configuration (never live sockets or raw secrets)."""
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "model_family": self.model_family,
            "knowledge_cutoff": self.knowledge_cutoff,
            "api_key_env": self.api_key_env,
            "reasoning_effort": self.reasoning_effort,
            "capabilities": self.capabilities,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.provider = state["provider"]
        self.model_id = state["model_id"]
        self.model_family = state["model_family"]
        self.knowledge_cutoff = state["knowledge_cutoff"]
        self.api_key_env = state["api_key_env"]
        self.reasoning_effort = state["reasoning_effort"]
        self.capabilities = state["capabilities"]
        env_val = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        self.api_key = SecretStr(env_val) if env_val else None

    @staticmethod
    def _ensure_not_empty(text: str, *, provider: str) -> None:
        if not text.strip():
            raise ProviderError(
                f"{provider} returned an empty response.",
                reason=FallbackReason.REFUSAL,
                component=provider,
                retryable=True,
            )


__all__ = [
    "BaseModelAdapter",
    "KnowledgeCutoff",
    "LogitProvider",
    "ModelCapabilities",
    "ModelResponse",
    "TokenUsage",
    "extract_json_payload",
    "infer_model_family",
    "looks_truncated_json",
]
