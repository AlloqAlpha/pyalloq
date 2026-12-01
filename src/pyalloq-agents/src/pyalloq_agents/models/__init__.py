"""BYOM model adapters, coercion, resilience, and test doubles."""

from pyalloq_agents.models.base import (
    BaseModelAdapter,
    KnowledgeCutoff,
    LogitProvider,
    ModelCapabilities,
    ModelResponse,
    TokenUsage,
    infer_model_family,
)
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter, coerce_models
from pyalloq_agents.models.fallback import (
    ModelFallbackRouter,
    assert_heterogeneous_families,
)
from pyalloq_agents.models.providers import (
    CallableModelAdapter,
    GeminiAdapter,
    LangChainAdapter,
    MistralAdapter,
    OpenAIAdapter,
    OpenAICompatibleAdapter,
    PydanticAIAdapter,
    lmstudio_adapter,
    ollama_adapter,
    openrouter_adapter,
    vllm_adapter,
)
from pyalloq_agents.models.testing import DeterministicTestModel, ScriptedModel

__all__ = [
    "BaseModelAdapter",
    "CallableModelAdapter",
    "DeterministicTestModel",
    "GeminiAdapter",
    "KnowledgeCutoff",
    "LangChainAdapter",
    "LogitProvider",
    "MistralAdapter",
    "ModelCapabilities",
    "ModelFallbackRouter",
    "ModelLike",
    "ModelResponse",
    "OpenAIAdapter",
    "OpenAICompatibleAdapter",
    "PydanticAIAdapter",
    "ScriptedModel",
    "TokenUsage",
    "as_model_adapter",
    "assert_heterogeneous_families",
    "coerce_models",
    "infer_model_family",
    "lmstudio_adapter",
    "ollama_adapter",
    "openrouter_adapter",
    "vllm_adapter",
]
