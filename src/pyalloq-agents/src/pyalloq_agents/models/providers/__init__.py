"""Provider adapter implementations for BYOM."""

from pyalloq_agents.models.providers.callable import CallableModelAdapter
from pyalloq_agents.models.providers.gemini import GeminiAdapter
from pyalloq_agents.models.providers.langchain import LangChainAdapter
from pyalloq_agents.models.providers.mistral import MistralAdapter
from pyalloq_agents.models.providers.openai import OpenAIAdapter
from pyalloq_agents.models.providers.openai_compat import (
    OpenAICompatibleAdapter,
    lmstudio_adapter,
    ollama_adapter,
    openrouter_adapter,
    vllm_adapter,
)
from pyalloq_agents.models.providers.pydantic_ai import PydanticAIAdapter

__all__ = [
    "CallableModelAdapter",
    "GeminiAdapter",
    "LangChainAdapter",
    "MistralAdapter",
    "OpenAIAdapter",
    "OpenAICompatibleAdapter",
    "PydanticAIAdapter",
    "lmstudio_adapter",
    "ollama_adapter",
    "openrouter_adapter",
    "vllm_adapter",
]
