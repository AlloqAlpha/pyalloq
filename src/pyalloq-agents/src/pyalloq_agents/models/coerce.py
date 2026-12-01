"""Auto-coercion utilities turning any BYOM object or spec into a BaseModelAdapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

from pyalloq_agents.models.base import BaseModelAdapter, KnowledgeCutoff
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

ModelLike: TypeAlias = BaseModelAdapter | str | tuple[Any, str] | Any


def _coerce_provider_string(
    spec: str, *, knowledge_cutoff: KnowledgeCutoff = None
) -> BaseModelAdapter:
    if ":" not in spec:
        raise ValueError(
            f"Model string '{spec}' must use '<provider>:<model_id>' format "
            "(e.g. 'openrouter:anthropic/claude-3.5-sonnet', 'openai:gpt-4o-mini', "
            "'gemini:gemini-2.5-flash', 'mistral:mistral-large-latest', 'ollama:llama3.2')."
        )
    prefix, model_id = spec.split(":", 1)
    prefix = prefix.strip().lower()
    model_id = model_id.strip()
    if not model_id:
        raise ValueError(f"Empty model_id in provider spec '{spec}'.")

    if prefix == "openrouter":
        return openrouter_adapter(model_id, knowledge_cutoff=knowledge_cutoff)
    if prefix == "ollama":
        return ollama_adapter(model_id, knowledge_cutoff=knowledge_cutoff)
    if prefix == "vllm":
        return vllm_adapter(model_id, knowledge_cutoff=knowledge_cutoff)
    if prefix == "lmstudio":
        return lmstudio_adapter(model_id, knowledge_cutoff=knowledge_cutoff)
    if prefix == "openai":
        return OpenAIAdapter(model_id=model_id, knowledge_cutoff=knowledge_cutoff)
    if prefix in ("gemini", "google"):
        return GeminiAdapter(model_id=model_id, knowledge_cutoff=knowledge_cutoff)
    if prefix == "mistral":
        return MistralAdapter(model_id=model_id, knowledge_cutoff=knowledge_cutoff)
    if prefix in ("openai_compat", "openai-compatible"):
        return OpenAICompatibleAdapter(
            model_id=model_id, knowledge_cutoff=knowledge_cutoff
        )
    raise ValueError(f"Unsupported provider prefix '{prefix}' in '{spec}'.")


def _coerce_client_pair(
    client: Any,
    model_id: str | None = None,
    *,
    knowledge_cutoff: KnowledgeCutoff = None,
) -> BaseModelAdapter:
    mod = getattr(type(client), "__module__", "")
    cls_name = type(client).__name__

    if mod.startswith("pydantic_ai"):
        return PydanticAIAdapter(
            client, model_id=model_id, knowledge_cutoff=knowledge_cutoff
        )
    if mod.startswith("langchain") or (
        hasattr(client, "with_structured_output") and hasattr(client, "invoke")
    ):
        return LangChainAdapter(
            client, model_id=model_id, knowledge_cutoff=knowledge_cutoff
        )
    if mod.startswith("openai"):
        is_async = "Async" in cls_name
        base_url = str(getattr(client, "base_url", "") or "")
        if "openrouter.ai" in base_url:
            return OpenAIAdapter(
                model_id=model_id or "openai/gpt-4o-mini",
                client=None if is_async else client,
                async_client=client if is_async else None,
                knowledge_cutoff=knowledge_cutoff,
            )
        return OpenAIAdapter(
            model_id=model_id or "gpt-4o-mini",
            client=None if is_async else client,
            async_client=client if is_async else None,
            knowledge_cutoff=knowledge_cutoff,
        )
    if mod.startswith("google.genai"):
        return GeminiAdapter(
            model_id=model_id or "gemini-2.5-flash",
            client=client,
            knowledge_cutoff=knowledge_cutoff,
        )
    if mod.startswith("mistralai"):
        return MistralAdapter(
            model_id=model_id or "mistral-large-latest",
            client=client,
            knowledge_cutoff=knowledge_cutoff,
        )
    if mod.startswith("httpx"):
        is_async = "AsyncClient" in cls_name
        return OpenAICompatibleAdapter(
            model_id=model_id or "gpt-4o-mini",
            http_client=None if is_async else client,
            async_http_client=client if is_async else None,
            knowledge_cutoff=knowledge_cutoff,
        )
    raise TypeError(
        f"Cannot auto-coerce object of type '{mod}.{cls_name}' into a BaseModelAdapter."
    )


def as_model_adapter(
    model: ModelLike,
    *,
    knowledge_cutoff: KnowledgeCutoff = None,
) -> BaseModelAdapter:
    """Coerce any supported model object, tuple ``(client, model_id)``, string, or callable."""
    if isinstance(model, BaseModelAdapter):
        return model
    if isinstance(model, str):
        return _coerce_provider_string(model, knowledge_cutoff=knowledge_cutoff)
    if isinstance(model, tuple) and len(model) == 2 and isinstance(model[1], str):
        return _coerce_client_pair(
            model[0], model[1], knowledge_cutoff=knowledge_cutoff
        )
    if callable(model) and not (
        getattr(type(model), "__module__", "").startswith(("pydantic_ai", "langchain"))
        or hasattr(model, "with_structured_output")
    ):
        return CallableModelAdapter(model, knowledge_cutoff=knowledge_cutoff)
    return _coerce_client_pair(model, None, knowledge_cutoff=knowledge_cutoff)


def coerce_models(
    models: ModelLike | Sequence[ModelLike],
    *,
    knowledge_cutoff: KnowledgeCutoff = None,
) -> list[BaseModelAdapter]:
    """Coerce a single ``ModelLike`` or sequence of ``ModelLike``s into a non-empty list."""
    if (
        isinstance(models, Sequence) and not isinstance(models, (str, bytes, tuple))
    ) or (
        isinstance(models, tuple)
        and (len(models) != 2 or not isinstance(models[1], str))
    ):
        out = [as_model_adapter(m, knowledge_cutoff=knowledge_cutoff) for m in models]
    else:
        out = [as_model_adapter(models, knowledge_cutoff=knowledge_cutoff)]
    if not out:
        raise ValueError("At least one model must be provided.")
    return out


__all__ = ["ModelLike", "as_model_adapter", "coerce_models"]
