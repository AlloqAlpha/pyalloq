"""Transport-mocked real-SDK contract tests for optional LLM providers."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from typing import Any

import httpx
import pytest
from pyalloq_agents.models import (
    GeminiAdapter,
    LangChainAdapter,
    MistralAdapter,
    OpenAIAdapter,
    PydanticAIAdapter,
    as_model_adapter,
)
from pyalloq_agents.schemas.views import AssetView, CalibratedViewSet

pytestmark = pytest.mark.providers


def _sample_json() -> str:
    return CalibratedViewSet(
        views=[AssetView(ticker="ALPHA", expected_return=0.09, confidence=0.8)]
    ).model_dump_json()


def test_real_openai_sdk_with_mock_transport() -> None:
    openai = pytest.importorskip("openai")
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": _sample_json()},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
            },
        )
    )
    client = openai.OpenAI(
        api_key="test-key-not-secret",  # pragma: allowlist secret
        http_client=httpx.Client(transport=transport),
    )
    adapter = as_model_adapter((client, "gpt-4o-mini"))
    assert isinstance(adapter, OpenAIAdapter)
    resp = adapter.generate_structured("test", CalibratedViewSet)
    assert resp.output.views[0].ticker == "ALPHA"
    assert resp.usage.resolved_total == 20


def test_real_langchain_fake_chat_model() -> None:
    fake_mod = pytest.importorskip("langchain_core.language_models.fake_chat_models")
    model = fake_mod.GenericFakeChatModel(messages=iter([_sample_json()]))
    adapter = as_model_adapter(model)
    assert isinstance(adapter, LangChainAdapter)
    resp = adapter.generate_structured("test", CalibratedViewSet)
    assert resp.output.views[0].ticker == "ALPHA"


def test_real_pydantic_ai_test_model() -> None:
    pydantic_ai_test = pytest.importorskip("pydantic_ai.models.test")
    test_model = pydantic_ai_test.TestModel(
        custom_output_args=json.loads(_sample_json())
    )
    adapter = as_model_adapter(test_model)
    assert isinstance(adapter, PydanticAIAdapter)
    resp = adapter.generate_structured("test", CalibratedViewSet)
    assert isinstance(resp.output, CalibratedViewSet)


def test_real_mistral_sdk_with_mock_transport() -> None:
    mistral_mod = pytest.importorskip("mistralai")
    mistral_cls: Any = getattr(mistral_mod, "Mistral", None)
    if mistral_cls is None:
        mistral_client_mod = pytest.importorskip("mistralai.client")
        mistral_cls = mistral_client_mod.Mistral

    mistral_reqs = importlib.metadata.requires("mistralai") or []
    uses_httpx2 = any(req.startswith("httpx2") for req in mistral_reqs)
    http_mod: Any = importlib.import_module("httpx2") if uses_httpx2 else httpx

    transport = http_mod.MockTransport(
        lambda req: http_mod.Response(
            200,
            json={
                "id": "cmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mistral-large-latest",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": _sample_json()},
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 9,
                    "total_tokens": 20,
                },
            },
        )
    )
    client = mistral_cls(
        api_key="test-key-not-secret",  # pragma: allowlist secret
        client=http_mod.Client(transport=transport),
    )
    adapter = as_model_adapter((client, "mistral-large-latest"))
    assert isinstance(adapter, MistralAdapter)
    resp = adapter.generate_structured("test", CalibratedViewSet)
    assert resp.output.views[0].ticker == "ALPHA"


def test_real_gemini_sdk_import_contract() -> None:
    genai = pytest.importorskip("google.genai")
    types_mod = pytest.importorskip("google.genai.types")
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": _sample_json()}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 8,
                    "candidatesTokenCount": 7,
                    "totalTokenCount": 15,
                },
            },
        )
    )
    client = genai.Client(
        api_key="test-key-not-secret",  # pragma: allowlist secret
        http_options=types_mod.HttpOptions(
            httpx_client=httpx.Client(transport=transport)
        ),
    )
    adapter = as_model_adapter((client, "gemini-2.5-flash"))
    assert isinstance(adapter, GeminiAdapter)
    resp = adapter.generate_structured("test", CalibratedViewSet)
    assert resp.output.views[0].ticker == "ALPHA"
