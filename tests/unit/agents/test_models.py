"""Tests for BYOM coercion, 3-tier decoding, resilience, pickling, and fake SDKs."""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
import types
import warnings
from typing import Any

import httpx
import pytest
from pyalloq_agents.config import (
    CircuitBreakerConfig,
    RateLimitConfig,
    ReasoningEffortConfig,
    RetryPolicy,
    UsageLimits,
)
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import (
    AgentError,
    CircuitOpenError,
    FallbackReason,
    ProviderError,
    SchemaValidationError,
    UsageLimitExceededError,
)
from pyalloq_agents.models import (
    CallableModelAdapter,
    DeterministicTestModel,
    GeminiAdapter,
    LangChainAdapter,
    MistralAdapter,
    ModelFallbackRouter,
    OpenAIAdapter,
    OpenAICompatibleAdapter,
    PydanticAIAdapter,
    as_model_adapter,
    assert_heterogeneous_families,
    coerce_models,
    lmstudio_adapter,
    ollama_adapter,
    openrouter_adapter,
    vllm_adapter,
)
from pyalloq_agents.models.structured import _GLOBAL_DOWNGRADE_REGISTRY
from pyalloq_agents.schemas.views import AssetView, CalibratedViewSet
from pydantic import SecretStr

from ._contracts import ModelAdapterContractTests


class TestDeterministicModelContract(ModelAdapterContractTests):
    def make_adapter(self) -> DeterministicTestModel:
        return DeterministicTestModel()


class TestOpenAICompatibleContract(ModelAdapterContractTests):
    def make_adapter(self) -> OpenAICompatibleAdapter:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": CalibratedViewSet(
                                    views=[
                                        AssetView(ticker="ALPHA", expected_return=0.08)
                                    ]
                                ).model_dump_json()
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 25,
                        "completion_tokens": 12,
                        "total_tokens": 37,
                    },
                }
            )
            return httpx.Response(
                200, text=body, headers={"Content-Type": "application/json"}
            )

        transport = httpx.MockTransport(_handler)
        return OpenAICompatibleAdapter(
            model_id="anthropic/claude-3.5-sonnet",
            provider="openrouter",
            api_key="test-key-not-secret",  # pragma: allowlist secret
            http_client=httpx.Client(transport=transport),
            async_http_client=httpx.AsyncClient(transport=transport),
        )


def test_agent_error_is_not_runtime_error() -> None:
    err = AgentError("boom", reason=FallbackReason.PROVIDER_ERROR)
    assert isinstance(err, Exception)
    assert not isinstance(err, RuntimeError)
    assert not isinstance(err, ValueError)


def test_secret_str_not_leaked_in_repr_or_pickle() -> None:
    secret_val = "demo-token-do-not-leak"  # pragma: allowlist secret
    adapter = OpenAICompatibleAdapter(
        model_id="openai/gpt-4o-mini",
        api_key=secret_val,
        api_key_env=None,
    )
    assert secret_val not in repr(adapter)
    raw_bytes = pickle.dumps(adapter)
    assert secret_val.encode() not in raw_bytes
    adapter.close()


def test_provider_string_coercion_and_presets() -> None:
    for spec, expected_provider in (
        ("openrouter:anthropic/claude-3.5-sonnet", "openrouter"),
        ("openai:gpt-4o-mini", "openai"),
        ("gemini:gemini-2.5-flash", "gemini"),
        ("mistral:mistral-large-latest", "mistral"),
        ("ollama:llama3.2", "ollama"),
        ("vllm:Qwen/Qwen2.5-7B-Instruct", "vllm"),
        ("lmstudio:local-model", "lmstudio"),
    ):
        ad = as_model_adapter(spec)
        assert ad.provider == expected_provider
        ad.close()

    assert isinstance(openrouter_adapter("openai/gpt-4o"), OpenAICompatibleAdapter)
    assert isinstance(ollama_adapter("llama3.2"), OpenAICompatibleAdapter)
    assert isinstance(vllm_adapter("qwen"), OpenAICompatibleAdapter)
    assert isinstance(lmstudio_adapter("local"), OpenAICompatibleAdapter)
    with pytest.raises(ValueError):
        as_model_adapter("missing_colon")
    with pytest.raises(ValueError):
        as_model_adapter("unknown_vendor:model")


def test_callable_coercion_sync_and_async() -> None:
    def my_fn(prompt: str, schema: type[CalibratedViewSet]) -> dict[str, Any]:
        return {"views": [{"ticker": "ALPHA", "expected_return": 0.12}]}

    ad = as_model_adapter(my_fn)
    assert isinstance(ad, CallableModelAdapter)
    assert ad.model_family == "unknown"
    resp = ad.generate_structured("hi", CalibratedViewSet)
    assert resp.output.views[0].expected_return == pytest.approx(0.12)

    async def my_async_fn(prompt: str) -> str:
        return CalibratedViewSet(
            views=[AssetView(ticker="BETA", expected_return=-0.05)]
        ).model_dump_json()

    ad_async = as_model_adapter(my_async_fn)
    res_sync = ad_async.generate_structured("hi", CalibratedViewSet)
    assert res_sync.output.views[0].ticker == "BETA"

    async def _inside_loop() -> None:
        with pytest.raises(ProviderError) as exc_info:
            ad_async.generate_structured("hi", CalibratedViewSet)
        assert exc_info.value.reason == FallbackReason.UNSUPPORTED_EVENT_LOOP
        res_ok = await ad_async.agenerate_structured("hi", CalibratedViewSet)
        assert res_ok.output.views[0].ticker == "BETA"

    asyncio.run(_inside_loop())


def test_three_tier_downgrade_retry_and_truncation() -> None:
    _GLOBAL_DOWNGRADE_REGISTRY.clear()
    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        payload = json.loads(request.content.decode())
        rf = payload.get("response_format", {})
        # 1st attempt: 429 rate limit with Retry-After: 0
        if attempts["count"] == 1:
            return httpx.Response(429, text="rate limit", headers={"Retry-After": "0"})
        # 2nd attempt: reject native json_schema with HTTP 400
        if rf.get("type") == "json_schema":
            return httpx.Response(400, text="json_schema unsupported")
        # 3rd attempt: succeed via json_object
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": CalibratedViewSet(
                                views=[AssetView(ticker="ALPHA", expected_return=0.10)]
                            ).model_dump_json()
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    transport = httpx.MockTransport(_handler)
    with OpenAICompatibleAdapter(
        model_id="test/downgrade-model",
        provider="openrouter",
        retry_policy=RetryPolicy(
            max_retries=1, base_delay_seconds=0.0, jitter_fraction=0.0
        ),
        http_client=httpx.Client(transport=transport),
    ) as ad:
        resp = ad.generate_structured("test", CalibratedViewSet)
        assert resp.decode_tier == "json_object"
        # Subsequent call goes straight to downgraded json_object tier
        resp2 = ad.generate_structured("test", CalibratedViewSet)
        assert resp2.decode_tier == "json_object"

    # Truncation detection -> SchemaValidationError(TRUNCATED_OUTPUT)
    trunc_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"views":[{"ticker":"A"'},
                    }
                ]
            },
        )
    )
    with OpenAICompatibleAdapter(
        model_id="test/trunc",
        http_client=httpx.Client(transport=trunc_transport),
    ) as ad_trunc:
        with pytest.raises(SchemaValidationError) as exc_info:
            ad_trunc.generate_structured("test", CalibratedViewSet)
        assert exc_info.value.reason == FallbackReason.TRUNCATED_OUTPUT


def test_circuit_breaker_and_usage_limits() -> None:
    def _fail(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    with OpenAICompatibleAdapter(
        model_id="test/cb",
        retry_policy=RetryPolicy(max_retries=0),
        circuit_breaker=CircuitBreakerConfig(
            failure_threshold=2, recovery_timeout_seconds=60.0
        ),
        rate_limit=RateLimitConfig(requests_per_second=1000.0, burst_capacity=10),
        http_client=httpx.Client(transport=httpx.MockTransport(_fail)),
    ) as ad:
        with pytest.raises(ProviderError):
            ad.generate_structured("x", CalibratedViewSet)
        with pytest.raises(ProviderError):
            ad.generate_structured("x", CalibratedViewSet)
        with pytest.raises(CircuitOpenError):
            ad.generate_structured("x", CalibratedViewSet)

    with AgentRunContext(limits=UsageLimits(max_requests=1, max_cost_usd=0.01)) as ctx:
        ctx.record_usage(input_tokens=10, output_tokens=10, cost_usd=0.005)
        with pytest.raises(UsageLimitExceededError):
            ctx.check_before_request()


def test_fallback_router_and_heterogeneity_warnings() -> None:
    bad = DeterministicTestModel(model_id="bad", fail_with=FallbackReason.REFUSAL)
    good = DeterministicTestModel(model_id="good", model_family="llama")
    router = ModelFallbackRouter([bad, good])
    resp = router.generate_structured("test", CalibratedViewSet)
    assert resp.model_id == "good"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ReasoningEffortConfig(effort="high")
        assert_heterogeneous_families(
            [
                DeterministicTestModel(model_family="openai"),
                DeterministicTestModel(model_family="openai"),
            ]
        )
        assert len(caught) >= 2

    assert assert_heterogeneous_families(
        [
            DeterministicTestModel(model_family="openai"),
            DeterministicTestModel(model_family="anthropic"),
        ]
    )
    assert len(coerce_models(["openai:gpt-4o-mini", "gemini:gemini-2.5-flash"])) == 2


def test_duck_typed_native_sdk_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise OpenAI, Gemini, Mistral, LangChain, and PydanticAI adapters with fake SDK clients."""
    sample_json = CalibratedViewSet(
        views=[AssetView(ticker="ALPHA", expected_return=0.11)]
    ).model_dump_json()

    # 1. Fake OpenAI client
    fake_oai_resp = types.SimpleNamespace(
        choices=[
            types.SimpleNamespace(
                finish_reason="stop",
                message=types.SimpleNamespace(content=sample_json, refusal=None),
            )
        ],
        usage=types.SimpleNamespace(
            prompt_tokens=20, completion_tokens=15, total_tokens=35
        ),
    )
    fake_oai = types.SimpleNamespace(
        chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=lambda **kw: fake_oai_resp)
        )
    )
    oai_ad = OpenAIAdapter(model_id="gpt-4o-mini", client=fake_oai)
    assert (
        oai_ad.generate_structured("hi", CalibratedViewSet).output.views[0].ticker
        == "ALPHA"
    )

    # 2. Fake Gemini client
    fake_gem_resp = types.SimpleNamespace(
        text=sample_json,
        usage_metadata=types.SimpleNamespace(
            prompt_token_count=12, candidates_token_count=8, total_token_count=20
        ),
        candidates=[types.SimpleNamespace(finish_reason="STOP")],
    )
    fake_gem = types.SimpleNamespace(
        models=types.SimpleNamespace(generate_content=lambda **kw: fake_gem_resp)
    )
    gem_ad = GeminiAdapter(
        model_id="gemini-2.5-flash", client=fake_gem, api_key=SecretStr("x")
    )
    assert (
        gem_ad.generate_structured("hi", CalibratedViewSet).usage.resolved_total == 20
    )

    # 3. Fake Mistral client
    fake_mis_resp = types.SimpleNamespace(
        choices=[
            types.SimpleNamespace(
                finish_reason="stop",
                message=types.SimpleNamespace(content=sample_json),
            )
        ],
        usage=types.SimpleNamespace(
            prompt_tokens=14, completion_tokens=9, total_tokens=23
        ),
    )
    fake_mis = types.SimpleNamespace(
        chat=types.SimpleNamespace(complete=lambda **kw: fake_mis_resp)
    )
    mis_ad = MistralAdapter(model_id="mistral-large-latest", client=fake_mis)
    assert mis_ad.generate_structured("hi", CalibratedViewSet).output.views[
        0
    ].expected_return == pytest.approx(0.11)

    # 4. Fake LangChain BaseChatModel (inject lightweight fake langchain_core.messages)
    fake_lc_msgs = types.ModuleType("langchain_core.messages")

    class _Msg:
        def __init__(self, content: str) -> None:
            self.content = content

    fake_lc_msgs.HumanMessage = _Msg  # type: ignore[attr-defined]
    fake_lc_msgs.SystemMessage = _Msg  # type: ignore[attr-defined]
    fake_lc_root = types.ModuleType("langchain_core")
    monkeypatch.setitem(sys.modules, "langchain_core", fake_lc_root)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", fake_lc_msgs)

    class _FakeLCModel:
        model_name = "claude-3-5-sonnet"

        def with_structured_output(
            self, schema: type[Any], include_raw: bool = True
        ) -> Any:
            return types.SimpleNamespace(
                invoke=lambda msgs: {
                    "parsed": schema.model_validate_json(sample_json),
                    "raw": types.SimpleNamespace(
                        usage_metadata={
                            "input_tokens": 9,
                            "output_tokens": 7,
                            "total_tokens": 16,
                        }
                    ),
                }
            )

        def invoke(self, msgs: Any) -> Any:
            return types.SimpleNamespace(content=sample_json, usage_metadata={})

    lc_ad = as_model_adapter(_FakeLCModel())
    assert isinstance(lc_ad, LangChainAdapter)
    assert lc_ad.generate_structured("hi", CalibratedViewSet).usage.resolved_total == 16

    # 5. Fake Pydantic AI Model/Agent
    fake_pai = types.ModuleType("pydantic_ai")

    class _FakeAgent:
        def __init__(
            self, model: Any, output_type: type[Any], instructions: str | None = None
        ) -> None:
            self.model = model
            self.output_type = output_type

        def run_sync(self, prompt: str) -> Any:
            return types.SimpleNamespace(
                output=self.output_type.model_validate_json(sample_json),
                usage=lambda: types.SimpleNamespace(
                    input_tokens=11, output_tokens=6, total_tokens=17
                ),
                all_messages_json=lambda: b'[{"kind":"request"}]',
            )

    fake_pai.Agent = _FakeAgent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pydantic_ai", fake_pai)
    pai_ad = PydanticAIAdapter(types.SimpleNamespace(model_name="gpt-4o"))
    pai_res = pai_ad.generate_structured("hi", CalibratedViewSet)
    assert pai_res.usage.resolved_total == 17
    assert len(pai_res.raw_messages) == 1


def test_async_openai_compat_repair_and_presets_and_coercion_errors() -> None:
    _GLOBAL_DOWNGRADE_REGISTRY.clear()
    calls = {"n": 0}

    def _async_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        payload = json.loads(request.content.decode())
        rf = payload.get("response_format", {})
        if rf.get("type") == "json_schema":
            return httpx.Response(400, text="schema unsupported")
        if calls["n"] == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"views": "wrong_type"}'},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": CalibratedViewSet(
                                views=[AssetView(ticker="ALPHA", expected_return=0.14)]
                            ).model_dump_json()
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 6,
                    "total_tokens": 11,
                },
            },
        )

    async def _run() -> None:
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(_async_handler))
        async with OpenAICompatibleAdapter(
            model_id="test/async-model",
            provider="openrouter",
            retry_policy=RetryPolicy(max_retries=0),
            async_http_client=async_client,
        ) as ad:
            res = await ad.agenerate_structured("test", CalibratedViewSet)
            assert res.decode_tier == "json_object"
            assert res.output.views[0].ticker == "ALPHA"

        # Async ModelFallbackRouter succeeds on 2nd model
        r_async = ModelFallbackRouter(
            [
                DeterministicTestModel(
                    model_id="a_bad", fail_with=FallbackReason.TIMEOUT
                ),
                DeterministicTestModel(model_id="a_good", model_family="llama"),
            ]
        )
        r_res = await r_async.agenerate_structured("hi", CalibratedViewSet)
        assert r_res.model_id == "a_good"
        await async_client.aclose()

    asyncio.run(_run())

    # Coercion presets & error cases
    assert isinstance(
        openrouter_adapter("meta-llama/llama-3-70b-instruct"), OpenAICompatibleAdapter
    )
    assert isinstance(ollama_adapter("llama3.1:8b"), OpenAICompatibleAdapter)
    assert isinstance(vllm_adapter("Qwen/Qwen2.5-72B"), OpenAICompatibleAdapter)
    assert isinstance(lmstudio_adapter("local-model"), OpenAICompatibleAdapter)
    with pytest.raises((ValueError, TypeError)):
        as_model_adapter("unknownprovider:model-x")
    with pytest.raises(TypeError):
        as_model_adapter(12345)  # type: ignore[arg-type]

    # Sync/async structured calls on DeterministicTestModel + context usage/fork
    dtm = DeterministicTestModel(model_id="dtm-text")
    assert (
        len(dtm.generate_structured("test ALPHA beat", CalibratedViewSet).output.views)
        > 0
    )
    assert (
        len(
            asyncio.run(
                dtm.agenerate_structured("test ALPHA beat", CalibratedViewSet)
            ).output.views
        )
        > 0
    )
    with AgentRunContext() as run_ctx:
        run_ctx.record_usage(input_tokens=5, output_tokens=5, cost_usd=0.001)
        assert run_ctx.usage_snapshot()["requests"] == 1
        child = run_ctx.fork()
        assert child.usage_snapshot()["requests"] == 0
        run_ctx.reset_usage()
        assert run_ctx.usage_snapshot()["requests"] == 0

    # ModelFallbackRouter all fail -> raises last ProviderError
    b1 = DeterministicTestModel(model_id="b1", fail_with=FallbackReason.TIMEOUT)
    b2 = DeterministicTestModel(model_id="b2", fail_with=FallbackReason.RATE_LIMITED)
    router = ModelFallbackRouter([b1, b2])
    with pytest.raises(ProviderError):
        router.generate_structured("hi", CalibratedViewSet)
    assert "ModelFallbackRouter" in repr(router) or len(router.adapters) == 2
