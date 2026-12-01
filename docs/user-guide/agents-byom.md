# Bring Your Own Model (BYOM)

`pyalloq-agents` separates financial orchestration from model vendor lock-in through the `BaseModelAdapter` protocol and automatic coercion via `as_model_adapter(model)`.

## Supported Model Inputs

Any of the following inputs can be passed anywhere a `ModelLike` parameter is accepted (e.g., `LLMBlackLittermanViews`, `BoundedDebateGraph`, `HeterogeneousSensibleScreener`):

=== "Zero-SDK Presets (`httpx`)"

    Requires no vendor SDKs beyond the core `httpx` dependency:

    ```python
    from pyalloq_agents import (
        OpenAICompatibleAdapter,
        openrouter_adapter,
    )
    from pyalloq_agents.models import (
        lmstudio_adapter,
        ollama_adapter,
        vllm_adapter,
    )

    or_model = openrouter_adapter("anthropic/claude-3.5-sonnet")
    local_ollama = ollama_adapter("llama3.1:8b")
    local_vllm = vllm_adapter("Qwen/Qwen2.5-72B-Instruct")
    local_lms = lmstudio_adapter("local-model")
    ```

=== "Provider Shorthand Strings"

    Prefix strings are coerced automatically via `as_model_adapter`:

    ```python
    from pyalloq_agents import as_model_adapter

    m1 = as_model_adapter("openrouter:meta-llama/llama-3.1-70b-instruct")
    m2 = as_model_adapter("openai:gpt-4o-mini")
    m3 = as_model_adapter("gemini:gemini-2.5-flash")
    m4 = as_model_adapter("mistral:mistral-large-latest")
    m5 = as_model_adapter("ollama:llama3.1:8b")
    m6 = as_model_adapter("vllm:Qwen/Qwen2.5-32B")
    m7 = as_model_adapter("lmstudio:local-model")
    ```

=== "Native Vendor & Framework Clients"

    Pass an existing client instance (or `(client, model_id)` tuple) from optional extras:

    - **OpenAI**: `as_model_adapter((openai_client, "gpt-4o-mini"))` (`pip install 'pyalloq-agents[openai]'`)
    - **Google GenAI**: `as_model_adapter((genai_client, "gemini-2.5-flash"))` (`pip install 'pyalloq-agents[gemini]'`)
    - **Mistral**: `as_model_adapter((mistral_client, "mistral-large-latest"))` (`pip install 'pyalloq-agents[mistral]'`)
    - **LangChain**: `as_model_adapter(chat_model)` (`pip install 'pyalloq-agents[langchain]'`)
    - **Pydantic AI**: `as_model_adapter(pydantic_ai_model)` (`pip install 'pyalloq-agents[pydantic-ai]'`)

=== "Custom Python Callables & Test Doubles"

    Wrap any sync or async function returning a Pydantic model, dict, or JSON string, or use offline test doubles:

    ```python
    from pyalloq_agents import DeterministicTestModel, as_model_adapter
    from pyalloq_agents.models import ScriptedModel

    fn_adapter = as_model_adapter(lambda prompt, schema: {"views": []})
    test_adapter = DeterministicTestModel(model_id="synth-llama", model_family="llama")
    ```

## Three-Tier Structured Decoding & Repair

For OpenAI-compatible HTTP endpoints, `run_three_tier_sync` and `arun_three_tier` negotiate strict Pydantic V2 schemas cleanly across model endpoints:

1. **`native_schema`**: Uses strict JSON Schema response format (`to_provider_json_schema`, dereferenced without `$ref`/`$defs`).
2. **`json_object`**: Permanently downgrades on HTTP `400` schema rejection in the process-wide downgrade registry without re-failing future calls. Transient `429` / `503` / timeout errors **do not** trigger decoding-tier downgrade and instead retry with bounded exponential backoff or fail over cleanly.
3. **`text_extract`**: Extracts balanced JSON objects from markdown-wrapped responses with `repair_retries` bounded validation repair.

Truncated generations (`finish_reason="length"` or malformed trailing tokens) are classified immediately as `SchemaValidationError(..., reason=FallbackReason.TRUNCATED_OUTPUT)`.

## Heterogeneous Fallback Routing

Use `ModelFallbackRouter` when coordinating primary and backup providers, and pass heterogeneous model families (`llama`, `qwen`, `gpt`, `claude`, `gemini`, `mistral`) to committees (`BoundedDebateGraph`, multi-model `LLMBlackLittermanViews`) to prevent shared single-family sycophancy collapse:

```python
from pyalloq_agents import ModelFallbackRouter
from pyalloq_agents.models import assert_heterogeneous_families

router = ModelFallbackRouter([
    "openrouter:anthropic/claude-3.5-sonnet",
    "openrouter:meta-llama/llama-3.1-70b-instruct",
    "ollama:llama3.1:8b",
])
assert_heterogeneous_families(router.adapters, context="committee")
```

## Budget & Safety Controls

- **Hard Budgets (`UsageLimits`)**: Enforce `max_requests`, `max_input_tokens`, `max_output_tokens`, `max_total_tokens`, and `max_cost_usd` before every request inside `AgentRunContext`. Exceeding any threshold raises `UsageLimitExceededError`.
- **Circuit Breaker (`CircuitBreakerConfig`)**: Opens after consecutive transport/server failures (`CircuitOpenError`) to prevent retry storms.
- **Secret Hygiene**: API keys are wrapped in `pydantic.SecretStr`, redacted from `repr()`, and stripped during `__getstate__` pickling across multiprocessing workers.
- **Fail-Safe Default (`FallbackPolicy(strict=False)`)**: Quantitative priors (CAPM prior, Ledoit-Wolf shrinkage covariance, `InverseVolSafeAllocator`, or Markov prior with \(\eta=0\)) keep pipelines running when an upstream LLM fails unless `strict=True` is set.
