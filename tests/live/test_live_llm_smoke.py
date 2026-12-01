"""Opt-in live LLM API smoke tests (skipped unless provider env keys are set)."""

from __future__ import annotations

import os

import pytest
from pyalloq_agents.models import as_model_adapter
from pyalloq_agents.schemas.views import AssetView, CalibratedViewSet

pytestmark = [pytest.mark.live_llm, pytest.mark.network]


@pytest.mark.parametrize(
    ("env_var", "spec"),
    [
        ("OPENROUTER_API_KEY", "openrouter:openai/gpt-4o-mini"),
        ("OPENAI_API_KEY", "openai:gpt-4o-mini"),
        ("GEMINI_API_KEY", "gemini:gemini-2.5-flash"),
        ("MISTRAL_API_KEY", "mistral:mistral-small-latest"),
    ],
)
def test_live_provider_structured_smoke(env_var: str, spec: str) -> None:
    if not os.environ.get(env_var):
        pytest.skip(f"{env_var} not configured.")
    adapter = as_model_adapter(spec)
    resp = adapter.generate_structured(
        "Emit one positive calibrated return view for AAPL.",
        CalibratedViewSet,
        max_tokens=150,
    )
    assert isinstance(resp.output, CalibratedViewSet)
    assert all(isinstance(v, AssetView) for v in resp.output.views)
    adapter.close()
