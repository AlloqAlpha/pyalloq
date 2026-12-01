"""Tests for Pydantic V2 schemas, JSON-schema linting, and IPS validator."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pyalloq_agents.evolution.schemas import (
    CodeCandidateProposal,
    EvolutionReflection,
)
from pyalloq_agents.schemas import (
    AnalystProposal,
    AssetDistribution,
    AssetView,
    CalibratedViewSet,
    CompanyRelationEdge,
    CompanyRelationGraph,
    ContestJudgeScores,
    CRITDiagnostic,
    DebateRoundSummary,
    IPSComputabilityValidator,
    IPSConstraintPatch,
    IPSConstraintSchema,
    OrdinalRanking,
    RegimeEvidence,
    RetrievalExpertScores,
    ScreeningDecision,
    assert_provider_safe_schema,
    schema_hash,
)
from pyalloq_agents.schemas.lint import to_provider_json_schema
from pydantic import BaseModel, ValidationError

ALL_OUTPUT_SCHEMAS = [
    AssetView,
    CalibratedViewSet,
    OrdinalRanking,
    ScreeningDecision,
    CompanyRelationEdge,
    CompanyRelationGraph,
    AssetDistribution,
    AnalystProposal,
    CRITDiagnostic,
    DebateRoundSummary,
    RegimeEvidence,
    IPSConstraintPatch,
    ContestJudgeScores,
    RetrievalExpertScores,
    CodeCandidateProposal,
    EvolutionReflection,
]


@pytest.mark.parametrize("schema_cls", ALL_OUTPUT_SCHEMAS)
def test_all_output_schemas_are_provider_safe(schema_cls: type) -> None:
    flat = assert_provider_safe_schema(schema_cls)
    assert flat["type"] == "object"
    assert len(schema_hash(schema_cls)) == 64


def test_schema_rejects_nan_inf_and_self_loops() -> None:
    with pytest.raises(ValidationError):
        AssetView(ticker="AAPL", expected_return=float("nan"))
    with pytest.raises(ValidationError):
        AssetView(ticker="AAPL", expected_return=float("inf"))
    with pytest.raises(ValidationError):
        AssetView(ticker="AAPL", expected_return=10.0)
    with pytest.raises(ValidationError):
        CompanyRelationEdge(source="AAPL", target="AAPL")
    with pytest.raises(ValidationError):
        AssetDistribution(ticker="AAPL", bearish=0.5, neutral=0.5, bullish=0.5)
    with pytest.raises(ValidationError):
        RegimeEvidence(regime_probs=[0.2, 0.2, 0.2])


def test_ordinal_ranking_and_screening_deduplicate() -> None:
    ord_r = OrdinalRanking(ranked_tickers=["AAPL", "MSFT", "AAPL", " "])
    assert ord_r.ranked_tickers == ["AAPL", "MSFT"]
    scr = ScreeningDecision(
        selected_tickers=["A", "B", "A"], excluded_tickers=["C", "C"]
    )
    assert scr.selected_tickers == ["A", "B"]
    assert scr.excluded_tickers == ["C"]


def test_ips_monotonic_tightening_only() -> None:
    base = IPSConstraintSchema(
        max_annual_volatility=0.25,
        max_asset_weight=0.35,
        min_cash_buffer=0.05,
        restricted_assets=("BAD",),
    )
    # Attempt to loosen max_vol to 0.90 and max_asset_weight to 0.95 -> ignored!
    patch = IPSConstraintPatch(
        max_annual_volatility=0.90,
        max_asset_weight=0.95,
        min_cash_buffer=0.01,
        restricted_assets=["WORSE"],
    )
    tightened = base.tighten_with(patch)
    assert tightened.max_annual_volatility == 0.25
    assert tightened.max_asset_weight == 0.35
    assert tightened.min_cash_buffer == 0.05
    assert tightened.restricted_assets == ("BAD", "WORSE")

    # Tightening downward works
    patch2 = IPSConstraintPatch(max_annual_volatility=0.18, min_cash_buffer=0.15)
    tight2 = base.tighten_with(patch2)
    assert tight2.max_annual_volatility == 0.18
    assert tight2.min_cash_buffer == 0.15


@given(
    w_raw=st.lists(
        st.floats(min_value=-1.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    )
)
@settings(max_examples=40)
def test_property_ips_validator_project_enforces_mandate(w_raw: list[float]) -> None:
    assets = ["A", "B", "C", "D"]
    cov = pd.DataFrame(0.02 * np.eye(4), index=assets, columns=assets)
    schema = IPSConstraintSchema(
        min_asset_weight=0.0,
        max_asset_weight=0.40,
        max_annual_volatility=0.20,
        min_cash_buffer=0.10,
        restricted_assets=("D",),
    )
    validator = IPSComputabilityValidator(schema)
    proj = validator.project(pd.Series(w_raw, index=assets), cov)
    res = validator.validate(proj, cov)
    assert math.isfinite(res.portfolio_volatility)
    assert proj["D"] == 0.0
    assert proj.max() <= 0.40 + 1e-6
    assert proj.min() >= -1e-6
    assert float(proj.sum()) <= 0.90 + 1e-6
    assert res.portfolio_volatility <= 0.20 + 1e-6


def test_ips_limits_turnover_and_schema_lint_strict() -> None:
    schema = IPSConstraintSchema(
        min_annual_volatility=0.05,
        max_annual_volatility=0.15,
        max_tracking_error=0.05,
        min_asset_weight=0.0,
        max_asset_weight=0.50,
        max_turnover=0.20,
        max_gross_leverage=1.0,
        min_cash_buffer=0.10,
        restricted_assets=("D",),
    )
    assets = ["A", "B", "C", "D"]
    cov = pd.DataFrame(0.04 * np.eye(4), index=assets, columns=assets)
    prev = pd.Series([0.30, 0.30, 0.30, 0.0], index=assets)
    bench = pd.Series([0.25, 0.25, 0.25, 0.25], index=assets)
    w_bad = pd.Series([0.80, -0.05, 0.15, 0.10], index=assets)
    validator = IPSComputabilityValidator(schema)
    res_bad = validator.validate(w_bad, cov, benchmark_weights=bench, prev_weights=prev)
    assert res_bad.is_valid is False
    assert len(res_bad.violations) >= 3

    proj = validator.project(w_bad, cov, prev_weights=prev)
    assert proj["D"] == 0.0
    assert float(proj.sum()) <= 0.90 + 1e-5

    # Provider JSON schema dereferencing + nullable flattening
    class NullableSchema(BaseModel):
        value: float | None = None
        items: list[AssetView]

    flat = to_provider_json_schema(NullableSchema, flatten_nullable=True)
    assert flat["type"] == "object"
    assert "$defs" not in flat
    assert assert_provider_safe_schema(NullableSchema)["additionalProperties"] is False
