"""Pydantic V2 schemas for anti-sycophancy multi-agent debate."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AssetDistribution(BaseModel):
    """Categorical directional probability distribution over {bearish, neutral, bullish}."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: str = Field(..., min_length=1, max_length=32)
    bearish: float = Field(..., ge=0.0, le=1.0)
    neutral: float = Field(..., ge=0.0, le=1.0)
    bullish: float = Field(..., ge=0.0, le=1.0)
    expected_return: float = Field(default=0.0, ge=-1.0, le=2.0)

    @field_validator("bearish", "neutral", "bullish", "expected_return")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Distribution probability and return must be finite.")
        return float(v)

    @model_validator(mode="after")
    def _normalize_or_validate_simplex(self) -> AssetDistribution:
        total = self.bearish + self.neutral + self.bullish
        if total <= 1e-6:
            raise ValueError("bearish + neutral + bullish must be positive.")
        if abs(total - 1.0) > 0.05:
            raise ValueError(
                f"bearish + neutral + bullish must sum near 1.0 (got {total:.4f})."
            )
        return self

    def normalized_probs(self) -> tuple[float, float, float]:
        """Return exact simplex-normalized ``(bearish, neutral, bullish)`` tuple."""
        total = self.bearish + self.neutral + self.bullish
        return (self.bearish / total, self.neutral / total, self.bullish / total)


class AnalystProposal(BaseModel):
    """Structured proposal emitted by one specialist agent during debate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = Field(..., min_length=1, max_length=64)
    distributions: list[AssetDistribution] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    abstain: bool = False
    citation_ids: list[str] = Field(default_factory=list)
    contradictory_evidence: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=600)

    @field_validator("confidence")
    @classmethod
    def _check_conf(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("confidence must be finite.")
        return float(v)


class CRITDiagnostic(BaseModel):
    """Optional diagnostic four-pillar CRIT reasoning score (audit only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_clarity: float = Field(..., ge=0.0, le=1.0)
    evidence_grounding: float = Field(..., ge=0.0, le=1.0)
    counterargument_coverage: float = Field(..., ge=0.0, le=1.0)
    logical_coherence: float = Field(..., ge=0.0, le=1.0)

    @property
    def mean_score(self) -> float:
        return (
            self.claim_clarity
            + self.evidence_grounding
            + self.counterargument_coverage
            + self.logical_coherence
        ) / 4.0


class DebateRoundSummary(BaseModel):
    """Deterministic audit summary for one debate round."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    round_index: int = Field(..., ge=0)
    jsd_value: float = Field(..., ge=0.0)
    initial_jsd: float = Field(..., ge=0.0)
    sycophancy_triggered: bool = False
    action_taken: str = "accepted"
    proposals: list[AnalystProposal] = Field(default_factory=list)


__all__ = [
    "AnalystProposal",
    "AssetDistribution",
    "CRITDiagnostic",
    "DebateRoundSummary",
]
