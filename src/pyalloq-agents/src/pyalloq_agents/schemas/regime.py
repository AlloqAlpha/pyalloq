"""Pydantic V2 schema for LLM-inferred regime evidence."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RegimeEvidence(BaseModel):
    """Categorical regime likelihood vector emitted by an LLM regime assessor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    regime_probs: list[float] = Field(..., min_length=2, max_length=8)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    abstain: bool = False
    citation_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=500)

    @field_validator("confidence")
    @classmethod
    def _check_conf(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("confidence must be finite.")
        return float(v)

    @field_validator("regime_probs")
    @classmethod
    def _check_probs_finite(cls, vals: list[float]) -> list[float]:
        out: list[float] = []
        for p in vals:
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                raise ValueError("All regime probabilities must be finite in [0, 1].")
            out.append(float(p))
        return out

    @model_validator(mode="after")
    def _check_simplex(self) -> RegimeEvidence:
        total = sum(self.regime_probs)
        if total <= 1e-6 or abs(total - 1.0) > 0.05:
            raise ValueError(f"regime_probs must sum near 1.0 (got {total:.4f}).")
        return self

    def normalized_probs(self) -> list[float]:
        """Return exact simplex-normalized regime probability list."""
        total = sum(self.regime_probs)
        return [p / total for p in self.regime_probs]


__all__ = ["RegimeEvidence"]
