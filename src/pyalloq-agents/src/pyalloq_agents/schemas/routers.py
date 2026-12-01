"""Pydantic V2 schemas for contest judge and empirically clamped retrieval routing."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ContestJudgeScores(BaseModel):
    """Blinded 1-5 rubric scores emitted by an optional ContestTrade judge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expert_scores: list[float] = Field(..., min_length=1)
    abstain: bool = False
    rationale: str = Field(default="", max_length=400)

    @field_validator("expert_scores")
    @classmethod
    def _check_bounds(cls, vals: list[float]) -> list[float]:
        out: list[float] = []
        for v in vals:
            if not math.isfinite(v) or v < 1.0 or v > 5.0:
                raise ValueError("Contest judge scores must be finite in [1.0, 5.0].")
            out.append(float(v))
        return out


class RetrievalExpertScores(BaseModel):
    """Empirically bounded expected-utility scores for retrieved historical episodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expert_utilities: list[float] = Field(..., min_length=1)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    abstain: bool = False
    rationale: str = Field(default="", max_length=400)

    @field_validator("expert_utilities", "confidence")
    @classmethod
    def _check_finite(cls, val: list[float] | float) -> list[float] | float:
        if isinstance(val, list):
            for v in val:
                if not math.isfinite(v):
                    raise ValueError("Expert utility scores must be finite.")
            return [float(v) for v in val]
        if not math.isfinite(val):
            raise ValueError("Confidence must be finite.")
        return float(val)


__all__ = ["ContestJudgeScores", "RetrievalExpertScores"]
