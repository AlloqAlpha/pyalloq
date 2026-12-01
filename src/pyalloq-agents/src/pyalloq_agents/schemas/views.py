"""Pydantic V2 schemas for calibrated return views and listwise ordinal rankings."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _ensure_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Numeric value must be finite (no NaN or Inf).")
    return float(value)


class AssetView(BaseModel):
    """Single-asset expected annualized return view and verbal confidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: str = Field(..., min_length=1, max_length=32)
    expected_return: float = Field(..., ge=-1.0, le=2.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    citation_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=500)

    @field_validator("expected_return", "confidence")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        return _ensure_finite(v)


class CalibratedViewSet(BaseModel):
    """Batch of asset views emitted by an LLM translator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    views: list[AssetView] = Field(default_factory=list)
    abstain: bool = False
    summary: str = Field(default="", max_length=500)


class OrdinalRanking(BaseModel):
    """Listwise ordinal ranking of assets from best to worst expected performance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ranked_tickers: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    citation_ids: list[str] = Field(default_factory=list)
    abstain: bool = False
    rationale: str = Field(default="", max_length=500)

    @field_validator("confidence")
    @classmethod
    def _check_conf(cls, v: float) -> float:
        return _ensure_finite(v)

    @field_validator("ranked_tickers")
    @classmethod
    def _check_unique_tickers(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for t in v:
            clean = t.strip()
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
        return out


__all__ = ["AssetView", "CalibratedViewSet", "OrdinalRanking"]
