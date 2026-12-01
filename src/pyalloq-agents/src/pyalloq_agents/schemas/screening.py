"""Pydantic V2 schema for upstream universe screening decisions."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScreeningDecision(BaseModel):
    """Sparse ticker subset selected by a screening agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_tickers: list[str] = Field(default_factory=list)
    excluded_tickers: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    abstain: bool = False
    rationale: str = Field(default="", max_length=500)

    @field_validator("selected_tickers", "excluded_tickers")
    @classmethod
    def _dedup(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for t in v:
            clean = t.strip()
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
        return out


__all__ = ["ScreeningDecision"]
