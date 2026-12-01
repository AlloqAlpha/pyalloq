"""Pydantic V2 schemas for news-derived dynamic intercompany relationship graphs."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RelationType = Literal["supplier", "customer", "competitor", "shared_event"]


class CompanyRelationEdge(BaseModel):
    """Directed or undirected economic linkage between two tickers extracted from news."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(..., min_length=1, max_length=32)
    target: str = Field(..., min_length=1, max_length=32)
    relation_type: RelationType = "shared_event"
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    citation_ids: list[str] = Field(default_factory=list)

    @field_validator("strength", "confidence")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("strength/confidence must be finite.")
        return float(v)

    @model_validator(mode="after")
    def _no_self_loop(self) -> CompanyRelationEdge:
        if self.source == self.target:
            raise ValueError("Self-loop company relationship edges are disallowed.")
        return self


class CompanyRelationGraph(BaseModel):
    """Collection of intercompany edges extracted from a point-in-time news document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    edges: list[CompanyRelationEdge] = Field(default_factory=list)
    abstain: bool = False


__all__ = ["CompanyRelationEdge", "CompanyRelationGraph", "RelationType"]
