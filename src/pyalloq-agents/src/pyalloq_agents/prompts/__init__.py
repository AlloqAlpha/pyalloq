"""Versioned prompt templates and registry."""

from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import (
    BL_ASSET_VIEW,
    BL_UNIVERSE_VIEWS,
    CONTEST_JUDGE,
    DEBATE_ANALYST,
    DEBATE_CONTRADICTION_RETENTION,
    DEBATE_CRITIQUE,
    IPS_CONSTRAINT_PATCH,
    NEWS_GRAPH_EDGES,
    ORDINAL_RANKING,
    REGIME_EVIDENCE,
    RETRIEVAL_META,
    UNIVERSE_SCREEN,
)

__all__ = [
    "BL_ASSET_VIEW",
    "BL_UNIVERSE_VIEWS",
    "CONTEST_JUDGE",
    "DEBATE_ANALYST",
    "DEBATE_CONTRADICTION_RETENTION",
    "DEBATE_CRITIQUE",
    "IPS_CONSTRAINT_PATCH",
    "NEWS_GRAPH_EDGES",
    "ORDINAL_RANKING",
    "REGIME_EVIDENCE",
    "RETRIEVAL_META",
    "UNIVERSE_SCREEN",
    "PromptTemplate",
]
