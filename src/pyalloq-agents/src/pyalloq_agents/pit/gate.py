"""Point-in-time context gate and frozen immutable snapshot hashing."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
from pyalloq_core.data import MarketData

from pyalloq_agents.config import DecisionClock
from pyalloq_agents.errors import LeakageViolationError
from pyalloq_agents.evaluation.sanitizer import (
    CatalystCorroborator,
    PromptInjectionSanitizer,
)
from pyalloq_agents.pit.documents import AgentMarketData, DocumentCorpus, TextDocument
from pyalloq_agents.pit.features import FeatureSummaryBuilder


@dataclass(frozen=True, slots=True)
class FrozenSnapshot:
    """Immutable, SHA-256-hashed point-in-time state passed to agent prompts."""

    decision_time_utc: dt.datetime
    assets: tuple[str, ...]
    active_mask: dict[str, bool]
    documents: tuple[TextDocument, ...]
    framed_documents: str
    corroborated_tickers: dict[str, bool]
    injection_flags: tuple[str, ...]
    feature_summary: dict[str, dict[str, Any]]
    snapshot_hash: str

    @property
    def active_assets(self) -> tuple[str, ...]:
        """Return only non-delisted / active assets at ``decision_time_utc``."""
        return tuple(t for t in self.assets if self.active_mask.get(t, True))

    @property
    def document_ids(self) -> frozenset[str]:
        """Return valid visible document IDs for strict citation checking."""
        return frozenset(d.doc_id for d in self.documents)

    def to_prompt_context(self, *, subset_assets: Sequence[str] | None = None) -> str:
        """Render deterministic JSON + framed untrusted documents for LLM prompts."""
        target = (
            list(subset_assets)
            if subset_assets is not None
            else list(self.active_assets)
        )
        summary_slice = {t: self.feature_summary.get(t, {}) for t in target}
        header = json.dumps(
            {
                "decision_time_utc": self.decision_time_utc.isoformat(),
                "snapshot_hash": self.snapshot_hash[:16],
                "assets": target,
                "corroborated_tickers": {
                    t: self.corroborated_tickers.get(t, False) for t in target
                },
                "quantitative_features": summary_slice,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        if not self.framed_documents:
            return f"SNAPSHOT_CONTEXT:\n{header}\n\nDOCUMENTS:\n(none)"
        return f"SNAPSHOT_CONTEXT:\n{header}\n\nDOCUMENTS:\n{self.framed_documents}"


class PiTContextGate:
    """Enforces strict publication-time causality and builds :class:`FrozenSnapshot`s."""

    def __init__(
        self,
        corpus: DocumentCorpus | Sequence[TextDocument] | None = None,
        *,
        clock: DecisionClock | None = None,
        lookback_days: int = 30,
        max_documents: int = 40,
        min_corroborating_sources: int = 2,
        strict_causality: bool = False,
        feature_builder: FeatureSummaryBuilder | None = None,
    ) -> None:
        if isinstance(corpus, DocumentCorpus):
            self.corpus = corpus
        elif corpus is not None:
            self.corpus = DocumentCorpus(corpus)
        else:
            self.corpus = DocumentCorpus()
        self._has_explicit_corpus: bool = corpus is not None
        self.clock = clock or DecisionClock()
        self.lookback_days = max(1, int(lookback_days))
        self.max_documents = max(1, int(max_documents))
        self.strict_causality = bool(strict_causality)
        self.sanitizer = PromptInjectionSanitizer()
        self.corroborator = CatalystCorroborator(
            min_independent_sources=min_corroborating_sources
        )
        self.feature_builder = feature_builder or FeatureSummaryBuilder()

    def _resolve_decision_time(
        self,
        data: MarketData,
        decision_time: pd.Timestamp | dt.datetime | str | None,
    ) -> dt.datetime:
        if decision_time is not None:
            return self.clock.resolve_decision_time(decision_time)
        if not data.prices.empty:
            last_idx = data.prices.index[-1]
            if isinstance(last_idx, (pd.Timestamp, dt.datetime)):
                return self.clock.resolve_decision_time(last_idx)
        return dt.datetime.now(dt.UTC)

    def freeze(
        self,
        data: MarketData,
        *,
        documents: Sequence[TextDocument] | DocumentCorpus | None = None,
        decision_time: pd.Timestamp | dt.datetime | str | None = None,
        strict: bool | None = None,
    ) -> FrozenSnapshot:
        """Freeze market features and causally visible documents into a snapshot."""
        dec_utc = self._resolve_decision_time(data, decision_time)
        assets = tuple(str(a) for a in data.prices.columns)
        strict_mode = self.strict_causality if strict is None else bool(strict)

        if documents is not None:
            if strict_mode:
                raw_docs = list(documents)
                leaked = [
                    d.doc_id
                    for d in raw_docs
                    if not self.clock.is_visible(d.published_at, dec_utc)
                ]
                if leaked:
                    raise LeakageViolationError(
                        f"Future documents detected past {dec_utc.isoformat()}: {leaked[:5]}",
                        component="pit_gate",
                    )
            source_corpus = (
                documents
                if isinstance(documents, DocumentCorpus)
                else DocumentCorpus(documents)
            )
        elif self._has_explicit_corpus:
            source_corpus = self.corpus
        elif isinstance(data, AgentMarketData) and len(data.corpus) > 0:
            source_corpus = data.corpus
        else:
            source_corpus = self.corpus

        visible_corpus = source_corpus.filter_before(
            dec_utc,
            clock=self.clock,
            lookback_days=self.lookback_days,
            tickers=set(assets) if assets else None,
        )
        visible_docs = visible_corpus.documents[-self.max_documents :]

        active_mask, feat_summary = self.feature_builder.build(data)
        framed_docs, inj_flags = self.sanitizer.frame_documents(visible_docs)
        corroborated = self.corroborator.analyze(visible_docs)

        hash_payload = json.dumps(
            {
                "decision_time_utc": dec_utc.isoformat(),
                "assets": list(assets),
                "active_mask": active_mask,
                "doc_hashes": [d.content_hash for d in visible_docs],
                "feature_summary": feat_summary,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        snap_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()

        return FrozenSnapshot(
            decision_time_utc=dec_utc,
            assets=assets,
            active_mask=active_mask,
            documents=visible_docs,
            framed_documents=framed_docs,
            corroborated_tickers=corroborated,
            injection_flags=inj_flags,
            feature_summary=feat_summary,
            snapshot_hash=snap_hash,
        )


__all__ = ["FrozenSnapshot", "PiTContextGate"]
