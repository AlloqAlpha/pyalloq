"""Falsification controls and leave-one-agent-out ablators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from pyalloq_agents.pit.documents import DocumentCorpus, TextDocument

if TYPE_CHECKING:
    from pyalloq_agents.committees.debate import SpecialistSpec


class NoNewsCorpus:
    """Produces an empty :class:`DocumentCorpus` for ``rta-bench-1`` No-News controls."""

    @staticmethod
    def build() -> DocumentCorpus:
        """Return an empty causal corpus."""
        return DocumentCorpus()


class ShuffledNewsCorpus:
    """Permutes document text/tickers across timestamps to break causal news alignment."""

    @staticmethod
    def build(corpus: DocumentCorpus, *, seed: int = 42) -> DocumentCorpus:
        """Return a shuffled copy preserving timestamps and document count."""
        docs = list(corpus.documents)
        if len(docs) <= 1:
            return DocumentCorpus(docs)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(docs))
        shuffled = [
            TextDocument(
                doc_id=f"{docs[i].doc_id}_SHUF",
                published_at=docs[i].published_at,
                source=docs[int(perm[i])].source,
                title=docs[int(perm[i])].title,
                body=docs[int(perm[i])].body,
                tickers=docs[int(perm[i])].tickers,
                metadata=dict(docs[int(perm[i])].metadata),
            )
            for i in range(len(docs))
        ]
        return DocumentCorpus(shuffled)


class LeaveOneOutAblator:
    """Generates leave-one-agent-out specialist subsets (Miyazaki et al., 2026)."""

    @staticmethod
    def generate_ablations(
        specialists: Sequence[SpecialistSpec],
    ) -> list[tuple[str, list[SpecialistSpec]]]:
        """Return ``[(dropped_role, remaining_specs), ...]`` requiring >= 2 remaining."""
        specs = list(specialists)
        if len(specs) <= 2:
            return []
        return [
            (specs[i].role, [s for j, s in enumerate(specs) if j != i])
            for i in range(len(specs))
        ]


__all__ = ["LeaveOneOutAblator", "NoNewsCorpus", "ShuffledNewsCorpus"]
