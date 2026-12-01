"""Text embedder port and zero-network scikit-learn hashing embedder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


@runtime_checkable
class TextEmbedder(Protocol):
    """Port for embedding episodic memories into normalized dense vectors."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return ``(len(texts), dim)`` L2-normalized float64 array."""
        ...


class HashingTfidfEmbedder:
    """Zero-network deterministic scikit-learn feature-hashing embedder."""

    def __init__(self, n_features: int = 256) -> None:
        self.n_features = max(16, int(n_features))
        self._vec = HashingVectorizer(
            n_features=self.n_features,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.n_features), dtype=np.float64)
        mat = self._vec.transform(list(texts)).toarray().astype(np.float64)
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        return np.asarray(mat / norms, dtype=np.float64)


__all__ = ["HashingTfidfEmbedder", "TextEmbedder"]
