"""A small dense vector index.

Exact cosine search over a few hundred chunks is a single matrix product, so
there is no reason to pull in FAISS here. The interface is deliberately the one
an ANN library would expose, so swapping it later touches this file only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk with the score that retrieved it."""

    chunk_index: int
    score: float


class VectorIndex:
    """Exact inner-product search over L2-normalised vectors."""

    def __init__(self, vectors: np.ndarray) -> None:
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        self._vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def __len__(self) -> int:
        return int(self._vectors.shape[0])

    @property
    def dim(self) -> int:
        return int(self._vectors.shape[1])

    def search(self, query: np.ndarray, k: int) -> list[Hit]:
        """Return the ``k`` closest vectors, best first."""
        if query.ndim == 2:
            if query.shape[0] != 1:
                raise ValueError("search takes a single query vector")
            query = query[0]
        if query.shape[0] != self.dim:
            raise ValueError(f"query has dimension {query.shape[0]}, index has {self.dim}")
        k = max(1, min(k, len(self)))
        scores = self._vectors @ query.astype(np.float32)
        # argpartition finds the top-k without sorting the whole array, then we
        # sort only that slice.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [Hit(chunk_index=int(i), score=float(scores[i])) for i in top]
