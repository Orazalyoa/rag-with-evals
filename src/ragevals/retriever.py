"""First-stage retrieval: dense, lexical, or both fused.

Dense retrieval finds paraphrases but drifts on rare literal tokens
(``FW-104``, ``99.95``). BM25 nails those and misses paraphrases. Reciprocal
rank fusion combines the two orderings without needing the two score scales to
be comparable, which is why it is the default here.
"""

from __future__ import annotations

from collections.abc import Sequence

from ragevals.bm25 import BM25
from ragevals.chunking import Chunk
from ragevals.embeddings import Embedder
from ragevals.index import Hit, VectorIndex


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hit]], k: int, rrf_k: int = 60) -> list[Hit]:
    """Fuse several ranked lists into one.

    Each list contributes ``1 / (rrf_k + rank)`` to a chunk's fused score, so a
    chunk ranked 2nd by both legs beats one ranked 1st by a single leg and
    absent from the other.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.chunk_index] = fused.get(hit.chunk_index, 0.0) + 1.0 / (rrf_k + rank)
    order = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return [Hit(chunk_index=index, score=score) for index, score in order[:k]]


class Retriever:
    """Holds the chunks and both retrieval legs."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        mode: str = "hybrid",
        rrf_k: int = 60,
    ) -> None:
        if mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(f"unknown retriever mode: {mode!r}")
        self.chunks = chunks
        self.mode = mode
        self.rrf_k = rrf_k
        self.embedder = embedder

        # The heading is prepended before embedding: it is short, high signal,
        # and it lets a chunk match a question that only names its topic.
        texts = [f"{chunk.section}. {chunk.text}" for chunk in chunks]

        self._bm25 = BM25(texts) if mode in {"bm25", "hybrid"} else None
        if mode in {"dense", "hybrid"}:
            embedder.fit(texts)
            self._index = VectorIndex(embedder.encode(texts))
        else:
            self._index = None

    def retrieve(self, query: str, k: int) -> list[Hit]:
        """Return up to ``k`` candidate chunks for ``query``."""
        if self.mode == "bm25":
            assert self._bm25 is not None
            return self._bm25.search(query, k)

        if self.mode == "dense":
            assert self._index is not None
            return self._index.search(self.embedder.encode([query]), k)

        assert self._bm25 is not None and self._index is not None
        # Each leg is given a deeper list than we need so fusion has room to
        # promote a chunk that only one leg ranked well.
        depth = max(k, 2 * k)
        dense = self._index.search(self.embedder.encode([query]), depth)
        lexical = self._bm25.search(query, depth)
        return reciprocal_rank_fusion([dense, lexical], k=k, rrf_k=self.rrf_k)
