"""Second-stage reranking.

The first stage optimises recall over a wide candidate list; the reranker
optimises precision at the very top of it, where the answer step can only
afford to look. Two implementations:

``LexicalReranker``
    Dependency-free. Scores each candidate on term coverage, exact phrase
    containment and heading match. Cheap, deterministic, and enough to fix the
    common first-stage failure where the right section is in the candidate list
    but ranked 6th.

``CrossEncoderReranker``
    A real cross-encoder (``ms-marco-MiniLM-L-6-v2``) that reads the query and
    the chunk together. Stronger, needs the ``minilm`` extra.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ragevals.bm25 import tokenize
from ragevals.chunking import Chunk
from ragevals.index import Hit

# Terms this common carry no signal for coverage scoring.
STOPWORDS = frozenset(
    """a an and are as at be been but by can could do does for from had has have how i
    if in into is it its may must my no not of on or our shall should so than that the
    their them then there these they this to up was we were what when where which who
    will with would you your""".split()
)


def content_terms(text: str) -> list[str]:
    return [term for term in tokenize(text) if term not in STOPWORDS]


class Reranker(ABC):
    """Reorders a candidate list."""

    @abstractmethod
    def rerank(
        self, query: str, candidates: Sequence[Hit], chunks: Sequence[Chunk]
    ) -> list[Hit]: ...


class NoopReranker(Reranker):
    """Keeps the first-stage order. The baseline every number is measured against."""

    def rerank(self, query: str, candidates: Sequence[Hit], chunks: Sequence[Chunk]) -> list[Hit]:
        return list(candidates)


class LexicalReranker(Reranker):
    """Feature-based reranking over the candidate set only.

    The first-stage rank is kept as a prior rather than discarded. That detail
    matters: an earlier version of this class scored candidates on features
    alone and *lost* 8 points of recall@1, because a chunk that happens to
    repeat three question words can outscore the chunk the retriever was
    confident about. Blending keeps the retriever's opinion and lets the
    features break ties and rescue a gold chunk ranked 6th.
    """

    def __init__(
        self,
        heading_bonus: float = 0.40,
        prior_weight: float = 0.20,
        prior_k: int = 10,
    ) -> None:
        self.heading_bonus = heading_bonus
        self.prior_weight = prior_weight
        self.prior_k = prior_k

    def feature_score(self, query: str, chunk: Chunk) -> float:
        """Query-chunk match score in [0, 1], ignoring the first stage."""
        query_terms = content_terms(query)
        if not query_terms:
            return 0.0
        unique_terms = set(query_terms)
        chunk_terms = set(tokenize(chunk.text))
        heading_terms = set(tokenize(chunk.section))

        # 1. How much of the question does this chunk actually contain?
        coverage = len(unique_terms & chunk_terms) / len(unique_terms)

        # 2. Rare terms matter more than common ones. A long token or one
        #    containing a digit is usually the discriminating term in a support
        #    corpus ("fw-104", "99.95", "argon2id").
        specific = {t for t in unique_terms if len(t) > 7 or any(c.isdigit() for c in t)}
        specific_hit = (len(specific & chunk_terms) / len(specific)) if specific else coverage

        # 3. A contiguous phrase match is strong evidence.
        lowered = chunk.text.lower()
        bigrams = [f"{a} {b}" for a, b in zip(query_terms, query_terms[1:], strict=False)]
        phrase = sum(1 for bigram in bigrams if bigram in lowered)
        phrase_score = phrase / len(bigrams) if bigrams else 0.0

        # 4. The section heading is a human-written summary of the chunk.
        heading = len(unique_terms & heading_terms) / len(unique_terms)

        raw = (
            0.45 * coverage
            + 0.25 * specific_hit
            + 0.15 * phrase_score
            + self.heading_bonus * heading
        )
        return raw / (0.85 + self.heading_bonus)

    def rerank(self, query: str, candidates: Sequence[Hit], chunks: Sequence[Chunk]) -> list[Hit]:
        scored: list[Hit] = []
        for rank, hit in enumerate(candidates, start=1):
            prior = self.prior_k / (self.prior_k + rank - 1)
            features = self.feature_score(query, chunks[hit.chunk_index])
            score = self.prior_weight * prior + (1.0 - self.prior_weight) * features
            scored.append(Hit(chunk_index=hit.chunk_index, score=score))
        return sorted(scored, key=lambda hit: -hit.score)


class CrossEncoderReranker(Reranker):
    """Query-chunk cross-attention scoring. Requires the ``minilm`` extra."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                'the cross-encoder reranker needs sentence-transformers: pip install -e ".[minilm]"'
            ) from exc
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: Sequence[Hit], chunks: Sequence[Chunk]) -> list[Hit]:
        if not candidates:
            return []
        pairs = [
            (query, f"{chunks[hit.chunk_index].section}. {chunks[hit.chunk_index].text}")
            for hit in candidates
        ]
        scores = self._model.predict(pairs)
        scored = [
            Hit(chunk_index=hit.chunk_index, score=float(score))
            for hit, score in zip(candidates, scores, strict=True)
        ]
        return sorted(scored, key=lambda hit: -hit.score)


def build_reranker(
    name: str,
    heading_bonus: float,
    cross_encoder_model: str,
    prior_weight: float = 0.20,
) -> Reranker:
    if name == "none":
        return NoopReranker()
    if name == "lexical":
        return LexicalReranker(heading_bonus=heading_bonus, prior_weight=prior_weight)
    if name == "cross-encoder":
        return CrossEncoderReranker(model_name=cross_encoder_model)
    raise ValueError(f"unknown reranker: {name!r}")
