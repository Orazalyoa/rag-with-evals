"""BM25 Okapi, written out rather than imported.

The lexical leg of the hybrid retriever. Keeping it in-repo means the scoring
is inspectable in tests and there is no dependency whose default ``k1``/``b``
could silently change a published number.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from ragevals.index import Hit

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, keeping things like ``fw-104`` and ``99.95``."""
    return TOKEN_RE.findall(text.lower())


class BM25:
    """Classic BM25 Okapi over a fixed document set."""

    def __init__(self, corpus: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs = [tokenize(doc) for doc in corpus]
        self._lengths = [len(doc) for doc in self._docs]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self._docs else 0.0
        self._term_frequencies = [Counter(doc) for doc in self._docs]

        document_frequency: Counter[str] = Counter()
        for doc in self._docs:
            document_frequency.update(set(doc))

        n = len(self._docs)
        self._idf = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def __len__(self) -> int:
        return len(self._docs)

    def scores(self, query: str) -> list[float]:
        """BM25 score of every document against ``query``."""
        terms = tokenize(query)
        out = [0.0] * len(self._docs)
        for index, frequencies in enumerate(self._term_frequencies):
            length = self._lengths[index]
            denominator_length = self.k1 * (
                1 - self.b + self.b * (length / self._avg_length if self._avg_length else 0.0)
            )
            total = 0.0
            for term in terms:
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                total += self._idf.get(term, 0.0) * (
                    frequency * (self.k1 + 1) / (frequency + denominator_length)
                )
            out[index] = total
        return out

    def search(self, query: str, k: int) -> list[Hit]:
        scored = self.scores(query)
        order = sorted(range(len(scored)), key=lambda i: (-scored[i], i))
        return [Hit(chunk_index=i, score=scored[i]) for i in order[:k]]
