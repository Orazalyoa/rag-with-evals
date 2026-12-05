"""Embedding backends.

Two are provided and they exist for different reasons.

``lsa``
    TF-IDF followed by truncated SVD (latent semantic analysis). Pure
    scikit-learn, no model download, deterministic given a seed. This is the
    default so that ``make eval`` reproduces the published numbers byte for
    byte on a cold CI runner in seconds.

``minilm``
    ``all-MiniLM-L6-v2`` through sentence-transformers. Better on paraphrased
    questions, costs a 90 MB download and a torch dependency, so it lives
    behind the ``minilm`` extra.

Both return L2-normalised row vectors, which makes cosine similarity a plain
dot product downstream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class Embedder(ABC):
    """Maps text to dense vectors."""

    dim: int

    @abstractmethod
    def fit(self, corpus: Sequence[str]) -> Embedder:
        """Learn whatever the backend needs from the corpus."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` matrix of unit vectors."""


class LsaEmbedder(Embedder):
    """TF-IDF + truncated SVD."""

    def __init__(self, dim: int = 256, seed: int = 0) -> None:
        self.dim = dim
        self.seed = seed
        self._vectorizer = None
        self._svd = None

    def fit(self, corpus: Sequence[str]) -> LsaEmbedder:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            sublinear_tf=True,
            ngram_range=(1, 2),
            min_df=1,
            stop_words=None,
        )
        tfidf = self._vectorizer.fit_transform(corpus)
        # SVD cannot produce more components than the matrix rank allows.
        n_components = min(self.dim, min(tfidf.shape) - 1)
        self._svd = TruncatedSVD(n_components=n_components, random_state=self.seed)
        self._svd.fit(tfidf)
        self.dim = n_components
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._vectorizer is None or self._svd is None:
            raise RuntimeError("call fit() before encode()")
        reduced = self._svd.transform(self._vectorizer.transform(list(texts)))
        return l2_normalise(np.asarray(reduced, dtype=np.float32))


class MiniLmEmbedder(Embedder):
    """Sentence-transformers bi-encoder. Requires the ``minilm`` extra."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "the 'minilm' embedder needs sentence-transformers: pip install -e \".[minilm]\""
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def fit(self, corpus: Sequence[str]) -> MiniLmEmbedder:
        return self  # nothing to learn

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


def build_embedder(name: str, dim: int, seed: int, minilm_model: str) -> Embedder:
    if name == "lsa":
        return LsaEmbedder(dim=dim, seed=seed)
    if name == "minilm":
        return MiniLmEmbedder(model_name=minilm_model)
    raise ValueError(f"unknown embedder: {name!r}")
