"""Configuration for the retrieval pipeline.

Every knob that changes a measured number lives here, so an experiment is fully
described by one ``RagConfig`` and can be replayed from the JSON written next to
the results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Retriever = Literal["dense", "bm25", "hybrid"]
Reranker = Literal["none", "lexical", "cross-encoder"]
Embedder = Literal["lsa", "minilm"]

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RagConfig:
    """A complete description of one retrieval configuration."""

    corpus_dir: Path = REPO_ROOT / "data" / "corpus"
    qa_path: Path = REPO_ROOT / "data" / "qa.jsonl"

    # --- chunking -----------------------------------------------------------
    chunk_size: int = 45
    """Target chunk length in whitespace tokens."""
    chunk_overlap: int = 12
    """Tokens repeated between neighbouring chunks of the same section."""

    # --- embedding ----------------------------------------------------------
    embedder: Embedder = "lsa"
    embedding_dim: int = 256
    minilm_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- retrieval ----------------------------------------------------------
    retriever: Retriever = "hybrid"
    candidates: int = 20
    """How many chunks the first stage hands to the reranker."""
    rrf_k: int = 60
    """Smoothing constant for reciprocal rank fusion."""

    # --- reranking ----------------------------------------------------------
    reranker: Reranker = "lexical"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    heading_bonus: float = 0.40
    """Weight added when query terms appear in the chunk's heading."""
    prior_weight: float = 0.20
    """How much of the reranked score is the first stage's own opinion."""

    # --- evaluation ---------------------------------------------------------
    k_values: tuple[int, ...] = (1, 3, 5, 10)
    top_k: int = 5
    """Chunks passed to the answer step."""
    expand_to_section: bool = True
    """Answer from the whole section a retrieved chunk belongs to."""

    seed: int = 20251205

    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key, value in out.items():
            if isinstance(value, Path):
                out[key] = str(value)
            elif isinstance(value, tuple):
                out[key] = list(value)
        return out

    def label(self) -> str:
        """Short human-readable name used in result tables."""
        parts = [self.retriever]
        if self.reranker != "none":
            parts.append(f"+{self.reranker}")
        return " ".join(parts)
