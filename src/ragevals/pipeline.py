"""The pipeline: load → chunk → embed → index → retrieve → rerank → answer."""

from __future__ import annotations

import time
from dataclasses import dataclass

from ragevals.answer import Answer, Answerer, ExtractiveAnswerer, Source
from ragevals.chunking import Chunk, load_corpus, merge_section
from ragevals.config import RagConfig
from ragevals.embeddings import build_embedder
from ragevals.index import Hit
from ragevals.rerank import build_reranker
from ragevals.retriever import Retriever


@dataclass
class RetrievalResult:
    """What retrieval returned, with the timings that matter for a report."""

    query: str
    hits: list[Hit]
    chunks: list[Chunk]
    first_stage_ms: float
    rerank_ms: float

    @property
    def total_ms(self) -> float:
        return self.first_stage_ms + self.rerank_ms

    def citations(self) -> list[str]:
        return [chunk.citation for chunk in self.chunks]


class RagPipeline:
    """Everything wired together, built once and queried many times."""

    def __init__(self, config: RagConfig | None = None, answerer: Answerer | None = None) -> None:
        self.config = config or RagConfig()
        start = time.perf_counter()
        self.chunks = load_corpus(
            self.config.corpus_dir, self.config.chunk_size, self.config.chunk_overlap
        )
        embedder = build_embedder(
            self.config.embedder,
            dim=self.config.embedding_dim,
            seed=self.config.seed,
            minilm_model=self.config.minilm_model,
        )
        self.retriever = Retriever(
            self.chunks, embedder, mode=self.config.retriever, rrf_k=self.config.rrf_k
        )
        self.reranker = build_reranker(
            self.config.reranker,
            heading_bonus=self.config.heading_bonus,
            cross_encoder_model=self.config.cross_encoder_model,
            prior_weight=self.config.prior_weight,
        )
        self.answerer = answerer or ExtractiveAnswerer()

        # Index small chunks, answer from whole sections. Small chunks give the
        # retriever a sharp target; the answer step needs the surrounding
        # sentences, which a 45-token window routinely cuts in half.
        self._sections: dict[tuple[str, str], Chunk] = {}
        for chunk in self.chunks:
            key = (chunk.doc_id, chunk.section)
            if key not in self._sections:
                self._sections[key] = merge_section(
                    [c for c in self.chunks if (c.doc_id, c.section) == key]
                )

        self.build_seconds = time.perf_counter() - start

    def parent_section(self, chunk: Chunk) -> Chunk:
        """The whole section a retrieved chunk belongs to."""
        return self._sections[(chunk.doc_id, chunk.section)]

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        """Run both retrieval stages and return the final ranked chunks."""
        top_k = top_k or self.config.top_k

        started = time.perf_counter()
        candidates = self.retriever.retrieve(query, self.config.candidates)
        first_stage_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        reranked = self.reranker.rerank(query, candidates, self.chunks)
        rerank_ms = (time.perf_counter() - started) * 1000.0

        hits = reranked[:top_k]
        return RetrievalResult(
            query=query,
            hits=hits,
            chunks=[self.chunks[hit.chunk_index] for hit in hits],
            first_stage_ms=first_stage_ms,
            rerank_ms=rerank_ms,
        )

    def ask(self, question: str, top_k: int | None = None) -> tuple[Answer, RetrievalResult]:
        """Retrieve, then answer with citations."""
        result = self.retrieve(question, top_k=top_k)

        sources: list[Source] = []
        seen: set[tuple[str, str]] = set()
        for chunk, hit in zip(result.chunks, result.hits, strict=True):
            key = (chunk.doc_id, chunk.section)
            if key in seen:
                # Two windows of the same section are one source, not two.
                continue
            seen.add(key)
            parent = self.parent_section(chunk) if self.config.expand_to_section else chunk
            sources.append(Source(number=len(sources) + 1, chunk=parent, score=hit.score))

        return self.answerer.answer(question, sources), result
