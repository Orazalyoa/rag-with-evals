"""Retrieval evaluation.

The question the metrics answer is the one from the video: *is the right chunk
in the top k?* A chunk counts as relevant when it comes from the gold document
**and** the gold section, which is the granularity the labels are written at.

Reported per configuration:

recall@k
    Share of questions whose gold section appears in the top k. The headline
    number, because the answer step can only use what retrieval returned.
mrr@10
    Mean reciprocal rank of the first relevant chunk. Sensitive to whether the
    right chunk is 1st or 4th, which recall@5 cannot see.
ndcg@10
    Rank-discounted gain; rewards putting relevant chunks above irrelevant ones
    throughout the list, not just the first one.
answer_contains
    End-to-end check that the generated answer contains the expected fact.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ragevals.chunking import Chunk
from ragevals.pipeline import RagPipeline
from ragevals.stats import Interval, bootstrap_mean

WHITESPACE_RE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Collapse whitespace so a label still matches text wrapped across lines."""
    return WHITESPACE_RE.sub(" ", text).strip()


@dataclass(frozen=True)
class QaItem:
    qid: str
    question: str
    gold_doc: str
    gold_section: str
    answer_contains: tuple[str, ...]
    kind: str = "lexical"
    split: str = "test"

    def is_relevant(self, chunk: Chunk) -> bool:
        return chunk.doc_id == self.gold_doc and chunk.section == self.gold_section


def load_qa(path: Path, split: str | None = "test") -> list[QaItem]:
    items: list[QaItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(
            QaItem(
                qid=row["qid"],
                question=row["question"],
                gold_doc=row["gold_doc"],
                gold_section=row["gold_section"],
                answer_contains=tuple(row.get("answer_contains", ())),
                kind=row.get("kind", "lexical"),
                split=row.get("split", "test"),
            )
        )
    if not items:
        raise ValueError(f"no questions in {path}")
    if split not in (None, "all"):
        items = [item for item in items if item.split == split]
        if not items:
            raise ValueError(f"no questions with split={split!r} in {path}")
    return items


def recall_at_k(relevance: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Sequence[bool], k: int = 10) -> float:
    for rank, hit in enumerate(relevance[:k], start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevance: Sequence[bool], k: int = 10, total_relevant: int = 1) -> float:
    """Binary-gain nDCG.

    ``total_relevant`` is the number of relevant chunks that exist in the whole
    index, not the number retrieved. Getting this wrong is the classic way to
    publish an nDCG above 1.0: a question whose gold section was split into two
    chunks can collect more DCG than an ideal ranking of a single chunk.
    """
    if total_relevant < 1:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank, hit in enumerate(relevance[:k], start=1) if hit)
    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


@dataclass
class QuestionOutcome:
    qid: str
    kind: str
    n_relevant: int
    relevance: list[bool]
    rank_of_first_hit: int | None
    answer_ok: bool
    answer_words: int
    latency_ms: float
    retrieved: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    label: str
    config: dict
    n_questions: int
    recall: dict[int, float]
    mrr10: float
    ndcg10: float
    answer_accuracy: float
    mean_answer_words: float
    latency_p50_ms: float
    latency_p95_ms: float
    recall_by_kind: dict[str, float]
    failures: list[dict]
    recall5_ci: Interval
    answer_ci: Interval
    per_question: dict[str, dict[str, float]] = field(default_factory=dict)
    """qid -> {"recall@5": 0/1, "answer_ok": 0/1}, kept for paired tests."""

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "config": self.config,
            "n_questions": self.n_questions,
            "recall": {str(k): round(v, 4) for k, v in self.recall.items()},
            "mrr@10": round(self.mrr10, 4),
            "ndcg@10": round(self.ndcg10, 4),
            "answer_accuracy": round(self.answer_accuracy, 4),
            "mean_answer_words": round(self.mean_answer_words, 1),
            "latency_p50_ms": round(self.latency_p50_ms, 2),
            "latency_p95_ms": round(self.latency_p95_ms, 2),
            "recall@5_ci95": [round(self.recall5_ci.low, 4), round(self.recall5_ci.high, 4)],
            "answer_accuracy_ci95": [round(self.answer_ci.low, 4), round(self.answer_ci.high, 4)],
            "recall@5_by_kind": {k: round(v, 4) for k, v in self.recall_by_kind.items()},
            "failures": self.failures,
        }


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def count_relevant(chunks: Sequence[Chunk], item: QaItem) -> int:
    """How many chunks in the index satisfy this question's gold label."""
    return sum(1 for chunk in chunks if item.is_relevant(chunk))


def evaluate(
    pipeline: RagPipeline,
    items: Iterable[QaItem],
    depth: int = 10,
    report_k: int = 5,
) -> EvalReport:
    """Run every question through ``pipeline`` and aggregate the metrics."""
    config = pipeline.config
    items = list(items)
    outcomes: list[QuestionOutcome] = []

    for item in items:
        result = pipeline.retrieve(item.question, top_k=depth)
        relevance = [item.is_relevant(chunk) for chunk in result.chunks]
        rank = next((i for i, hit in enumerate(relevance, start=1) if hit), None)

        answer, _ = pipeline.ask(item.question, top_k=config.top_k)
        haystack = normalise(answer.text).lower()
        answer_ok = any(normalise(a).lower() in haystack for a in item.answer_contains)

        outcomes.append(
            QuestionOutcome(
                qid=item.qid,
                kind=item.kind,
                n_relevant=count_relevant(pipeline.chunks, item),
                relevance=relevance,
                rank_of_first_hit=rank,
                answer_ok=answer_ok,
                answer_words=len(answer.text.split()),
                latency_ms=result.total_ms,
                retrieved=result.citations()[:report_k],
            )
        )

    n = len(outcomes)
    if n == 0:
        raise ValueError("no questions evaluated")

    recall = {k: sum(recall_at_k(o.relevance, k) for o in outcomes) / n for k in config.k_values}
    by_kind: dict[str, list[float]] = {}
    for outcome in outcomes:
        by_kind.setdefault(outcome.kind, []).append(recall_at_k(outcome.relevance, report_k))

    latencies = [o.latency_ms for o in outcomes]
    item_by_qid = {item.qid: item for item in items}

    failures = [
        {
            "qid": o.qid,
            "kind": o.kind,
            "gold": f"{item_by_qid[o.qid].gold_doc}#{item_by_qid[o.qid].gold_section}",
            "question": item_by_qid[o.qid].question,
            "retrieved": o.retrieved,
        }
        for o in outcomes
        if not any(o.relevance[:report_k])
    ]

    recall5_values = [recall_at_k(o.relevance, report_k) for o in outcomes]
    answer_values = [float(o.answer_ok) for o in outcomes]

    return EvalReport(
        recall5_ci=bootstrap_mean(recall5_values),
        answer_ci=bootstrap_mean(answer_values),
        per_question={
            o.qid: {"recall@5": recall_at_k(o.relevance, report_k), "answer_ok": float(o.answer_ok)}
            for o in outcomes
        },
        label=config.label(),
        config=config.to_dict(),
        n_questions=n,
        recall=recall,
        mrr10=statistics.fmean(reciprocal_rank(o.relevance, 10) for o in outcomes),
        ndcg10=statistics.fmean(
            ndcg_at_k(o.relevance, 10, total_relevant=o.n_relevant) for o in outcomes
        ),
        answer_accuracy=sum(o.answer_ok for o in outcomes) / n,
        mean_answer_words=statistics.fmean(o.answer_words for o in outcomes),
        latency_p50_ms=percentile(latencies, 0.50),
        latency_p95_ms=percentile(latencies, 0.95),
        recall_by_kind={k: statistics.fmean(v) for k, v in sorted(by_kind.items())},
        failures=failures,
    )
