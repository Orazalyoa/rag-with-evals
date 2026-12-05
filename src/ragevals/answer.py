"""Turning retrieved chunks into a cited answer.

Two generators share one contract: every sentence in the answer must be
traceable to a retrieved chunk, and the citation markers must resolve.

``ExtractiveAnswerer`` is the default. It selects sentences from the retrieved
text, so groundedness is true by construction and the evaluation measures
retrieval rather than a language model's mood. ``LlmAnswerer`` is the realistic
one and is checked by the same groundedness rule.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from ragevals.bm25 import tokenize
from ragevals.chunking import Chunk
from ragevals.rerank import content_terms

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    """A chunk offered to the answerer, numbered for citation."""

    number: int
    chunk: Chunk
    score: float

    def render(self) -> str:
        return f"[{self.number}] {self.chunk.doc_id} - {self.chunk.section}"


@dataclass
class Answer:
    """An answer plus everything needed to audit it."""

    question: str
    text: str
    sources: list[Source] = field(default_factory=list)
    grounded: bool = True
    notes: list[str] = field(default_factory=list)

    def cited_numbers(self) -> set[int]:
        return {int(n) for n in CITATION_RE.findall(self.text)}

    def render(self) -> str:
        lines = [self.text, "", "Sources:"]
        cited = self.cited_numbers()
        for source in self.sources:
            marker = "*" if source.number in cited else " "
            lines.append(f" {marker} {source.render()}")
        lines.append("")
        lines.append(f"grounded: {'yes' if self.grounded else 'NO'}")
        for note in self.notes:
            lines.append(f"note: {note}")
        return "\n".join(lines)


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE_RE.split(text.strip()) if part.strip()]


def is_grounded(answer_text: str, sources: Sequence[Source], threshold: float = 0.6) -> bool:
    """True when most content words of the answer appear in the cited chunks.

    A crude but useful check: it catches an answer that invented a number or a
    policy the corpus never stated, which is the failure that matters here.
    """
    stripped = CITATION_RE.sub(" ", answer_text)
    answer_terms = set(content_terms(stripped))
    if not answer_terms:
        return False
    supported: set[str] = set()
    for source in sources:
        supported |= set(tokenize(source.chunk.text)) | set(tokenize(source.chunk.section))
    overlap = len(answer_terms & supported) / len(answer_terms)
    return overlap >= threshold


class Answerer(ABC):
    @abstractmethod
    def answer(self, question: str, sources: Sequence[Source]) -> Answer: ...


ANSWER_PATTERNS: dict[str, re.Pattern[str]] = {
    # "how long", "when", "how often" -> a duration or a clock time
    # A number, optionally a range, optionally one qualifier word
    # ("3 business days", "7 to 12 business days"), then a time unit.
    "duration": re.compile(
        r"\b\d+(?:\.\d+)?(?:\s*(?:-|to)\s*\d+)?\s+(?:\w+\s+)?"
        r"(?:second|minute|hour|day|week|month|year|cycle)s?\b"
        r"|\b\d{1,2}:\d{2}\b"
        r"|\b(?:immediately|same day|next business day|within)\b",
        re.IGNORECASE,
    ),
    # "how much", "what does it cost"
    "money": re.compile(
        r"\b\d+(?:[.,]\d+)?\s*(?:EUR|USD|%)|\b(?:free|no cost|free of charge)\b",
        re.IGNORECASE,
    ),
    # "how many"
    "count": re.compile(
        r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.IGNORECASE
    ),
    # yes/no questions -> a sentence that asserts or denies
    "boolean": re.compile(
        r"\b(?:not|never|cannot|no longer|excluded|refused|unsupported"
        r"|only|must|automatically|by default)\b",
        re.IGNORECASE,
    ),
}

DURATION_CUES = ("how long", "how often", "when", "how quickly", "how fast", "by when")
MONEY_CUES = ("how much", "cost", "price", "pay", "fee", "charge")
COUNT_CUES = ("how many",)
AUXILIARIES = ("can", "is", "are", "do", "does", "did", "will", "would", "may", "must", "should")


def question_type(question: str) -> str:
    """Guess what shape the answer takes, from the question wording.

    Cheap, and it fixes the dominant extractive failure: the sentence with the
    highest word overlap is usually the one that *restates the topic*, while
    the answer sits in the next sentence. Knowing we are looking for a duration
    lets us prefer "Inspection takes up to 3 business days" over "Once we
    receive and inspect the returned device...".
    """
    lowered = question.lower()
    if any(cue in lowered for cue in COUNT_CUES):
        return "count"
    if any(cue in lowered for cue in MONEY_CUES):
        return "money"
    if any(cue in lowered for cue in DURATION_CUES):
        return "duration"
    # A question opening with an auxiliary verb is a yes/no question.
    first_word = lowered.split(maxsplit=1)[0].strip("?,") if lowered.split() else ""
    if first_word in AUXILIARIES:
        return "boolean"
    return "other"


class ExtractiveAnswerer:
    """Picks the best-matching sentences out of the retrieved sections.

    Scoring has three parts: overlap with the question, a bonus when the
    sentence contains something shaped like the expected answer, and a small
    bonus for the sentence immediately after the best topical match, which is
    where a policy document usually puts the actual number.

    Defaults come from a sweep on the dev split (``scripts/tune_answerer.py``).
    ``neighbour_bonus`` defaults to 0: the idea that the answer sits right after
    the topical sentence sounded good and measured worse (dev answer accuracy
    0.81 → 0.74), so it is kept as a switch and left off.
    """

    def __init__(
        self,
        max_sentences: int = 3,
        type_bonus: float = 0.3,
        neighbour_bonus: float = 0.0,
        min_score_ratio: float = 0.0,
    ) -> None:
        self.max_sentences = max_sentences
        self.type_bonus = type_bonus
        self.neighbour_bonus = neighbour_bonus
        self.min_score_ratio = min_score_ratio

    def _sentence_scores(self, question: str, source: Source) -> list[tuple[float, int, str, int]]:
        query_terms = set(content_terms(question))
        kind = question_type(question)
        pattern = ANSWER_PATTERNS.get(kind)
        sentences = split_sentences(source.chunk.text)

        overlaps: list[float] = []
        for sentence in sentences:
            terms = set(content_terms(sentence))
            if not terms:
                overlaps.append(0.0)
                continue
            # Normalise by sqrt(length) so a long sentence does not win purely
            # by containing more words.
            overlaps.append(len(query_terms & terms) / (len(terms) ** 0.5))

        best_topical = max(range(len(overlaps)), key=lambda i: overlaps[i], default=-1)

        scored: list[tuple[float, int, str, int]] = []
        for order, sentence in enumerate(sentences):
            score = overlaps[order]
            if pattern is not None and pattern.search(sentence):
                score += self.type_bonus * (1.0 if score > 0 else 0.5)
            if best_topical >= 0 and order == best_topical + 1:
                score += self.neighbour_bonus
            if score <= 0:
                continue
            scored.append((score, source.number, sentence, order))
        return scored

    def answer(self, question: str, sources: Sequence[Source]) -> Answer:
        if not sources:
            return Answer(
                question=question,
                text="I could not find anything about that in the documents.",
                sources=[],
                grounded=True,
                notes=["no chunks retrieved"],
            )

        scored: list[tuple[float, int, str, int]] = []
        for source in sources:
            scored.extend(self._sentence_scores(question, source))

        if not scored:
            best = sources[0]
            first = split_sentences(best.chunk.text)[:1]
            text = f"{' '.join(first)} [{best.number}]"
            return Answer(
                question=question,
                text=text,
                sources=list(sources),
                grounded=True,
                notes=["no sentence matched the question; returned the top chunk's opening"],
            )

        scored.sort(key=lambda item: (-item[0], item[1], item[3]))
        # Drop sentences far weaker than the best one. Without this the answer
        # always runs to max_sentences and pads a correct first sentence with
        # two unrelated ones, which reads badly even when the metric is happy.
        if self.min_score_ratio > 0.0:
            cutoff = scored[0][0] * self.min_score_ratio
            scored = [item for item in scored if item[0] >= cutoff]
        chosen = scored[: self.max_sentences]
        # Read in source order so the answer flows like the document does.
        chosen.sort(key=lambda item: (item[1], item[3]))

        parts = [f"{sentence} [{number}]" for _, number, sentence, _ in chosen]
        text = " ".join(parts)
        return Answer(
            question=question,
            text=text,
            sources=list(sources),
            grounded=is_grounded(text, sources),
        )


PROMPT = """Answer the question using only the numbered context below.
Cite every claim with the number of the context block it came from, like [2].
If the context does not contain the answer, say so plainly.

Question: {question}

Context:
{context}

Answer:"""


class LlmAnswerer:
    """Anthropic-backed answerer. Needs ANTHROPIC_API_KEY and the ``llm`` extra."""

    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 400) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError('the LLM answerer needs: pip install -e ".[llm]"') from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def answer(self, question: str, sources: Sequence[Source]) -> Answer:
        context = "\n\n".join(
            f"[{s.number}] ({s.chunk.doc_id} - {s.chunk.section})\n{s.chunk.text}" for s in sources
        )
        message = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "user", "content": PROMPT.format(question=question, context=context)}
            ],
        )
        text = "".join(block.text for block in message.content if block.type == "text").strip()

        notes: list[str] = []
        valid = {s.number for s in sources}
        dangling = {n for n in CITATION_RE.findall(text) if int(n) not in valid}
        if dangling:
            notes.append(f"answer cites unknown sources: {sorted(dangling)}")

        return Answer(
            question=question,
            text=text,
            sources=list(sources),
            grounded=is_grounded(text, sources) and not dangling,
            notes=notes,
        )


def build_answerer(name: str) -> Answerer:
    if name == "extractive":
        return ExtractiveAnswerer()
    if name == "llm":
        return LlmAnswerer()
    raise ValueError(f"unknown answerer: {name!r}")
