"""Markdown-aware chunking.

Splitting on a fixed token count alone throws away the one piece of structure a
knowledge base always has: its headings. We split on ``##`` sections first and
only then window inside a section, so a chunk never straddles two topics and
every chunk carries the heading it came from. The heading is both a retrieval
signal (see :mod:`ragevals.rerank`) and the label the evaluation set is
annotated against.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of text."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    position: int
    """Index of this chunk inside its section, from 0."""

    @property
    def citation(self) -> str:
        return f"{self.doc_id}#{self.section}"


def _tokenise(text: str) -> list[str]:
    return text.split()


def _window(tokens: list[str], size: int, overlap: int) -> list[list[str]]:
    """Split ``tokens`` into overlapping windows.

    The last window is merged backwards when it would be a stub, which avoids
    one-sentence chunks that match everything weakly and nothing strongly.
    """
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    if len(tokens) <= size:
        return [tokens]

    step = size - overlap
    windows: list[list[str]] = []
    start = 0
    while start < len(tokens):
        windows.append(tokens[start : start + size])
        start += step

    if len(windows) > 1 and len(windows[-1]) < size // 3:
        tail = windows.pop()
        merged = windows[-1] + tail[overlap:]
        windows[-1] = merged
    return windows


def split_markdown(text: str, doc_id: str, size: int, overlap: int) -> list[Chunk]:
    """Turn one markdown document into chunks."""
    title = doc_id
    sections: list[tuple[str, list[str]]] = []
    current_section = "Introduction"
    buffer: list[str] = []

    for line in text.splitlines():
        heading = HEADING_RE.match(line)
        if heading is None:
            buffer.append(line)
            continue
        level, name = len(heading.group(1)), heading.group(2).strip()
        if level == 1:
            title = name
            continue
        if buffer:
            sections.append((current_section, buffer))
        current_section, buffer = name, []
    if buffer:
        sections.append((current_section, buffer))

    chunks: list[Chunk] = []
    for section, lines in sections:
        tokens = _tokenise("\n".join(lines).strip())
        if not tokens:
            continue
        for position, window in enumerate(_window(tokens, size, overlap)):
            chunk_id = f"{doc_id}::{section}::{position}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    title=title,
                    section=section,
                    text=" ".join(window),
                    position=position,
                )
            )
    return chunks


def load_corpus(corpus_dir: Path, size: int, overlap: int) -> list[Chunk]:
    """Read every ``.md`` file under ``corpus_dir`` and chunk it."""
    paths = sorted(Path(corpus_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no markdown documents in {corpus_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(
            split_markdown(
                path.read_text(encoding="utf-8"),
                doc_id=path.stem,
                size=size,
                overlap=overlap,
            )
        )
    return chunks


def merge_section(chunks: list[Chunk]) -> Chunk:
    """Rebuild one section from its overlapping windows.

    Windows share ``chunk_overlap`` tokens with their neighbour, so a naive
    concatenation repeats text. We drop the repeated prefix by matching the
    tail of what we have against the head of the next window.
    """
    if not chunks:
        raise ValueError("cannot merge an empty chunk list")
    ordered = sorted(chunks, key=lambda c: c.position)
    tokens: list[str] = list(ordered[0].text.split())
    for chunk in ordered[1:]:
        incoming = chunk.text.split()
        overlap = 0
        for size in range(min(len(tokens), len(incoming)), 0, -1):
            if tokens[-size:] == incoming[:size]:
                overlap = size
                break
        tokens.extend(incoming[overlap:])
    first = ordered[0]
    return Chunk(
        chunk_id=f"{first.doc_id}::{first.section}",
        doc_id=first.doc_id,
        title=first.title,
        section=first.section,
        text=" ".join(tokens),
        position=0,
    )
