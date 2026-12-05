"""Command line entry point."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from ragevals.config import REPO_ROOT, RagConfig
from ragevals.evaluate import evaluate, load_qa
from ragevals.experiments import (
    answer_markdown,
    run_ablation,
    run_answer_ablation,
    to_markdown,
    write_results,
)
from ragevals.pipeline import RagPipeline


def _config_from_args(args: argparse.Namespace) -> RagConfig:
    overrides = {}
    for field in ("embedder", "retriever", "reranker", "chunk_size", "chunk_overlap", "top_k"):
        value = getattr(args, field, None)
        if value is not None:
            overrides[field] = value
    return dataclasses.replace(RagConfig(), **overrides)


def _add_shared(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--embedder", choices=["lsa", "minilm"])
    parser.add_argument("--retriever", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--reranker", choices=["none", "lexical", "cross-encoder"])
    parser.add_argument("--chunk-size", type=int, dest="chunk_size")
    parser.add_argument("--chunk-overlap", type=int, dest="chunk_overlap")
    parser.add_argument("--top-k", type=int, dest="top_k")


def cmd_ask(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    answerer = None
    if args.llm:
        from ragevals.answer import LlmAnswerer

        answerer = LlmAnswerer()
    pipeline = RagPipeline(config, answerer=answerer)
    answer, result = pipeline.ask(args.question)
    print(answer.render())
    print(
        f"\nretrieval: {result.first_stage_ms:.1f} ms first stage"
        f" + {result.rerank_ms:.1f} ms rerank"
    )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    pipeline = RagPipeline(_config_from_args(args))
    result = pipeline.retrieve(args.question, top_k=args.top_k or 5)
    for rank, (chunk, hit) in enumerate(zip(result.chunks, result.hits, strict=True), start=1):
        preview = chunk.text[:160].replace("\n", " ")
        print(f"{rank:>2}. {hit.score:7.4f}  {chunk.citation}")
        print(f"     {preview}...")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    pipeline = RagPipeline(config)
    report = evaluate(pipeline, load_qa(config.qa_path))
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))

    if args.min_recall5 is not None:
        achieved = report.recall.get(5, 0.0)
        if achieved < args.min_recall5:
            print(
                f"\nFAIL: recall@5 {achieved:.3f} is below the gate {args.min_recall5:.3f}",
                file=sys.stderr,
            )
            return 1
        print(f"\nOK: recall@5 {achieved:.3f} >= gate {args.min_recall5:.3f}")
    return 0


def cmd_ablation(args: argparse.Namespace) -> int:
    base = _config_from_args(args)
    results = run_ablation(base)
    print(to_markdown(results))
    answer_results = run_answer_ablation(base)
    print(answer_markdown(answer_results))
    out_dir = Path(args.out) if args.out else REPO_ROOT / "results"
    write_results(results, out_dir, answer_results=answer_results)
    print(f"written to {out_dir}")
    return 0


def cmd_chunks(args: argparse.Namespace) -> int:
    pipeline = RagPipeline(_config_from_args(args))
    chunks = pipeline.chunks
    lengths = [len(c.text.split()) for c in chunks]
    docs = sorted({c.doc_id for c in chunks})
    print(f"{len(docs)} documents, {len(chunks)} chunks")
    print(
        f"tokens per chunk: min {min(lengths)}, "
        f"mean {sum(lengths) / len(lengths):.1f}, max {max(lengths)}"
    )
    for doc in docs:
        n = sum(1 for c in chunks if c.doc_id == doc)
        sections = len({c.section for c in chunks if c.doc_id == doc})
        print(f"  {doc:<28} {sections:>2} sections  {n:>3} chunks")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragevals", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("--llm", action="store_true", help="use the Anthropic answerer")
    _add_shared(ask)
    ask.set_defaults(func=cmd_ask)

    search = sub.add_parser("search", help="show the retrieved chunks only")
    search.add_argument("question")
    _add_shared(search)
    search.set_defaults(func=cmd_search)

    ev = sub.add_parser("eval", help="score retrieval on the labelled set")
    ev.add_argument(
        "--min-recall5",
        type=float,
        dest="min_recall5",
        help="exit non-zero if recall@5 falls below this",
    )
    _add_shared(ev)
    ev.set_defaults(func=cmd_eval)

    ab = sub.add_parser("ablation", help="run every configuration and write the report")
    ab.add_argument("--out")
    _add_shared(ab)
    ab.set_defaults(func=cmd_ablation)

    ch = sub.add_parser("chunks", help="corpus and chunking statistics")
    _add_shared(ch)
    ch.set_defaults(func=cmd_chunks)

    return parser


def _force_utf8_output() -> None:
    """Print UTF-8 whatever the console codepage is.

    The corpus contains characters like the arrow in "Settings -> System"; on a
    Windows console defaulting to cp1251 these raise UnicodeEncodeError and the
    CLI dies on an otherwise perfect answer. Reconfiguring the stream is the
    fix; stripping the corpus would only hide it.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # pragma: no cover - unusual streams
                pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8_output()
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
