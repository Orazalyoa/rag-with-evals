"""The ablation that produces the table in the README.

Each row isolates one decision, so the table reads as an argument rather than a
list of numbers: lexical only, dense only, the two fused, and fusion plus a
reranker.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from ragevals.answer import ExtractiveAnswerer
from ragevals.config import RagConfig
from ragevals.evaluate import EvalReport, evaluate, load_qa
from ragevals.pipeline import RagPipeline
from ragevals.stats import paired_bootstrap_p_value

ABLATION = [
    ("BM25 only", {"retriever": "bm25", "reranker": "none"}),
    ("Dense only", {"retriever": "dense", "reranker": "none"}),
    ("Hybrid (RRF)", {"retriever": "hybrid", "reranker": "none"}),
    ("Hybrid + rerank", {"retriever": "hybrid", "reranker": "lexical"}),
]


ANSWER_ABLATION = [
    ("chunk only, plain extraction", {"expand_to_section": False}, {"type_bonus": 0.0}),
    ("+ expand to full section", {}, {"type_bonus": 0.0}),
    ("+ question-type extraction", {}, {"type_bonus": 0.3}),
    ("+ weak-sentence cutoff", {}, {"type_bonus": 0.3, "min_score_ratio": 0.5}),
]


def run_answer_ablation(base: RagConfig) -> list[tuple[str, EvalReport]]:
    """Isolate the answer stage while retrieval is held fixed."""
    items = load_qa(base.qa_path)
    results: list[tuple[str, EvalReport]] = []
    for name, config_overrides, answerer_kwargs in ANSWER_ABLATION:
        config = dataclasses.replace(base, **config_overrides)
        pipeline = RagPipeline(config, answerer=ExtractiveAnswerer(**answerer_kwargs))
        results.append((name, evaluate(pipeline, items)))
    return results


def answer_markdown(results: list[tuple[str, EvalReport]]) -> str:
    first = results[0][1].per_question
    header = (
        "| Answer stage | answer accuracy (95% CI) | mean words | p vs first row |"
        + "\n|---|---|---|---|"
        + "\n"
    )
    lines = []
    for index, (name, report) in enumerate(results):
        if index == 0:
            p_text = "baseline"
        else:
            qids = sorted(set(first) & set(report.per_question))
            p_value = paired_bootstrap_p_value(
                [first[q]["answer_ok"] for q in qids],
                [report.per_question[q]["answer_ok"] for q in qids],
            )
            p_text = f"{p_value:.3f}" + ("" if p_value < 0.05 else " (n.s.)")
        lines.append(
            f"| {name} | {report.answer_accuracy:.3f} "
            f"[{report.answer_ci.low:.2f}, {report.answer_ci.high:.2f}] | "
            f"{report.mean_answer_words:.0f} | {p_text} |"
        )
    return header + "\n".join(lines) + "\n"


def run_ablation(base: RagConfig, rows=ABLATION) -> list[tuple[str, EvalReport]]:
    items = load_qa(base.qa_path)
    results: list[tuple[str, EvalReport]] = []
    for name, overrides in rows:
        config = dataclasses.replace(base, **overrides)
        pipeline = RagPipeline(config)
        results.append((name, evaluate(pipeline, items)))
    return results


BASELINE = "Dense only"
"""The row every other row is compared against in the significance column."""


def significance(results: list[tuple[str, EvalReport]], metric: str = "recall@5") -> dict[str, str]:
    """Paired bootstrap p-value of each row against :data:`BASELINE`."""
    lookup = dict(results)
    if BASELINE not in lookup:
        return {name: "--" for name, _ in results}
    base = lookup[BASELINE].per_question
    out: dict[str, str] = {}
    for name, report in results:
        if name == BASELINE:
            out[name] = "baseline"
            continue
        qids = sorted(set(base) & set(report.per_question))
        p_value = paired_bootstrap_p_value(
            [base[q][metric] for q in qids],
            [report.per_question[q][metric] for q in qids],
        )
        out[name] = f"{p_value:.3f}" + ("" if p_value < 0.05 else " (n.s.)")
    return out


def to_markdown(results: list[tuple[str, EvalReport]]) -> str:
    p_values = significance(results)
    header = (
        "| Configuration | r@1 | r@3 | recall@5 (95% CI) | MRR@10 | nDCG@10 | "
        "answer acc. | p50 | p vs dense |" + "\n"
        "|---|---|---|---|---|---|---|---|---|" + "\n"
    )
    lines = []
    for name, report in results:
        lines.append(
            "| {name} | {r1:.3f} | {r3:.3f} | {r5:.3f} [{lo:.2f}, {hi:.2f}] | {mrr:.3f} | "
            "{ndcg:.3f} | {acc:.3f} | {p50:.1f} ms | {p} |".format(
                name=name,
                r1=report.recall.get(1, 0.0),
                r3=report.recall.get(3, 0.0),
                r5=report.recall.get(5, 0.0),
                lo=report.recall5_ci.low,
                hi=report.recall5_ci.high,
                mrr=report.mrr10,
                ndcg=report.ndcg10,
                acc=report.answer_accuracy,
                p50=report.latency_p50_ms,
                p=p_values.get(name, "--"),
            )
        )
    return header + "\n".join(lines) + "\n"


def by_kind_markdown(results: list[tuple[str, EvalReport]]) -> str:
    kinds = sorted({k for _, r in results for k in r.recall_by_kind})
    header = "| Configuration | " + " | ".join(kinds) + " |\n"
    header += "|---" * (len(kinds) + 1) + "|\n"
    lines = [
        "| "
        + name
        + " | "
        + " | ".join(f"{report.recall_by_kind.get(kind, 0.0):.3f}" for kind in kinds)
        + " |"
        for name, report in results
    ]
    return header + "\n".join(lines) + "\n"


def write_results(
    results: list[tuple[str, EvalReport]],
    out_dir: Path,
    answer_results: list[tuple[str, EvalReport]] | None = None,
) -> None:
    """Write ``metrics.json`` and ``metrics.md`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, dict] = {name: report.to_dict() for name, report in results}
    if answer_results:
        payload.update({f"answer::{name}": r.to_dict() for name, r in answer_results})
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    n_docs = len({chunk.doc_id for chunk in RagPipeline(RagConfig()).chunks})
    body = [
        "# Results",
        "",
        "Generated by `ragevals ablation`. Measured on the **test** split "
        f"({results[0][1].n_questions} questions) over {n_docs} documents; "
        "every hyper-parameter was chosen on the dev split.",
        "",
        "## Retrieval ablation",
        "",
        to_markdown(results),
        "## recall@5 by question type",
        "",
        by_kind_markdown(results),
    ]
    if answer_results:
        body += ["## Answer stage ablation", "", answer_markdown(answer_results)]
    (out_dir / "metrics.md").write_text("\n".join(body), encoding="utf-8")
