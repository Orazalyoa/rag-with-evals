"""Hyper-parameter sweep for the reranker, run on the dev split only.

The numbers published in the README come from the test split, which this
script never reads. Keeping the two apart is the whole point: a reranker tuned
on the questions it is scored against will look better than it is.

Usage:  python scripts/tune_reranker.py
"""

from __future__ import annotations

import dataclasses
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragevals.config import RagConfig  # noqa: E402
from ragevals.evaluate import evaluate, load_qa  # noqa: E402
from ragevals.pipeline import RagPipeline  # noqa: E402

PRIOR_WEIGHTS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
HEADING_BONUSES = (0.15, 0.4)
CANDIDATES = (10, 20, 30)


def main() -> int:
    base = RagConfig()
    dev = load_qa(base.qa_path, split="dev")
    print(f"tuning on {len(dev)} dev questions\n")
    print(f"{'prior':>6} {'head':>5} {'cand':>5} | {'r@1':>6} {'r@3':>6} {'r@5':>6} {'MRR':>6}")

    best = None
    for candidates, prior, heading in itertools.product(CANDIDATES, PRIOR_WEIGHTS, HEADING_BONUSES):
        config = dataclasses.replace(
            base,
            retriever="hybrid",
            reranker="lexical",
            prior_weight=prior,
            heading_bonus=heading,
            candidates=candidates,
        )
        report = evaluate(RagPipeline(config), dev)
        print(
            f"{prior:>6.2f} {heading:>5.2f} {candidates:>5} | {report.recall[1]:>6.3f} "
            f"{report.recall[3]:>6.3f} {report.recall[5]:>6.3f} {report.mrr10:>6.3f}"
        )
        key = (report.recall[5], report.mrr10, report.recall[3])
        if best is None or key > best[0]:
            best = (key, prior, heading, candidates)

    assert best is not None
    print(f"\nbest on dev: prior_weight={best[1]} heading_bonus={best[2]} candidates={best[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
