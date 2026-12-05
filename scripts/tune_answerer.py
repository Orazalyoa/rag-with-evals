"""Sweep for the extractive answerer, run on the dev split only.

Mirrors ``tune_reranker.py``: the test split is never read here, so the
answer-accuracy number in the README is not the number this script maximised.

Usage:  python scripts/tune_answerer.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragevals.answer import ExtractiveAnswerer  # noqa: E402
from ragevals.config import RagConfig  # noqa: E402
from ragevals.evaluate import evaluate, load_qa  # noqa: E402
from ragevals.pipeline import RagPipeline  # noqa: E402

TYPE_BONUSES = (0.0, 0.3, 0.6, 0.9)
NEIGHBOUR_BONUSES = (0.0, 0.2, 0.35, 0.5)
MAX_SENTENCES = (2, 3, 4)


def main() -> int:
    config = RagConfig()
    dev = load_qa(config.qa_path, split="dev")
    print(f"tuning on {len(dev)} dev questions\n")
    print(f"{'type':>6} {'nbr':>6} {'sents':>6} | {'answer acc.':>12}")

    best = None
    for type_bonus, neighbour, sentences in itertools.product(
        TYPE_BONUSES, NEIGHBOUR_BONUSES, MAX_SENTENCES
    ):
        answerer = ExtractiveAnswerer(
            max_sentences=sentences,
            type_bonus=type_bonus,
            neighbour_bonus=neighbour,
        )
        report = evaluate(RagPipeline(config, answerer=answerer), dev)
        print(
            f"{type_bonus:>6.2f} {neighbour:>6.2f} {sentences:>6} | {report.answer_accuracy:>12.4f}"
        )
        if best is None or report.answer_accuracy > best[0]:
            best = (report.answer_accuracy, type_bonus, neighbour, sentences)

    assert best is not None
    print(
        f"\nbest on dev: type_bonus={best[1]} neighbour_bonus={best[2]} "
        f"max_sentences={best[3]} -> {best[0]:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
