"""Confidence intervals and paired significance tests.

With 51 test questions, one question is worth two points of recall. A table
that reports 0.863 against 0.882 without saying how wide the error bars are
invites the reader to believe in a difference that is not there. These two
functions are what let the README say "within noise" and mean it.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_mean(
    values: Sequence[float],
    iterations: int = 10_000,
    confidence: float = 0.95,
    seed: int = 20251205,
) -> Interval:
    """Percentile bootstrap confidence interval for the mean of ``values``."""
    if not values:
        return Interval(0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    point = sum(values) / n
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    low = means[int(tail * iterations)]
    high = means[min(iterations - 1, int((1.0 - tail) * iterations))]
    return Interval(point=point, low=low, high=high)


def paired_bootstrap_p_value(
    baseline: Sequence[float],
    variant: Sequence[float],
    iterations: int = 10_000,
    seed: int = 20251205,
) -> float:
    """Two-sided p-value for ``variant`` beating ``baseline`` on the same questions.

    Pairing matters: both systems answer the identical question set, so the
    question-to-question difficulty cancels out and the test is far more
    sensitive than comparing two independent means.
    """
    if len(baseline) != len(variant):
        raise ValueError("paired test needs equal-length sequences")
    if not baseline:
        return 1.0

    differences = [v - b for b, v in zip(baseline, variant, strict=True)]
    observed = sum(differences) / len(differences)
    if observed == 0.0:
        return 1.0

    rng = random.Random(seed)
    n = len(differences)
    centred = [d - observed for d in differences]
    extreme = 0
    for _ in range(iterations):
        resampled = sum(centred[rng.randrange(n)] for _ in range(n)) / n
        if abs(resampled) >= abs(observed):
            extreme += 1
    return (extreme + 1) / (iterations + 1)
