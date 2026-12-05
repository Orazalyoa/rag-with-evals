"""How many labelled questions would this benchmark need?

Every configuration in the ablation lands inside everyone else's confidence
interval. That is not a bug in the retriever, it is a property of a 51-question
test set. This script says how big the set would have to be before a given
improvement becomes detectable, by simulating paired runs.

Usage:  python scripts/power_analysis.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

BASE_RATE = 0.86
"""recall@5 of the current best configuration."""

EFFECTS = (0.02, 0.05, 0.10)
SIZES = (50, 100, 200, 400, 800)
SIMULATIONS = 2000
ALPHA = 0.05


def simulate_power(n: int, base: float, lift: float, seed: int = 20251205) -> float:
    """Share of simulated benchmarks where a McNemar-style test finds the lift.

    Models the paired setting: most questions are answered the same way by both
    systems, and only the discordant pairs carry information.
    """
    rng = random.Random(seed)
    improved = min(0.999, base + lift)
    detected = 0
    for _ in range(SIMULATIONS):
        only_variant = 0
        only_base = 0
        for _ in range(n):
            a = rng.random() < base
            b = rng.random() < improved
            if b and not a:
                only_variant += 1
            elif a and not b:
                only_base += 1
        discordant = only_variant + only_base
        if discordant == 0:
            continue
        # Normal approximation to the exact binomial sign test.
        expected = discordant / 2
        z = abs(only_variant - expected) / (discordant**0.5 / 2)
        if z > 1.96:
            detected += 1
    return detected / SIMULATIONS


def main() -> int:
    print(f"base recall@5 = {BASE_RATE:.2f}, alpha = {ALPHA}, {SIMULATIONS} simulations\n")
    header = "| questions | " + " | ".join(f"+{e:.0%}" for e in EFFECTS) + " |"
    print(header)
    print("|---" * (len(EFFECTS) + 1) + "|")
    for n in SIZES:
        cells = [f"{simulate_power(n, BASE_RATE, effect):.2f}" for effect in EFFECTS]
        print(f"| {n} | " + " | ".join(cells) + " |")
    print("\nRead: the cell is the probability of detecting that improvement at p < 0.05.")
    print("0.80 is the usual target.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
