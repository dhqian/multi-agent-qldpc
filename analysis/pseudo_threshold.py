"""Code-capacity pseudo-thresholds (Methods, "Code-capacity simulations"; Extended Data Table 2).

    python analysis/pseudo_threshold.py <counts.csv> [code_id ...]

<counts.csv> is either logical_error_results.csv written by logical_error_benchmark/run_benchmark.py
or 05_decoding_data/code_capacity_counts.csv of the data repository (both have the columns code_id,
p and p_block). For each code, p* solves p_block(p*) = p*, with log p_block interpolated linearly in p
between the two adjacent simulated points that bracket the crossing.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict

from scipy.optimize import brentq


def pseudo_threshold(points: list[tuple[float, float]]) -> tuple[float, tuple[float, float]]:
    """points: (p, p_block) sorted by p. Returns p* and its bracket."""
    brackets = [(a, b) for a, b in zip(points, points[1:]) if a[1] < a[0] and b[1] >= b[0]]
    if len(brackets) != 1 or brackets[0][0][1] <= 0:
        raise ValueError(f"expected one crossing bracket with p_block > 0, found {len(brackets)}")
    (pa, fa), (pb, fb) = brackets[0]

    def residual(p: float) -> float:
        t = (p - pa) / (pb - pa)
        return math.exp((1 - t) * math.log(fa) + t * math.log(fb)) - p

    return float(brentq(residual, pa, pb, xtol=1e-14)), (pa, pb)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rows = defaultdict(list)
    with open(sys.argv[1], encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["code_id"]].append((float(row["p"]), float(row["p_block"])))
    wanted = sys.argv[2:] or sorted(rows)
    for code_id in wanted:
        points = sorted(rows[code_id])
        try:
            estimate, (pa, pb) = pseudo_threshold(points)
            print(f"{code_id}: p* = {100 * estimate:.2f}% (bracket {pa:g}-{pb:g})")
        except ValueError as exc:
            print(f"{code_id}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
