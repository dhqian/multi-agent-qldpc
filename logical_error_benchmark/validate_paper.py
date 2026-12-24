#!/usr/bin/env python
"""Validate a completed run against Fig. 3(b) of arXiv:2606.24808v1.

The paper does not publish raw Monte-Carlo counts.  The reference counts below
were recovered from the marker centres in the vector PDF using

    epsilon_L = 1 - (1 - p_block)**(1/k),  shots = 1_000_000.

They are therefore *digitized reference data*, not author-supplied raw data.
Low-count points are recoverable to the nearest event; high-count points have
small PDF-coordinate rounding uncertainty that is negligible compared with
their Monte-Carlo standard deviation.

The validator checks the exact matrices and the complete simulation protocol,
then uses a two-sided Fisher exact test with Holm correction to compare two
independent binomial experiments.  Exact equality of random failure counts is
neither required nor expected.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from scipy.stats import fisher_exact


PAPER_ID = "arXiv:2606.24808v1"
PAPER_FIGURE = "Fig. 3(b)"
PAPER_SHOTS = 1_000_000
FAMILYWISE_ALPHA = 0.01

# Matrix hashes freeze the precise Hx/Hz representatives used by this tool.
# They correspond to the Bravyi et al. BB polynomials in qec_score/examples.py.
BENCHMARK_MATRIX_HASHES = {
    "bb_144": "80e2e8b96e6d94bf4b88c11844fbf10af28c31db7f856b550261e8f3416dc138",
    "bb_288": "0b1f40860a3b1dab45b3db9a2a263c9d308268a229faf1b3398bfbb57f505972",
    "bb_360": "67306a7058a9e1a33227d4b769f36582f36d80ff7db3fdb7deff403abc7a4cbd",
}

# Approximate block-failure counts recovered from the published vector figure.
# Points whose central value is zero and therefore absent from the log plot are
# deliberately omitted; the paper does not provide enough information to infer
# an exact count for them beyond "zero or below the plotting range".
PAPER_BLOCK_FAILURES = {
    "bb_144": {
        0.02: 20,
        0.03: 196,
        0.04: 1_430,
        0.05: 5_814,
        0.06: 18_609,
        0.07: 45_797,
        0.08: 93_691,
        0.09: 167_310,
        0.10: 262_442,
    },
    "bb_288": {
        0.04: 16,
        0.05: 258,
        0.06: 1_972,
        0.07: 9_629,
        0.08: 34_239,
        0.09: 90_652,
        0.10: 188_139,
    },
    "bb_360": {
        0.05: 75,
        0.06: 787,
        0.07: 5_117,
        0.08: 21_646,
        0.09: 68_110,
        0.10: 162_950,
    },
}


def _same_float(actual: Any, expected: float, tolerance: float = 1e-12) -> bool:
    try:
        return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=tolerance)
    except (TypeError, ValueError):
        return False


def _protocol_issues(protocol: dict[str, Any]) -> list[str]:
    """Return deviations from the implementation profile tested against Fig. 3."""
    issues: list[str] = []
    decoder = protocol.get("decoder", {})
    exact = {
        "noise_model": "code-capacity depolarizing",
        "pauli_probabilities": "I=1-p, X=p/3, Y=p/3, Z=p/3",
        "x_z_decoding": "independent",
        "p_values": [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
        "shots_per_point": PAPER_SHOTS,
        "confidence_level": 0.95,
    }
    decoder_exact = {
        "library": "ldpc.BpOsdDecoder",
        "ldpc_version": "2.4.1",
        "bp_method": "minimum_sum",
        "bp_schedule": "parallel",
        "bp_max_iter": 5000,
        "osd_method": "osd_cs",
        "osd_order": 4,
    }
    for key, expected in exact.items():
        if protocol.get(key) != expected:
            issues.append(f"protocol.{key}: expected {expected!r}, got {protocol.get(key)!r}")
    for key, expected in decoder_exact.items():
        if decoder.get(key) != expected:
            issues.append(f"protocol.decoder.{key}: expected {expected!r}, got {decoder.get(key)!r}")
    for key, expected in (("ms_scaling_factor", 1.0), ("bp_prior_factor", 2.0 / 3.0)):
        if not _same_float(decoder.get(key), expected):
            issues.append(f"protocol.decoder.{key}: expected {expected!r}, got {decoder.get(key)!r}")
    return issues


def _holm_rejections(p_values: list[float], alpha: float) -> list[bool]:
    """Holm step-down family-wise error control."""
    rejected = [False] * len(p_values)
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    for rank, index in enumerate(order):
        threshold = alpha / (len(p_values) - rank)
        if p_values[index] > threshold:
            break
        rejected[index] = True
    return rejected


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    protocol = payload.get("protocol", {})
    issues = _protocol_issues(protocol)

    codes = {str(code.get("code_id")): code for code in payload.get("codes", [])}
    for code_id, expected_hash in BENCHMARK_MATRIX_HASHES.items():
        code = codes.get(code_id)
        if code is None:
            issues.append(f"missing benchmark matrix metadata: {code_id}")
        elif code.get("code_hash") != expected_hash:
            issues.append(
                f"{code_id} matrix hash mismatch: expected {expected_hash}, "
                f"got {code.get('code_hash')}"
            )

    rows_by_key: dict[tuple[str, float], dict[str, Any]] = {}
    for row in payload.get("rows", []):
        try:
            key = (str(row["code_id"]), round(float(row["p"]), 12))
        except (KeyError, TypeError, ValueError):
            continue
        rows_by_key[key] = row

    comparisons: list[dict[str, Any]] = []
    for code_id, points in PAPER_BLOCK_FAILURES.items():
        for p, paper_failures in points.items():
            row = rows_by_key.get((code_id, round(p, 12)))
            if row is None:
                issues.append(f"missing result row: {code_id} p={p:.2f}")
                continue
            shots = int(row["shots"])
            failures = int(row["failures_block"])
            if not (0 <= failures <= shots):
                issues.append(
                    f"invalid count: {code_id} p={p:.2f}, failures={failures}, shots={shots}"
                )
                continue
            _, p_value = fisher_exact(
                [
                    [failures, shots - failures],
                    [paper_failures, PAPER_SHOTS - paper_failures],
                ],
                alternative="two-sided",
            )
            comparisons.append(
                {
                    "code_id": code_id,
                    "p": p,
                    "our_failures": failures,
                    "our_shots": shots,
                    "our_block_rate": failures / shots,
                    "paper_digitized_failures": paper_failures,
                    "paper_shots": PAPER_SHOTS,
                    "paper_digitized_block_rate": paper_failures / PAPER_SHOTS,
                    "fisher_two_sided_p": float(p_value),
                }
            )

    rejections = _holm_rejections(
        [row["fisher_two_sided_p"] for row in comparisons], FAMILYWISE_ALPHA
    )
    for row, rejected in zip(comparisons, rejections, strict=True):
        row["holm_reject"] = rejected

    statistically_compatible = bool(comparisons) and not any(rejections)
    complete = len(comparisons) == sum(len(points) for points in PAPER_BLOCK_FAILURES.values())
    passed = not issues and complete and statistically_compatible
    return {
        "paper": PAPER_ID,
        "figure": PAPER_FIGURE,
        "reference_kind": "digitized vector-figure marker centres; not author raw data",
        "familywise_alpha": FAMILYWISE_ALPHA,
        "protocol_and_matrix_issues": issues,
        "complete_reference_coverage": complete,
        "statistically_compatible": statistically_compatible,
        "passed": passed,
        "comparisons": comparisons,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json", type=Path, help="logical_error_results.json from a completed run")
    parser.add_argument(
        "--output",
        type=Path,
        help="validation report path (default: paper_validation.json beside results)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    results_path = args.results_json.expanduser().resolve()
    with results_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    report = validate_payload(payload)
    output = (args.output or results_path.with_name("paper_validation.json")).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    status = "PASS" if report["passed"] else "FAIL"
    rejected = sum(row["holm_reject"] for row in report["comparisons"])
    print(f"{status}: {PAPER_ID} {PAPER_FIGURE} reproduction check")
    print(f"  compared points : {len(report['comparisons'])}")
    print(f"  rejected points : {rejected} (Holm family-wise alpha={FAMILYWISE_ALPHA})")
    print(f"  protocol issues : {len(report['protocol_and_matrix_issues'])}")
    for issue in report["protocol_and_matrix_issues"]:
        print(f"    - {issue}")
    print(f"  report          : {output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
