#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from circuit_level_benchmark.benchmark import load_protocol, run_pipeline  # noqa: E402
from circuit_level_benchmark.core import load_code, sha256_json  # noqa: E402
from logical_error_benchmark.run_benchmark import resolve_target  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the post-search code-capacity and circuit-level qLDPC evaluation pipeline."
    )
    parser.add_argument("target", help="Code stem/node id or a direct .npz path")
    parser.add_argument(
        "--protocol",
        default=str(PACKAGE_DIR / "protocols" / "main.json"),
        help="Protocol JSON (default: protocols/main.json, the main runs of the paper)",
    )
    parser.add_argument("--distance", type=int, default=None, help="Certified/declared distance")
    parser.add_argument(
        "--results-root",
        default=str(PACKAGE_DIR / "results"),
        help="Output root",
    )
    parser.add_argument("--skip-code-capacity", action="store_true")
    parser.add_argument("--skip-monte-carlo", action="store_true")
    parser.add_argument("--workers", type=int, default=None, help="Override Monte Carlo worker processes")
    parser.add_argument("--batch-size", type=int, default=None, help="Override maximum shots per worker batch")
    parser.add_argument("--max-shots", type=int, default=None, help="Override maximum shots per task")
    parser.add_argument("--max-errors", type=int, default=None, help="Override logical failures required per task")
    return parser.parse_args()


def _apply_cli_overrides(protocol: dict, args: argparse.Namespace) -> dict:
    overrides = {
        "num_workers": args.workers,
        "max_batch_size": args.batch_size,
        "max_shots": args.max_shots,
        "max_errors": args.max_errors,
    }
    selected = {key: value for key, value in overrides.items() if value is not None}
    if not selected:
        return protocol
    protocol = dict(protocol)
    protocol["monte_carlo"] = {**protocol["monte_carlo"], **selected}
    protocol["cli_overrides"] = selected
    protocol["protocol_hash"] = sha256_json(
        {key: value for key, value in protocol.items() if key not in {"protocol_path", "protocol_hash"}}
    )
    return protocol


def main() -> int:
    args = _parse_args()
    direct = Path(args.target)
    if direct.is_file():
        code_path = direct
    else:
        code_path = resolve_target(REPO_ROOT / "dist_tool" / "codes", args.target)
    code = load_code(code_path)
    protocol = _apply_cli_overrides(load_protocol(args.protocol), args)
    summary = run_pipeline(
        code,
        protocol,
        results_root=args.results_root,
        distance=args.distance,
        skip_code_capacity=args.skip_code_capacity,
        skip_monte_carlo=args.skip_monte_carlo,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
