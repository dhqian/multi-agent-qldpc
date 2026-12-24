#!/usr/bin/env python
"""CP-SAT globally interleaved syndrome-extraction scheduling.

Implements the three scheduling constraints of Zhang et al., arXiv:2603.21499
(Auto-Stabilizer-Check) with Google OR-Tools CP-SAT:

1. unique occupation: every data qubit and every check ancilla participates in
   at most one CNOT per tick;
2. edge integrality: every Tanner edge is scheduled exactly once;
3. X-Z commutativity: for every overlapping X/Z check pair, the number of
   shared data qubits where the X CNOT precedes the Z CNOT is even -- the
   identical condition enforced by core.css_schedule_order_violations.

Depth is minimized by iterating Tmax upward from the Tanner-graph degree lower
bound; the first satisfiable Tmax wins, and INFEASIBLE at smaller Tmax proves
no shallower circuit exists. Protocol discipline: a single solve with frozen
parameters per code; the ASC paper's LER-based "trial-and-selection" circuit
filter is deliberately NOT implemented (no selection on results).

Solutions are cached under circuit_level_benchmark/schedules/ keyed by the
code's matrix hash, so production machines replay the frozen schedule without
OR-Tools; every load re-validates through core.validate_schedule and
core.validate_css_schedule_order.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from circuit_level_benchmark.core import (  # noqa: E402
    CodeData,
    Edge,
    Schedule,
    generic_schedule,
    load_code,
    schedule_from_json,
    schedule_to_json,
    validate_css_schedule_order,
    validate_schedule,
    write_json,
)

SHARED_SCHEDULE_DIR = PACKAGE_DIR / "schedules"

_STATUS_NAMES = {}


def _status_name(status: int) -> str:
    if not _STATUS_NAMES:
        from ortools.sat.python import cp_model

        _STATUS_NAMES.update(
            {
                cp_model.OPTIMAL: "OPTIMAL",
                cp_model.FEASIBLE: "FEASIBLE",
                cp_model.INFEASIBLE: "INFEASIBLE",
                cp_model.MODEL_INVALID: "MODEL_INVALID",
                cp_model.UNKNOWN: "UNKNOWN",
            }
        )
    return _STATUS_NAMES.get(status, str(status))


def _edges(code: CodeData) -> list[Edge]:
    edges: list[Edge] = []
    for sector, matrix in (("X", code.hx), ("Z", code.hz)):
        for r, c in np.argwhere(matrix):
            edges.append((sector, int(r), int(c)))
    return edges


def depth_lower_bound(code: CodeData) -> int:
    row_max = max(int(code.hx.sum(axis=1).max()), int(code.hz.sum(axis=1).max()))
    col_max = int((code.hx.sum(axis=0) + code.hz.sum(axis=0)).max())
    return max(row_max, col_max)


def _solve_fixed_depth(
    code: CodeData,
    edges: list[Edge],
    tmax: int,
    *,
    seed: int,
    workers: int,
    max_seconds: float,
    memory_mb: int = 5500,
    verbose: bool = False,
) -> tuple[str, Schedule | None, float]:
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    tick = {edge: model.NewIntVar(0, tmax - 1, f"t_{edge[0]}{edge[1]}_{edge[2]}") for edge in edges}

    by_ancilla: dict[tuple[str, int], list[Edge]] = {}
    by_data: dict[int, list[Edge]] = {}
    for edge in edges:
        by_ancilla.setdefault((edge[0], edge[1]), []).append(edge)
        by_data.setdefault(edge[2], []).append(edge)
    for group in by_ancilla.values():
        if len(group) > 1:
            model.AddAllDifferent([tick[e] for e in group])
    for group in by_data.values():
        if len(group) > 1:
            model.AddAllDifferent([tick[e] for e in group])

    # X-Z commutativity parity (identical to core.css_schedule_order_violations).
    always_true = model.NewBoolVar("const_true")
    model.Add(always_true == 1)
    x_rows = [set(int(v) for v in np.flatnonzero(code.hx[i])) for i in range(code.hx.shape[0])]
    z_rows = [set(int(v) for v in np.flatnonzero(code.hz[j])) for j in range(code.hz.shape[0])]
    for i, x_support in enumerate(x_rows):
        for j, z_support in enumerate(z_rows):
            shared = x_support & z_support
            if not shared:
                continue
            indicators = []
            for q in sorted(shared):
                before = model.NewBoolVar(f"x{i}_z{j}_q{q}")
                model.Add(tick[("X", i, q)] < tick[("Z", j, q)]).OnlyEnforceIf(before)
                model.Add(tick[("X", i, q)] > tick[("Z", j, q)]).OnlyEnforceIf(before.Not())
                indicators.append(before)
            # XOR(indicators + TRUE) is odd  <=>  XOR(indicators) is even.
            model.AddBoolXOr(indicators + [always_true])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(max_seconds)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    # Abort gracefully (UNKNOWN) instead of being OOM-killed on shared machines.
    solver.parameters.max_memory_in_mb = int(memory_mb)
    if verbose:
        solver.parameters.log_search_progress = True
    started = time.perf_counter()
    status = solver.Solve(model)
    wall = time.perf_counter() - started
    name = _status_name(status)
    if name not in ("OPTIMAL", "FEASIBLE"):
        return name, None, wall

    used_ticks = sorted({solver.Value(tick[edge]) for edge in edges})
    renumber = {value: index for index, value in enumerate(used_ticks)}
    layers: list[list[Edge]] = [[] for _ in renumber]
    for edge in edges:
        layers[renumber[solver.Value(tick[edge])]].append(edge)
    schedule = Schedule(
        name="smt_global_interleaved",
        layers=tuple(tuple(sorted(layer)) for layer in layers),
        metadata={
            "solver": "ortools-cpsat",
            "constraint_source": "arXiv:2603.21499 (ASC) constraints 1-3",
            "tmax": tmax,
            "seed": seed,
            "workers": workers,
            "status": name,
        },
    )
    validate_schedule(code, schedule)
    validate_css_schedule_order(code, schedule)
    return name, schedule, wall


def _flush_print(*args: Any, **kwargs: Any) -> None:
    print(*args, flush=True, **kwargs)


def solve_smt_schedule(
    code: CodeData,
    *,
    seed: int,
    workers: int,
    max_seconds_per_step: float,
    memory_mb: int = 5500,
    tmax_start: int | None = None,
    tmax_stop: int | None = None,
    verbose: bool = False,
    log=_flush_print,
) -> tuple[Schedule | None, dict[str, Any]]:
    """Iterate Tmax from the degree lower bound to the generic depth."""
    import ortools

    edges = _edges(code)
    lower = depth_lower_bound(code)
    fallback = generic_schedule(code)
    trace: list[dict[str, Any]] = []
    winner: Schedule | None = None
    proven_optimal = False
    first = lower if tmax_start is None else max(int(tmax_start), lower)
    last = fallback.depth if tmax_stop is None else min(int(tmax_stop), fallback.depth)
    for tmax in range(first, last + 1):
        log(f"[smt] {code.code_id}: trying depth {tmax} (lb={lower}, generic={fallback.depth})")
        status, schedule, wall = _solve_fixed_depth(
            code,
            edges,
            tmax,
            seed=seed,
            workers=workers,
            max_seconds=max_seconds_per_step,
            memory_mb=memory_mb,
            verbose=verbose,
        )
        trace.append({"tmax": tmax, "status": status, "wall_seconds": round(wall, 2)})
        log(f"[smt] {code.code_id}: depth {tmax} -> {status} ({wall:.1f}s)")
        if schedule is not None:
            winner = schedule
            proven_optimal = all(step["status"] == "INFEASIBLE" for step in trace[:-1])
            break
    if winner is not None and (first > lower):
        # A depth range that skips levels can never certify optimality.
        proven_optimal = False
    summary = {
        "matrix_hash": code.matrix_hash,
        "code_id": code.code_id,
        "solver": {
            "engine": "ortools-cpsat",
            "ortools_version": getattr(ortools, "__version__", "unknown"),
            "seed": seed,
            "workers": workers,
            "max_seconds_per_step": max_seconds_per_step,
            "max_memory_in_mb": memory_mb,
        },
        "depth_lower_bound": lower,
        "generic_depth_fallback": fallback.depth,
        "trace": trace,
        "available": winner is not None,
        "depth": winner.depth if winner else None,
        "proven_depth_optimal": proven_optimal if winner else False,
        "selection_rule": (
            "single deterministic-parameter CP-SAT solve; first satisfiable depth wins; "
            "no LER-based circuit selection"
        ),
        "winner_schedule": schedule_to_json(winner) if winner else None,
    }
    return winner, summary


def shared_cache_path(code: CodeData) -> Path:
    return SHARED_SCHEDULE_DIR / f"{code.code_id}.smt.json"


def load_cached_schedule(code: CodeData, path: Path) -> tuple[Schedule | None, dict[str, Any] | None]:
    """Load and re-validate a frozen schedule; returns (None, None) on any mismatch."""
    if not path.is_file():
        return None, None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("matrix_hash") != code.matrix_hash or not summary.get("winner_schedule"):
            return None, None
        schedule = schedule_from_json(summary["winner_schedule"])
        validate_schedule(code, schedule)
        validate_css_schedule_order(code, schedule)
        return schedule, summary
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None, None


def obtain_schedule(
    code: CodeData,
    *,
    seed: int,
    workers: int,
    max_seconds_per_step: float,
    log=print,
) -> tuple[Schedule | None, dict[str, Any]]:
    """Shared-cache-first lookup used by the pipeline; solves only on cache miss."""
    cached, summary = load_cached_schedule(code, shared_cache_path(code))
    if cached is not None and summary is not None:
        summary = {**summary, "cache_hit": True}
        return cached, summary
    schedule, summary = solve_smt_schedule(
        code, seed=seed, workers=workers, max_seconds_per_step=max_seconds_per_step, log=log
    )
    if schedule is not None:
        SHARED_SCHEDULE_DIR.mkdir(parents=True, exist_ok=True)
        write_json(shared_cache_path(code), summary)
    return schedule, {**summary, "cache_hit": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="code stem in dist_tool/codes or a direct .npz path")
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--step-seconds", type=float, default=1800.0)
    parser.add_argument("--memory-mb", type=int, default=5500)
    parser.add_argument("--tmax-start", type=int, default=None, help="first depth to try (skip lower levels)")
    parser.add_argument("--tmax-stop", type=int, default=None, help="last depth to try")
    parser.add_argument("--verbose-solver", action="store_true", help="stream CP-SAT search logs")
    parser.add_argument("--no-cache-write", action="store_true", help="do not overwrite the shared cache")
    parser.add_argument("--force", action="store_true", help="re-solve even if a valid cache exists")
    args = parser.parse_args()

    direct = Path(args.target)
    if direct.is_file():
        code_path = direct
    else:
        # Self-contained stem lookup so the solver runs on machines that only
        # carry circuit_level_benchmark + qec_score + dist_tool/codes.
        candidates = [
            p
            for p in sorted((REPO_ROOT / "dist_tool" / "codes").glob("*.npz"))
            if p.stem == args.target or p.stem.startswith(args.target)
        ]
        exact = [p for p in candidates if p.stem == args.target]
        if exact:
            candidates = exact
        if len(candidates) != 1:
            raise SystemExit(
                f"target {args.target!r}: expected exactly one match in dist_tool/codes, "
                f"got {[p.name for p in candidates]}"
            )
        code_path = candidates[0]
    code = load_code(code_path)

    if not args.force:
        cached, summary = load_cached_schedule(code, shared_cache_path(code))
        if cached is not None:
            print(f"{code.code_id}: cached schedule depth={cached.depth} (use --force to re-solve)")
            return 0
    schedule, summary = solve_smt_schedule(
        code,
        seed=args.seed,
        workers=args.workers,
        max_seconds_per_step=args.step_seconds,
        memory_mb=args.memory_mb,
        tmax_start=args.tmax_start,
        tmax_stop=args.tmax_stop,
        verbose=args.verbose_solver,
    )
    if schedule is None:
        print(f"{code.code_id}: NO schedule found (trace: {summary['trace']})")
        return 1
    if args.no_cache_write:
        print(f"{code.code_id}: depth={schedule.depth} (cache write skipped)")
        return 0
    existing, existing_summary = load_cached_schedule(code, shared_cache_path(code))
    if existing is not None and existing.depth <= schedule.depth:
        print(
            f"{code.code_id}: keeping existing cache depth={existing.depth} "
            f"(new solve depth={schedule.depth} is not shallower)"
        )
        return 0
    SHARED_SCHEDULE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(shared_cache_path(code), summary)
    print(
        f"{code.code_id}: depth={schedule.depth} proven_optimal={summary['proven_depth_optimal']} "
        f"cached at {shared_cache_path(code)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
