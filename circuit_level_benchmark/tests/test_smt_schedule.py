from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from circuit_level_benchmark.core import (
    compile_memory_circuit,
    generic_schedule,
    load_code,
    schedule_from_json,
    validate_compiled_circuit,
    validate_css_schedule_order,
    validate_schedule,
)
from qec_score import examples


def _code_data(tmp_path: Path, hx: np.ndarray, hz: np.ndarray, name: str = "code"):
    path = tmp_path / f"{name}.npz"
    np.savez(path, Hx=hx, Hz=hz)
    return load_code(path)


def test_smt_schedule_on_steane_beats_generic_and_compiles(tmp_path: Path):
    pytest.importorskip("ortools")
    pytest.importorskip("stim")
    from circuit_level_benchmark.smt_schedule import depth_lower_bound, solve_smt_schedule

    hx, hz = examples.steane()
    code = _code_data(tmp_path, hx, hz, "steane")
    schedule, summary = solve_smt_schedule(
        code, seed=20260805, workers=4, max_seconds_per_step=60.0, log=lambda *_: None
    )
    assert schedule is not None
    validate_schedule(code, schedule)
    validate_css_schedule_order(code, schedule)
    generic = generic_schedule(code)
    assert depth_lower_bound(code) <= schedule.depth < generic.depth
    assert schedule.cnot_count == generic.cnot_count  # same Tanner edges, fewer layers
    assert summary["available"] and summary["winner_schedule"]

    # The interleaved schedule must still produce a deterministic memory circuit.
    for basis in ("X", "Z"):
        compiled = compile_memory_circuit(code, schedule, basis=basis, rounds=2, p=0.001)
        validation = validate_compiled_circuit(compiled, shots=4)
        assert validation["noiseless_detection_events"] == 0
        assert validation["noiseless_observable_flips"] == 0

    # Round-trip through the cache JSON representation.
    restored = schedule_from_json(summary["winner_schedule"])
    assert restored.layers == schedule.layers
