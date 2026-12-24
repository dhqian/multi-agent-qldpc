from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

from circuit_level_benchmark.benchmark import _repair_sinter_resume_file
from circuit_level_benchmark.core import (
    CodeData,
    Schedule,
    audit_code,
    bipartite_edge_coloring,
    canonical_logicals,
    compile_memory_circuit,
    css_schedule_order_violations,
    generic_schedule,
    load_code,
    validate_compiled_circuit,
)
from circuit_level_benchmark.distance import low_weight_harmful_fault_search
from circuit_level_benchmark.persistent_cpu import run_persistent_tasks
from qec_score import examples


def _code_data(tmp_path: Path, hx: np.ndarray, hz: np.ndarray, name: str = "code") -> CodeData:
    path = tmp_path / f"{name}.npz"
    np.savez(path, Hx=hx, Hz=hz)
    return load_code(path)


def test_bipartite_edge_coloring_uses_delta_layers_and_covers_edges():
    matrix = np.array(
        [
            [1, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 1, 0],
        ],
        dtype=np.uint8,
    )
    layers = bipartite_edge_coloring(matrix)
    delta = int(max(matrix.sum(axis=0).max(), matrix.sum(axis=1).max()))
    assert len(layers) == delta
    assert {edge for layer in layers for edge in layer} == {
        (int(row), int(col)) for row, col in np.argwhere(matrix)
    }
    for layer in layers:
        assert len({row for row, _ in layer}) == len(layer)
        assert len({col for _, col in layer}) == len(layer)


def test_computed_logicals_are_canonically_paired():
    hx, hz = examples.steane()
    lx, lz = canonical_logicals(hx, hz)
    assert lx.shape == lz.shape == (1, 7)
    assert np.array_equal((lx @ lz.T) & 1, np.eye(1, dtype=np.uint8))


def test_audit_and_generic_memory_circuit_are_deterministic(tmp_path: Path):
    pytest.importorskip("stim")
    hx, hz = examples.steane()
    code = _code_data(tmp_path, hx, hz, "steane")
    report = audit_code(code)
    assert report["n"] == 7
    assert report["k"] == 1
    assert report["css_commutes"]

    schedule = generic_schedule(code)
    assert schedule.depth == 8
    assert schedule.cnot_count == int(hx.sum() + hz.sum())
    for basis in ("X", "Z"):
        compiled = compile_memory_circuit(code, schedule, basis=basis, rounds=2, p=0.001)
        validation = validate_compiled_circuit(compiled, shots=4)
        assert validation["noiseless_detection_events"] == 0
        assert validation["noiseless_observable_flips"] == 0
        assert validation["dem_observables"] == 1


def test_css_ordering_parity_rejects_conflict_free_but_wrong_interleaving(tmp_path: Path):
    hx = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    hz = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    code = _code_data(tmp_path, hx, hz, "ordering")
    wrong = Schedule(
        name="wrong",
        layers=(
            (("X", 0, 0),),
            (("Z", 0, 0),),
            (("Z", 0, 1),),
            (("X", 0, 1),),
        ),
    )
    assert css_schedule_order_violations(code, wrong) == [(0, 0)]
    with pytest.raises(ValueError, match="CSS X/Z CNOT ordering"):
        compile_memory_circuit(code, wrong, basis="X", rounds=2, p=0.001)


def test_full_dem_weight_two_harmful_fault_is_found():
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel(
        """
        error(0.1) D0
        error(0.1) D0 L0
        """
    )
    result = low_weight_harmful_fault_search(dem, max_exact_weight=2)
    assert result["harmful_witness_weight"] == 2
    assert len(result["harmful_witness"]) == 2


def test_interrupted_sinter_csv_is_repaired(tmp_path: Path):
    sinter = pytest.importorskip("sinter")
    path = tmp_path / "resume.csv"
    stat = sinter.TaskStats(
        strong_id="abc",
        decoder="decoder",
        json_metadata={"p": 0.1},
        shots=10,
        errors=2,
        seconds=1,
    )
    path.write_text(sinter.CSV_HEADER + "\n" + stat.to_csv_line() + "\npartial,row", encoding="utf-8")
    assert _repair_sinter_resume_file(path) == 1
    parsed = sinter.read_stats_from_csv_files(io.StringIO(path.read_text(encoding="utf-8")))
    assert len(parsed) == 1
    assert parsed[0].shots == 10


def test_persistent_cpu_runner_reuses_resume_and_extends_shot_target(tmp_path: Path):
    pytest.importorskip("ldpc")
    hx, hz = examples.steane()
    code = _code_data(tmp_path, hx, hz, "persistent-steane")
    compiled = compile_memory_circuit(
        code,
        generic_schedule(code),
        basis="X",
        rounds=2,
        p=0.001,
    )
    circuit_path = tmp_path / "memory_x.stim"
    circuit_text = str(compiled.circuit)
    circuit_path.write_text(circuit_text, encoding="utf-8")
    dem_path = tmp_path / "memory_x.dem"
    dem_text = str(
        compiled.circuit.detector_error_model(
            decompose_errors=False,
            allow_gauge_detectors=False,
            approximate_disjoint_errors=False,
        )
    )
    dem_path.write_text(dem_text, encoding="utf-8")
    task = {
        "circuit_path": str(circuit_path),
        "dem_path": str(dem_path),
        "circuit_hash": hashlib.sha256(circuit_text.encode()).hexdigest(),
        "dem_hash": hashlib.sha256(dem_text.encode()).hexdigest(),
        "decoder": "bp_lsd_test",
        "decoder_config": {
            "kind": "bp_lsd",
            "max_iter": 5,
            "bp_method": "ms",
            "ms_scaling_factor": 0.625,
            "schedule": "parallel",
            "omp_thread_count": 1,
            "lsd_order": 0,
        },
        "metadata": {
            "code_id": code.code_id,
            "schedule": "generic",
            "basis": "X",
            "p": 0.001,
            "rounds": 2,
            "n": code.n,
            "k": code.k,
            "protocol_id": "test",
        },
    }
    monte_carlo = {
        "num_workers": 2,
        "max_shots": 2,
        "max_errors": None,
        "start_batch_size": 1,
        "max_batch_size": 2,
        "seed": 1234,
        "confidence_level": 0.95,
        "validate_corrections": True,
    }
    resume = tmp_path / "resume.json"
    first = run_persistent_tasks([task], monte_carlo=monte_carlo, resume_path=resume)
    assert first[0]["shots"] == 2
    assert first[0]["completed_batches"] == 2
    assert first[0]["invalid_corrections"] == 0

    monte_carlo["max_shots"] = 4
    second = run_persistent_tasks([task], monte_carlo=monte_carlo, resume_path=resume)
    assert second[0]["shots"] == 4
    assert second[0]["completed_batches"] == 3
    assert second[0]["next_batch_id"] == 3
