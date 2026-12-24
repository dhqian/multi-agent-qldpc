from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from circuit_level_benchmark.benchmark import _protocol_idle_factor
from circuit_level_benchmark.core import (
    compile_memory_circuit,
    generic_schedule,
    load_code,
)
from qec_score import examples

REPO_ROOT = Path(__file__).resolve().parents[2]


def _code_data(tmp_path: Path, hx: np.ndarray, hz: np.ndarray, name: str = "code"):
    path = tmp_path / f"{name}.npz"
    np.savez(path, Hx=hx, Hz=hz)
    return load_code(path)


def test_idle_factor_zero_is_byte_identical_to_default(tmp_path: Path):
    pytest.importorskip("stim")
    hx, hz = examples.steane()
    code = _code_data(tmp_path, hx, hz, "steane")
    schedule = generic_schedule(code)
    default = compile_memory_circuit(code, schedule, basis="X", rounds=2, p=0.002)
    explicit = compile_memory_circuit(
        code, schedule, basis="X", rounds=2, p=0.002, idle_noise_factor=0.0
    )
    assert str(default.circuit) == str(explicit.circuit)
    assert default.metrics["stim_circuit_hash"] == explicit.metrics["stim_circuit_hash"]
    assert default.metrics["idle_noise_factor"] == 0.0
    assert default.metrics["idle_noise_p"] == 0.0


def test_idle_noise_targets_exact_complement_of_each_layer(tmp_path: Path):
    pytest.importorskip("stim")
    hx, hz = examples.steane()
    code = _code_data(tmp_path, hx, hz, "steane")
    schedule = generic_schedule(code)
    rounds, p, factor = 2, 0.02, 0.1
    compiled = compile_memory_circuit(
        code, schedule, basis="Z", rounds=rounds, p=p, idle_noise_factor=factor
    )
    n, mx, mz = code.n, code.hx.shape[0], code.hz.shape[0]
    all_qubits = set(range(n + mx + mz))

    instructions = list(compiled.circuit)
    idle_events = 0
    for index, inst in enumerate(instructions):
        if inst.name != "CX":
            continue
        cx_targets = {t.value for t in inst.targets_copy()}
        dep2 = instructions[index + 1]
        assert dep2.name == "DEPOLARIZE2"
        idle = instructions[index + 2]
        assert idle.name == "DEPOLARIZE1"
        assert idle.gate_args_copy()[0] == pytest.approx(factor * p)
        assert {t.value for t in idle.targets_copy()} == all_qubits - cx_targets
        idle_events += 1
    assert idle_events == schedule.depth * rounds

    # Metrics must record the idle exposure independently recomputed here.
    expected_slots = sum(
        len(all_qubits) - 2 * len(layer) for layer in schedule.layers
    )
    assert compiled.metrics["idle_qubit_slots_per_round"] == expected_slots
    assert compiled.metrics["idle_noise_factor"] == factor

    # Idle channels must not break detector determinism or DEM construction.
    from circuit_level_benchmark.core import validate_compiled_circuit

    validation = validate_compiled_circuit(compiled, shots=4)
    assert validation["noiseless_detection_events"] == 0
    assert validation["noiseless_observable_flips"] == 0


def test_idle_noise_increases_dem_probability_mass(tmp_path: Path):
    """Idle channels may merge into existing DEM symptom classes (Stim combines
    identical-signature errors), so the mechanism count need not grow; the
    total error probability mass strictly must."""
    pytest.importorskip("stim")
    hx, hz = examples.steane()
    code = _code_data(tmp_path, hx, hz, "steane")
    schedule = generic_schedule(code)

    def dem_probability_sum(factor: float) -> float:
        compiled = compile_memory_circuit(
            code, schedule, basis="X", rounds=2, p=0.001, idle_noise_factor=factor
        )
        dem = compiled.circuit.detector_error_model(
            decompose_errors=False,
            allow_gauge_detectors=False,
            approximate_disjoint_errors=False,
        )
        return sum(
            inst.args_copy()[0] for inst in dem.flattened() if inst.type == "error"
        )

    assert dem_probability_sum(0.1) > dem_probability_sum(0.0)


def test_protocol_idle_factor_reading():
    assert _protocol_idle_factor({"noise_model": "huang_uniform_circuit_depolarizing_no_idle"}) == 0.0
    assert _protocol_idle_factor({"noise_model": "idle_0.1p", "idle_noise_factor": 0.1}) == 0.1
    with pytest.raises(ValueError, match="no-idle"):
        _protocol_idle_factor({"noise_model": "foo_no_idle", "idle_noise_factor": 0.1})
    with pytest.raises(ValueError, match="non-negative"):
        _protocol_idle_factor({"idle_noise_factor": -0.5})


def test_negative_idle_factor_rejected(tmp_path: Path):
    pytest.importorskip("stim")
    hx, hz = examples.steane()
    code = _code_data(tmp_path, hx, hz, "steane")
    with pytest.raises(ValueError, match="idle_noise_factor"):
        compile_memory_circuit(
            code, generic_schedule(code), basis="X", rounds=2, p=0.001, idle_noise_factor=-0.1
        )
