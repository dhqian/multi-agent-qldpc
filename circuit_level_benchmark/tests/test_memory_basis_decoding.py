from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from circuit_level_benchmark import benchmark
from circuit_level_benchmark.core import compile_memory_circuit, generic_schedule, load_code
from circuit_level_benchmark.persistent_cpu import detector_bases, restrict_to_detectors
from qec_score import examples


PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "protocols"


def _steane(tmp_path: Path):
    hx, hz = examples.steane()
    path = tmp_path / "steane.npz"
    np.savez(path, Hx=hx, Hz=hz)
    return load_code(path)


def test_restriction_drops_and_merges_columns():
    checks = csc_matrix(np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.uint8))
    observables = csc_matrix(np.array([[0, 0, 0, 1]], dtype=np.uint8))
    h, l, priors = restrict_to_detectors(checks, observables, [0.1, 0.2, 0.3, 0.4], np.array([0]))
    # Columns 0 and 1 both flip only detector 0; column 2 flips only the dropped detector.
    assert h.toarray().tolist() == [[1, 0]]
    assert l.toarray().tolist() == [[0, 1]]
    assert priors == pytest.approx([0.1 * 0.8 + 0.2 * 0.9, 0.4])


@pytest.mark.parametrize("memory", ["X", "Z"])
@pytest.mark.parametrize("pauli,flagged", [("X_ERROR", "Z"), ("Z_ERROR", "X")])
def test_detector_bases_match_the_checks_that_see_an_error(tmp_path: Path, memory, pauli, flagged):
    import stim

    code = _steane(tmp_path)
    clean = compile_memory_circuit(code, generic_schedule(code), basis=memory, rounds=3, p=0.0).circuit
    circuit, inserted = stim.Circuit(), False
    for instruction in clean:
        circuit.append(instruction)
        if not inserted and instruction.name == "M":  # end of round 0: data qubit 0 fails afterwards
            circuit.append(pauli, [0], 1.0)
            inserted = True
    fired = np.flatnonzero(circuit.compile_detector_sampler().sample(1)[0])
    bases = detector_bases(circuit)
    assert len(bases) == circuit.num_detectors
    assert fired.size and {bases[i] for i in fired} == {flagged}


def test_release_protocols_decode_on_memory_basis_detectors():
    main = benchmark.load_protocol(PROTOCOL_DIR / "main.json")
    crosscheck = benchmark.load_protocol(PROTOCOL_DIR / "crosscheck.json")
    assert [spec["kind"] for spec in benchmark._decoder_specs(main).values()] == ["bp_lsd"]
    assert [spec["kind"] for spec in benchmark._decoder_specs(crosscheck).values()] == ["bp_osd0"]
    for protocol in (main, crosscheck):
        assert all(spec["detectors"] == "memory_basis"
                   for spec in benchmark._decoder_specs(protocol).values())
        with pytest.raises(ValueError, match="persistent_cpu"):
            benchmark._decoder_map(protocol)


def test_memory_basis_cpu_sampling(tmp_path: Path):
    pytest.importorskip("ldpc")
    code = _steane(tmp_path)
    protocol = copy.deepcopy(benchmark.load_protocol(PROTOCOL_DIR / "main.json"))
    protocol["protocol_id"] += "-test-only"
    protocol["p_values"] = [0.002, 0.005]
    protocol["monte_carlo"].update(
        num_workers=2, max_shots=4, max_errors=None, start_batch_size=2, max_batch_size=2
    )
    (tmp_path / "circuits" / "smt_global").mkdir(parents=True)
    rows = benchmark._task_rows(
        code=code, protocol=protocol, schedules={"smt_global": generic_schedule(code)},
        rounds=3, output_dir=tmp_path,
    )
    # BP-LSD-0 at both p, both bases.
    assert len(rows) == 4
    assert all(row["shots"] == 4 and row["invalid_corrections"] == 0 for row in rows)
