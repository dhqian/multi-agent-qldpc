import json
from pathlib import Path

import numpy as np

from dist_tool import compute_distance as cd


def _tiny_css():
    # [[3,1]] CSS code.  X support [0] and Z support [0,1] are nontrivial.
    Hx = np.array([[1, 1, 0]], dtype=np.uint8)
    Hz = np.array([[0, 0, 1]], dtype=np.uint8)
    return Hx, Hz


def _tiny_records(matrix_hash):
    return [
        {
            "kind": "logical", "code": "tiny", "matrix_hash": matrix_hash,
            "comp": "Z", "gen": 0, "solver": "gurobi", "weight": 2,
            "witness_support": [0, 1], "proven": True, "lower_bound": 2,
            "status_name": "OPTIMAL", "upper_bound_cap": None,
            "time_limit_s": 10, "solver_log": None, "model_file": None,
        },
        {
            "kind": "logical", "code": "tiny", "matrix_hash": matrix_hash,
            "comp": "X", "gen": 0, "solver": "gurobi", "weight": 1,
            "witness_support": [0], "proven": True, "lower_bound": 1,
            "status_name": "OPTIMAL", "upper_bound_cap": None,
            "time_limit_s": 10, "solver_log": None, "model_file": None,
        },
    ]


def test_direct_gf2_witness_validation():
    Hx, Hz = _tiny_css()
    assert cd.validate_logical_witness(Hx, Hz, "X", [0], 1)[0]
    assert cd.validate_logical_witness(Hx, Hz, "Z", [0, 1], 2)[0]
    assert not cd.validate_logical_witness(Hx, Hz, "X", [0, 1], 2)[0]
    assert not cd.validate_logical_witness(Hx, Hz, "Z", [2], 1)[0]


def test_selects_final_witness_independently_of_solver_basis():
    Hx, Hz = _tiny_css()
    matrix_hash = cd._code_hash(Hx, Hz)
    witness = cd._select_final_witness(
        "tiny", matrix_hash, Hx, Hz, _tiny_records(matrix_hash), 1)
    assert witness["component"] == "X"
    assert witness["support"] == [0]
    assert witness["verification"]["outside_stabilizer_rowspace"] is True


def test_self_contained_evidence_bundle_verifies_and_detects_tampering(tmp_path):
    Hx, Hz = _tiny_css()
    code_dir = tmp_path / "input"
    code_dir.mkdir()
    code_path = code_dir / "tiny.npz"
    np.savez(code_path, Hx=Hx, Hz=Hz)
    out_dir = tmp_path / "results" / "tiny"
    out_dir.mkdir(parents=True)
    cfg = dict(cd.CONFIG)
    cfg.update({
        "codes_dir": str(code_dir), "out_dir": str(tmp_path / "results"),
        "target": "tiny", "solver": "gurobi", "known_upper_bound": None,
        "save_solver_logs": False, "save_mps_models": False,
    })
    evidence, run_meta = cd._prepare_evidence_bundle(
        str(out_dir), "tiny", str(code_path), cfg, ["tiny"])
    matrix_hash = cd._code_hash(Hx, Hz)
    records = _tiny_records(matrix_hash)
    checkpoint = out_dir / "checkpoint.jsonl"
    for record in records:
        cd._append_checkpoint(str(checkpoint), record)
    verdict = {
        "code": "tiny", "valid": True, "n": 3, "k": 1,
        "d_lower": 1, "d_upper": 1, "exact": True,
        "all_logicals_proven": True, "solver": "gurobi",
        "known_upper_bound": None, "matrix_hash": matrix_hash,
        "proof_level": "gurobi_global_optimality",
        "independently_certified": False,
    }
    witness = cd._select_final_witness(
        "tiny", matrix_hash, Hx, Hz, records, 1)
    result_path = out_dir / "distances.jsonl"
    result_path.write_text(json.dumps(verdict) + "\n", encoding="utf-8")
    log_path = out_dir / "log.txt"
    log_path.write_text("test run\n", encoding="utf-8")
    cd._finalize_evidence_bundle(
        evidence, run_meta, verdict, witness, matrix_hash,
        str(checkpoint), str(result_path), str(log_path))

    ok, checks, errors = cd.verify_evidence_bundle(evidence)
    assert ok, errors
    assert any("logical witness" in check for check in checks)

    witness_path = Path(evidence) / "witness.json"
    tampered = json.loads(witness_path.read_text(encoding="utf-8"))
    tampered["support"] = [2]
    witness_path.write_text(json.dumps(tampered), encoding="utf-8")
    ok, _, errors = cd.verify_evidence_bundle(evidence)
    assert not ok
    assert any("mismatch" in error or "invalid logical witness" in error for error in errors)
