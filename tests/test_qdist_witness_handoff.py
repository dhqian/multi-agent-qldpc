import json

import numpy as np
import pytest

from dist_tool import compute_distance as common


def _tiny_css():
    # [[3,1]]: d_X=1 with X support [0], d_Z=2 with Z support [0,1].
    Hx = np.array([[1, 1, 0]], dtype=np.uint8)
    Hz = np.array([[0, 0, 1]], dtype=np.uint8)
    return Hx, Hz


def _write_qdist_result(root, Hx, Hz):
    matrix_hash = common._code_hash(Hx, Hz)
    sources = {
        "X": ("runs/i100_g10_m1/X/seed_7/result.json", 1, [0]),
        "Z": ("runs/i100_g10_m1/Z/seed_7/result.json", 2, [0, 1]),
    }
    upper_bounds = {}
    for component, (relative, weight, support) in sources.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "method": "QDistEvol",
            "code": "tiny",
            "matrix_hash": matrix_hash,
            "component": component,
            "weight": weight,
            "support": support,
            "witness_valid": True,
        }), encoding="utf-8")
        upper_bounds[component] = {
            "d_upper": weight,
            "seed": 7,
            "source_result": relative,
        }
    (root / "result.json").write_text(json.dumps({
        "method": "QDistEvol",
        "code": "tiny",
        "matrix_hash": matrix_hash,
        "d_upper": 1,
        "upper_bounds": upper_bounds,
    }), encoding="utf-8")
    return root / "result.json"


def test_loads_and_revalidates_both_qdist_component_witnesses(tmp_path):
    Hx, Hz = _tiny_css()
    summary = _write_qdist_result(tmp_path, Hx, Hz)

    witnesses = common.load_qdist_component_witnesses(
        summary, Hx, Hz, expected_code="tiny")

    assert witnesses["X"]["weight"] == 1
    assert witnesses["X"]["support"] == [0]
    assert witnesses["Z"]["weight"] == 2
    assert witnesses["Z"]["support"] == [0, 1]
    assert witnesses["X"]["support_fingerprint"]
    assert witnesses["Z"]["source_result_sha256"]


def test_qdist_handoff_rejects_wrong_matrix(tmp_path):
    Hx, Hz = _tiny_css()
    summary = _write_qdist_result(tmp_path, Hx, Hz)
    changed_hz = Hz.copy()
    changed_hz[0, 0] = 1

    with pytest.raises(ValueError, match="matrix hash"):
        common.load_qdist_component_witnesses(
            summary, Hx, changed_hz, expected_code="tiny")


def test_per_logical_start_is_used_only_for_compatible_parity(tmp_path):
    Hx, Hz = _tiny_css()
    summary = _write_qdist_result(tmp_path, Hx, Hz)
    witnesses = common.load_qdist_component_witnesses(
        summary, Hx, Hz, expected_code="tiny")
    lx, lz = common.css_logicals(Hx, Hz)

    assert common._compatible_initial_support(
        Hx, lx[0], witnesses["Z"], 2) == [0, 1]
    assert common._compatible_initial_support(
        Hz, lz[0], witnesses["X"], 1) == [0]
    assert common._compatible_initial_support(
        Hz, np.zeros(3, dtype=np.uint8), witnesses["X"], 1) is None


def test_distance_tool_uses_its_intended_mip_focus_default():
    # The proof-oriented per-logical MILP tool uses MIPFocus=3.
    assert common.CONFIG["gurobi_mip_focus"] == 3
