"""The three circuit-level protocols of the paper and their frozen inputs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from circuit_level_benchmark import benchmark
from circuit_level_benchmark.core import load_code

PACKAGE = Path(__file__).resolve().parents[1]
CODES = PACKAGE.parent / "dist_tool" / "codes"
DISTANCES = {"node-538291e3fec9_t7": 18, "node-def082ab1f55_t6": 18,
             "node-d75cf070e752_t1": 16, "gt_340": 18, "bb_288": 18}


def _protocol(name):
    return json.loads((PACKAGE / "protocols" / f"{name}.json").read_text(encoding="utf-8"))


def test_crosscheck_and_idle_differ_from_main_only_as_declared():
    main = _protocol("main")
    for name, declared in (
        ("crosscheck", {"protocol_id", "description", "p_values", "decoder"}),
        ("idle", {"protocol_id", "description", "p_values", "noise_model",
                  "idle_noise_factor"}),
    ):
        other = _protocol(name)
        changed = {key for key in set(main) | set(other) if main.get(key) != other.get(key)}
        assert changed == declared, name
    crosscheck = _protocol("crosscheck")
    assert crosscheck["p_values"] == [0.004]
    expected = dict(main["decoder"])
    expected.pop("lsd_order")
    expected.update(primary="bp_osd0", osd_method="osd0", osd_order=0)
    assert crosscheck["decoder"] == expected
    idle = _protocol("idle")
    assert idle["p_values"] == [0.004, 0.005] and idle["idle_noise_factor"] == 0.1


def test_main_protocol_settings_match_methods():
    main = _protocol("main")
    assert main["p_values"] == [0.003, 0.004, 0.005, 0.006, 0.007]
    assert main["rounds"] == "distance"
    assert main["expected_code_distances"] == DISTANCES
    decoder = main["decoder"]
    assert (decoder["primary"], decoder["detectors"], decoder["bp_method"],
            decoder["ms_scaling_factor"], decoder["schedule"], decoder["max_iter"],
            decoder["lsd_order"]) == ("bp_lsd", "memory_basis", "ms", 0.625, "parallel", 100, 0)
    mc = main["monte_carlo"]
    assert (mc["max_shots"], mc["max_errors"]) == (500_000, 500)
    assert main["smt_schedule"]["require_cached"] is True


@pytest.mark.parametrize("code_id", sorted(DISTANCES))
def test_frozen_schedule_matches_the_shipped_matrices(code_id):
    code = load_code(CODES / f"{code_id}.npz")
    schedule = json.loads((PACKAGE / "schedules" / f"{code_id}.smt.json").read_text(
        encoding="utf-8"))
    assert schedule["matrix_hash"] == code.matrix_hash
    assert schedule["depth"] == 7
    assert benchmark.load_protocol(PACKAGE / "protocols" / "main.json")
