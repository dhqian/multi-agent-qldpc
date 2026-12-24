import numpy as np
import pytest

from qec_score.config import Config
from qec_score.scoring import score_css_code
from qec_score.weights import css_weight_report


def _overlapping_css():
    # Duplicate commuting rows keep rank low enough for k=1 while making the
    # total X+Z degree (4) exceed either sector's check-row maximum (2).
    Hx = np.asarray([[1, 1, 0], [1, 1, 0]], dtype=np.uint8)
    Hz = Hx.copy()
    return Hx, Hz


def test_qec_score_uses_total_x_plus_z_qubit_degree():
    Hx, Hz = _overlapping_css()
    weights = css_weight_report(Hx, Hz)
    assert weights == {
        "check_row_wt_x": 2,
        "check_row_wt_z": 2,
        "row_wt_max": 2,
        "col_wt_max": 4,
        "overall_weight": 4,
    }


def test_qec_score_cap_applies_to_overall_weight_before_distance_probe():
    Hx, Hz = _overlapping_css()
    result = score_css_code(
        Hx, Hz, Config(max_overall_weight=3), verbose=False)
    assert result["status"] == "overall_weight_exceeded"
    assert result["row_wt_max"] == 2
    assert result["col_wt_max"] == 4
    assert result["overall_weight"] == 4
    assert "max_check_weight" not in result
    assert "check_weight_x" not in result
    assert "check_weight_z" not in result


def test_retired_row_ambiguous_cap_name_fails_loudly():
    with pytest.raises(ValueError, match="use max_overall_weight"):
        Config.from_dict({"ldpc_constraint": {"max_check_weight": 3}})


def test_all_runtime_reporters_use_the_shared_weight_policy():
    from bp_search.construction import matrix_report
    from families.toolkit import css_report
    from logical_error_benchmark.run_benchmark import _code_record

    Hx, Hz = _overlapping_css()
    expected = {
        "row_wt_max": 2,
        "col_wt_max": 4,
        "overall_weight": 4,
    }
    search_report = matrix_report(Hx, Hz)
    family_report = css_report(Hx, Hz)
    benchmark_report = _code_record(
        "test", "test", Hx, Hz, "unit-test", False, None)
    for report in (search_report, family_report, benchmark_report):
        assert {key: report[key] for key in expected} == expected
