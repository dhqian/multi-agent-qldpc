from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from logical_error_benchmark import run_benchmark as rb
from logical_error_benchmark import validate_paper as vp
from qec_score import examples, gf2


def test_clopper_pearson_zero_failure_is_upper_bound():
    lo, hi = rb._clopper_pearson(0, 100, 0.95)
    assert lo == 0.0
    assert 0.03 < hi < 0.04


def test_per_logical_transform_round_trip():
    block = 0.24
    k = 12
    epsilon = rb._per_logical_rate(block, k)
    reconstructed = 1.0 - (1.0 - epsilon) ** k
    assert reconstructed == pytest.approx(block, abs=1e-14)


def test_depolarizing_bp_prior_does_not_undershoot_two_percent():
    # Naively evaluating (2/3)*0.03 produces 0.019999999999999997, which
    # triggers a numerical discontinuity in ldpc 2.4.1's BP+OSD decoder.
    assert rb._bp_prior(0.03, 2.0 / 3.0) == 0.02


def test_residual_failure_is_degeneracy_aware():
    Hx, Hz = examples.steane()
    lx, lz = gf2.css_logicals(Hx, Hz)
    assert not rb._residual_is_logical(lz, Hx[0])  # X stabilizer residual: success
    assert rb._residual_is_logical(lz, lx[0])      # nontrivial X logical: failure


def test_depolarizing_sampler_has_pauli_probabilities_and_y_correlation():
    p = 0.12
    shots = 300_000
    errors_x, errors_z = rb._sample_depolarizing_errors(
        np.random.default_rng(12345), shots, 1, p
    )
    x = errors_x[:, 0].astype(bool)
    z = errors_z[:, 0].astype(bool)
    observed = {
        "I": np.mean(~x & ~z),
        "X": np.mean(x & ~z),
        "Y": np.mean(x & z),
        "Z": np.mean(~x & z),
    }
    expected = {"I": 1.0 - p, "X": p / 3.0, "Y": p / 3.0, "Z": p / 3.0}
    for pauli in expected:
        assert observed[pauli] == pytest.approx(expected[pauli], abs=0.0015)


def test_paper_benchmark_matrix_hashes_are_frozen():
    for code_id, expected_hash in vp.BENCHMARK_MATRIX_HASHES.items():
        Hx, Hz = getattr(examples, code_id)()
        assert rb._matrix_hash(Hx, Hz) == expected_hash


def test_protocol_hash_changes_with_decoder_but_not_worker_count():
    cfg = copy.deepcopy(rb.CONFIG)
    base = rb._sha256_json(rb._protocol(cfg))
    cfg["execution"]["workers"] = 17
    assert rb._sha256_json(rb._protocol(cfg)) == base
    cfg["execution"]["progress"] = "off"
    assert rb._sha256_json(rb._protocol(cfg)) == base
    cfg["simulation"]["max_failures_per_point"] = 123
    assert rb._sha256_json(rb._protocol(cfg)) == base
    cfg["simulation"]["osd_order"] += 1
    assert rb._sha256_json(rb._protocol(cfg)) != base


def test_adaptive_cache_completion_is_target_only():
    cfg = copy.deepcopy(rb.CONFIG)
    target = {"is_benchmark": False}
    benchmark = {"is_benchmark": True}
    assert rb._max_failures_for_code(target, cfg) == 10_000
    assert rb._max_failures_for_code(benchmark, cfg) is None

    record = {
        "cache_schema_version": rb.CACHE_SCHEMA_VERSION,
        "protocol_hash": "protocol",
        "code_hash": "code",
        "p": 0.05,
        "requested_shots": 1_000_000,
        "completed_shots": 25_000,
        "failures_block": 10_000,
    }
    assert rb._valid_point_cache(record, "protocol", "code", 0.05, 1_000_000, 10_000)
    assert not rb._valid_point_cache(record, "protocol", "code", 0.05, 1_000_000, None)
    assert not rb._valid_point_cache(record, "protocol", "code", 0.05, 1_000_000, 20_000)


def test_adaptive_result_uses_actual_completed_shots(tmp_path: Path):
    cfg = copy.deepcopy(rb.CONFIG)
    cfg["simulation"]["p_values"] = [0.05]
    protocol_hash = "protocol"
    code_hash = "code"
    code = {
        "code_id": "target",
        "display_label": "target",
        "is_benchmark": False,
        "source": "test",
        "code_hash": code_hash,
        "n": 10,
        "k": 2,
        "rate": 0.2,
        "distance_label": "unknown",
    }
    path = rb._point_cache_path(tmp_path, protocol_hash, code_hash, 0.05)
    rb._atomic_json(
        path,
        {
            "cache_schema_version": rb.CACHE_SCHEMA_VERSION,
            "protocol_hash": protocol_hash,
            "code_hash": code_hash,
            "p": 0.05,
            "requested_shots": 1_000_000,
            "completed_shots": 25_000,
            "failures_x": 7_000,
            "failures_z": 6_000,
            "failures_block": 10_000,
            "decoder_errors": 0,
        },
    )
    row = rb._collect_rows([code], cfg, protocol_hash, tmp_path)[0]
    assert row["shots"] == 25_000
    assert row["p_block"] == pytest.approx(0.4)
    assert row["stop_reason"] == "max_failures"
    assert row["stopped_early"]
    assert row["confidence_interval_method"] == "negative_binomial_exact"


def test_simulate_batch_stops_at_exact_failure_threshold(monkeypatch):
    from scipy.sparse import csr_matrix

    Hx = np.zeros((1, 1), dtype=np.uint8)
    Hz = np.zeros((1, 1), dtype=np.uint8)
    logical = np.ones((1, 1), dtype=np.uint8)

    def all_logical_errors(_rng, shots, _n, _p):
        errors = np.ones((shots, 1), dtype=np.uint8)
        return errors, errors

    class ZeroDecoder:
        def decode(self, _syndrome):
            return np.zeros(1, dtype=np.uint8)

    monkeypatch.setattr(rb, "_sample_depolarizing_errors", all_logical_errors)
    counts = rb._simulate_batch(
        Hx,
        Hz,
        logical,
        logical,
        csr_matrix(Hx),
        csr_matrix(Hz),
        ZeroDecoder(),
        ZeroDecoder(),
        p=0.1,
        shots=10,
        seed=123,
        start_index=2,
        max_block_failures=3,
    )
    assert counts["processed_shots"] == 3
    assert counts["failures_block"] == 3
    assert counts["failures_x"] == 3
    assert counts["failures_z"] == 3


def test_adaptive_end_to_end_resumes_partial_batch(tmp_path: Path, monkeypatch):
    Hx, Hz = examples.code_422()
    lx, lz = gf2.css_logicals(Hx, Hz)
    code_path = tmp_path / "adaptive.npz"
    np.savez(code_path, Hx=Hx, Hz=Hz)

    def logical_error_every_shot(_rng, shots, _n, _p):
        return np.tile(lx[0], (shots, 1)), np.tile(lz[0], (shots, 1))

    class ZeroDecoder:
        def decode(self, _syndrome):
            return np.zeros(Hx.shape[1], dtype=np.uint8)

    monkeypatch.setattr(rb, "_sample_depolarizing_errors", logical_error_every_shot)
    monkeypatch.setattr(rb, "_build_decoder", lambda *_args, **_kwargs: ZeroDecoder())

    cfg = copy.deepcopy(rb.CONFIG)
    cfg["target"] = str(code_path)
    cfg["include_benchmarks"] = False
    cfg["simulation"]["p_values"] = [0.05]
    cfg["simulation"]["shots_per_point"] = 20
    cfg["simulation"]["max_failures_per_point"] = 3
    cfg["execution"]["batch_size"] = 10
    cfg["execution"]["workers"] = 1
    cfg["execution"]["progress"] = "off"
    cfg["output"]["results_dir"] = str(tmp_path / "results")

    first = rb.execute(cfg)
    first_row = first["rows"][0]
    assert first_row["shots"] == 3
    assert first_row["failures_block"] == 3
    assert first_row["stop_reason"] == "max_failures"

    cfg["simulation"]["max_failures_per_point"] = 5
    second = rb.execute(cfg)
    second_row = second["rows"][0]
    assert second["protocol_hash"] == first["protocol_hash"]
    assert second_row["shots"] == 5
    assert second_row["failures_block"] == 5
    assert second_row["stop_reason"] == "max_failures"


def test_negative_binomial_interval_for_failure_stopping():
    lo, hi = rb._negative_binomial_interval(10, 100, 0.95)
    cp_lo, cp_hi = rb._clopper_pearson(10, 100, 0.95)
    assert lo == pytest.approx(cp_lo)
    assert lo < 0.1 < hi
    assert hi < cp_hi


def test_resolve_target_by_exact_stem_and_unique_node_id(tmp_path: Path):
    Hx, Hz = examples.code_422()
    path = tmp_path / "node-abc_t7.npz"
    np.savez(path, Hx=Hx, Hz=Hz)
    assert rb.resolve_target(tmp_path, "node-abc_t7") == path
    assert rb.resolve_target(tmp_path, "node-abc") == path


def test_benchmarks_only_does_not_require_a_target():
    cfg = copy.deepcopy(rb.CONFIG)
    cfg["target"] = ""
    codes = rb.load_codes(cfg, benchmarks_only=True)
    assert [code["code_id"] for code in codes] == ["bb_144", "bb_288", "bb_360"]
    assert all(code["is_benchmark"] for code in codes)


def test_benchmark_cli_can_select_one_builtin():
    args = rb._parse_args(["--benchmarks-only", "--benchmark", "bb_288"])
    assert args.benchmarks_only
    assert args.benchmark == ["bb_288"]


def test_tiny_end_to_end_creates_curves_and_reuses_cache(tmp_path: Path):
    pytest.importorskip("ldpc")
    Hx, Hz = examples.code_422()
    code_path = tmp_path / "tiny.npz"
    np.savez(code_path, Hx=Hx, Hz=Hz)

    cfg = copy.deepcopy(rb.CONFIG)
    cfg["target"] = str(code_path)
    cfg["include_benchmarks"] = False
    cfg["simulation"]["p_values"] = [0.05]
    cfg["simulation"]["shots_per_point"] = 12
    cfg["simulation"]["bp_max_iter"] = 10
    cfg["simulation"]["osd_order"] = 1
    cfg["execution"]["batch_size"] = 5
    cfg["execution"]["workers"] = 1
    cfg["output"]["results_dir"] = str(tmp_path / "results")

    first = rb.execute(cfg)
    assert first["png"].is_file()
    assert first["pdf"].is_file()
    assert first["csv"].is_file()
    assert first["manifest"].is_file()
    assert len(first["rows"]) == 1
    assert first["rows"][0]["shots"] == 12

    checkpoint = Path(first["rows"][0]["checkpoint"])
    before = json.loads(checkpoint.read_text(encoding="utf-8"))
    second = rb.execute(cfg)
    after = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert second["protocol_hash"] == first["protocol_hash"]
    assert after == before


def test_ascii_progress_bar_is_bounded_and_readable():
    assert rb._ascii_progress(250, 1000, width=10) == "[##--------]  25.00%"
    assert rb._ascii_progress(2000, 1000, width=10) == "[##########] 100.00%"


def _paper_reference_payload() -> dict:
    cfg = copy.deepcopy(rb.CONFIG)
    protocol = rb._protocol(cfg)
    # validate_paper.py checks the frozen upstream reproduction profile rather
    # than whichever ldpc build happens to be installed in the test process.
    protocol["decoder"]["ldpc_version"] = "2.4.1"
    codes = [
        {"code_id": code_id, "code_hash": code_hash}
        for code_id, code_hash in vp.BENCHMARK_MATRIX_HASHES.items()
    ]
    rows = []
    for code_id, points in vp.PAPER_BLOCK_FAILURES.items():
        for p, failures in points.items():
            rows.append(
                {
                    "code_id": code_id,
                    "p": p,
                    "shots": vp.PAPER_SHOTS,
                    "failures_block": failures,
                }
            )
    return {"protocol": protocol, "codes": codes, "rows": rows}


def test_paper_validator_accepts_digitized_reference_itself():
    report = vp.validate_payload(_paper_reference_payload())
    assert report["passed"]
    assert report["complete_reference_coverage"]
    assert not any(row["holm_reject"] for row in report["comparisons"])


def test_paper_validator_rejects_clear_curve_mismatch():
    payload = _paper_reference_payload()
    row = next(
        row
        for row in payload["rows"]
        if row["code_id"] == "bb_144" and row["p"] == 0.06
    )
    row["failures_block"] = 0
    report = vp.validate_payload(payload)
    assert not report["passed"]
    assert any(row["holm_reject"] for row in report["comparisons"])


def test_paper_validator_rejects_protocol_or_matrix_drift():
    payload = _paper_reference_payload()
    payload["protocol"]["decoder"]["osd_order"] = 3
    payload["codes"][0]["code_hash"] = "changed"
    report = vp.validate_payload(payload)
    assert not report["passed"]
    assert len(report["protocol_and_matrix_issues"]) == 2
