"""The two roles of the novelty factor γ:
  1. Duplicate short circuit: γ is computed before a code is sent to the worker pool;
     an exact duplicate (γ == 0) gets S = 0 and is **not queued for QDistEvol/BP-OSD**
     (which saves the most expensive step).
  2. γ > 0 is not multiplied into the score: S_score == S_raw and γ is only recorded in
     gamma_novelty (multiplying, S = γ·S_raw, would penalize refined children whose
     fingerprints are close to their parent's).
Only the short-circuit and bookkeeping logic is tested here (pure Python, no real
scoring, no dependency on ldpc/codedistance); the full path is covered by the
full-backend integration test and by real runs.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from bp_search.evaluator import EvalSettings, Evaluator, make_archive
from bp_search.main_loop import SearchRun
from bp_search.models import Evaluation, Node
from bp_search.sandbox import Sandbox


def _ev(backend="full"):
    settings = EvalSettings(n_window=(40, 120), t_min=4, t_max=24, K_rate=1,
                            scoring_backend=backend)
    sandbox = Sandbox(timeout_s=30, mem_mb=512, group_order_cap=200)
    return Evaluator(settings, sandbox)          # eval_cfg/archive default to None: no real scoring here


def _prepared(gamma, name="x"):
    H = np.zeros((1, 1), dtype=np.uint8)
    return {"row": {"t": 6, "scored": True}, "rep": {"k": 10, "n": 100},
            "Hx": H, "Hz": H, "name": name, "gamma": gamma}


def test_finalize_gamma0_short_circuits_dg():
    """γ == 0: S = 0 and d/G are not computed (d_probe/G_gain = None, marked
    skipped_gamma0). result=None simulates a code that was never sent to the pool."""
    row = _ev()._finalize_score(_prepared(0.0), result=None)
    assert row["S_score"] == 0.0
    assert row["gamma_novelty"] == 0.0
    assert row["d_probe"] is None            # distance not computed
    assert row["G_gain"] is None             # decoding gain not computed
    assert row["d_source"] == "skipped_gamma0"
    assert row["score_status"] == "skipped_gamma0"


def test_finalize_gamma_positive_uses_dg():
    """γ > 0: d/G returned by the pool are used as usual and S_score == S_raw (γ is
    not multiplied into the score)."""
    result = {"status": "ok", "S_raw": 5.0, "d_probe": 8, "G": 2.0}
    row = _ev()._finalize_score(_prepared(1.0), result)
    assert row["gamma_novelty"] == 1.0
    assert row["d_probe"] == 8 and row["G_gain"] == 2.0
    assert row["S_score"] == 5.0
    assert row["d_source"] == "qdistevol_upper"


def test_finalize_fractional_gamma_no_discount():
    """γ in (0, 1) (structurally close but not a duplicate, e.g. a refined child): γ
    is recorded but does not discount the score, so S_score == S_raw."""
    result = {"status": "ok", "S_raw": 5.0, "d_probe": 8, "G": 2.0}
    row = _ev()._finalize_score(_prepared(0.3), result)
    assert row["gamma_novelty"] == 0.3       # γ is still recorded
    assert row["S_score"] == 5.0             # not 0.3 · 5.0
    assert row["S_raw"] == 5.0


def test_novelty_and_add_no_archive_is_gamma1():
    """No archive -> γ = 1 (no short circuit); missing matrices -> None."""
    ev = _ev()
    p = _prepared(None)
    assert ev._novelty_and_add(p) == 1.0     # archive=None -> treated as new
    assert p["row"]["tanner_fingerprint"] is None
    p2 = dict(_prepared(None)); p2["Hx"] = None
    assert ev._novelty_and_add(p2) is None   # matrices missing


def test_search_archive_bliss_checks_every_candidate():
    """Search gamma is exact 0/1 BLISS dedup; WL is absent from the hot path."""
    ev = _ev()
    ev.archive = make_archive(settings=ev.s)
    first = _prepared(None, name="first")
    duplicate = _prepared(None, name="duplicate")
    Hx = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
    Hz = np.asarray([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.uint8)
    first["Hx"], first["Hz"] = Hx, Hz
    # Same CSS code after independent check-row reorderings and qubit relabeling.
    col_perm = [2, 3, 0, 1]
    duplicate["Hx"] = Hx[[1, 0]][:, col_perm]
    duplicate["Hz"] = Hz[[1, 0]][:, col_perm]
    assert ev._novelty_and_add(first) == 1.0
    assert ev._novelty_and_add(duplicate) == 0.0
    assert first["row"]["tanner_canonical_hash"]
    assert (duplicate["row"]["tanner_canonical_hash"]
            == first["row"]["tanner_canonical_hash"])
    assert duplicate["row"]["duplicate_of"] == "first"
    assert duplicate["row"]["tanner_fingerprint"] is None


def test_resume_rebuilds_exact_archive_from_scored_matrices(tmp_path):
    """A resumed run must remember pre-restart codes before scoring new ones."""
    node = Node(id="node-old", status="evaluated")
    node.evaluation = Evaluation(per_t=[{"t": 6, "scored": True}])
    artifact_dir = tmp_path / "matrices" / node.id / "job-old"
    artifact_dir.mkdir(parents=True)
    Hx = np.asarray([[1, 1, 0, 0]], dtype=np.uint8)
    Hz = np.asarray([[0, 0, 1, 1]], dtype=np.uint8)
    np.savez(artifact_dir / "code_t6.npz", Hx=Hx, Hz=Hz)

    run = SearchRun.__new__(SearchRun)
    run.run_dir = str(tmp_path)
    run.evaluator = SimpleNamespace(archive=make_archive())
    run.gm = SimpleNamespace(
        eval_order=[node.id],
        nodes={node.id: node},
    )
    messages = []
    run.log = messages.append
    run._restore_exact_dedup_archive()

    result = run.evaluator.archive.classify_and_add(
        Hx, Hz, name="node-new_t6")
    assert not result["is_new"]
    assert result["duplicate_of"] == "node-old_t6"
    assert "missing=0" in messages[-1]


def test_resume_fails_closed_if_scored_matrix_is_missing(tmp_path):
    """Exact dedup must not silently resume with an incomplete archive."""
    node = Node(id="node-missing", status="evaluated")
    node.evaluation = Evaluation(per_t=[{"t": 6, "scored": True}])
    run = SearchRun.__new__(SearchRun)
    run.run_dir = str(tmp_path)
    run.evaluator = SimpleNamespace(archive=make_archive())
    run.gm = SimpleNamespace(
        eval_order=[node.id],
        nodes={node.id: node},
    )
    run.log = lambda _message: None

    with pytest.raises(RuntimeError, match="1 scored matrix"):
        run._restore_exact_dedup_archive()


def test_resume_skips_rows_scored_without_matrices(tmp_path):
    """Rows with score_status=matrices_missing never entered the archive, so the
    rebuild on resume skips them: they do not count as missing and do not trigger the
    fail-closed check (otherwise one past read failure would block resume forever)."""
    node = Node(id="node-nomat", status="evaluated")
    node.evaluation = Evaluation(per_t=[
        {"t": 6, "scored": True, "score_status": "matrices_missing"}])
    run = SearchRun.__new__(SearchRun)
    run.run_dir = str(tmp_path)
    run.evaluator = SimpleNamespace(archive=make_archive())
    run.gm = SimpleNamespace(
        eval_order=[node.id],
        nodes={node.id: node},
    )
    messages = []
    run.log = messages.append

    run._restore_exact_dedup_archive()           # must not raise RuntimeError
    assert "missing=0" in messages[-1]
    assert len(run.evaluator.archive) == 0       # the row was indeed not archived
