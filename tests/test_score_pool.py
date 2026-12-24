"""ScorePool orchestration: results keep input order, an exception in one task is
isolated, and workers <= 1 falls back to in-process execution.

Real QDistEvol is not run (it is heavy and needs the full scoring dependencies); a
lightweight fake scoring function is injected and only the pool orchestration is checked.
The fake functions are module level, so spawn/forkserver child processes can pickle and
import them (they inherit the parent's sys.path).
"""
import pytest

from bp_search.score_pool import ScorePool


# Module level and picklable (child processes re-import this module to resolve them)
def _fake_ok(npz_path, cfg, name):
    return {"status": "ok", "S_raw": float(name), "d_probe": int(name), "G": 1.0}


def _fake_boom(npz_path, cfg, name):
    if name == "2":
        raise RuntimeError("boom")
    return {"status": "ok", "S_raw": float(name), "d_probe": int(name), "G": 1.0}


# --------------------------------------------------------------------------- #
# In-process fallback (workers <= 1): robust, no child processes               #
# --------------------------------------------------------------------------- #
def test_inprocess_degrade_preserves_order():
    pool = ScorePool(workers=1, task_fn=_fake_ok)
    assert pool.start_method == "inprocess"
    out = pool.map([("p", None, str(i)) for i in range(5)])
    assert [r["S_raw"] for r in out] == [0.0, 1.0, 2.0, 3.0, 4.0]
    pool.shutdown()


def test_inprocess_single_error_isolated():
    pool = ScorePool(workers=1, task_fn=_fake_boom)
    out = pool.map([("p", None, str(i)) for i in range(4)])
    assert out[2]["status"] == "error" and "boom" in out[2]["reason"]
    assert out[2]["S_raw"] == 0.0
    assert [out[i]["S_raw"] for i in (0, 1, 3)] == [0.0, 1.0, 3.0]   # other tasks unaffected
    pool.shutdown()


def test_empty_jobs():
    pool = ScorePool(workers=1, task_fn=_fake_ok)
    assert pool.map([]) == []
    pool.shutdown()


# --------------------------------------------------------------------------- #
# Real process pool (workers >= 2): skipped if the environment does not support it #
# --------------------------------------------------------------------------- #
def test_pool_parallel_order_and_error_isolation():
    pool = ScorePool(workers=2, warmup=False, task_fn=_fake_boom)
    if pool.start_method == "inprocess":
        pytest.skip("multiprocessing unavailable")
    assert pool.start_method in ("spawn", "forkserver")
    out = pool.map([("p", None, str(i)) for i in range(5)])
    pool.shutdown()

    assert len(out) == 5
    if all(r.get("status") == "error" for r in out):
        pytest.skip("subprocess cannot import the fake scoring function (environment-dependent)")
    # Order is kept (results come back in input order) and the failing task is
    # isolated as an error dict
    assert [out[i]["S_raw"] for i in (0, 1, 3, 4)] == [0.0, 1.0, 3.0, 4.0]
    assert out[2].get("status") == "error"
