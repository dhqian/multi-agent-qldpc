"""Pure-logic unit tests of automatic distance escalation; a fake run_distance is
injected, so neither codedistance nor the SDK is needed."""
import pytest

from bp_search.distance_escalation import maybe_escalate_distance


def _res(F, d, n, k=45, G=202.8):
    return {"status": "ok", "d_probe": d, "n": n, "k": k, "G": G,
            "S_raw": F, "S": F, "gamma": 1.0}


def test_escalates_incredible_and_recomputes_S():
    # d = 130, n = 820 -> d/sqrt(n) ~ 4.5 > 1.3: escalate, get 16, recompute S_raw with the new d
    res = _res(188101.0, 130, 820)
    out = maybe_escalate_distance(None, None, res, verify_cfg=object(),
                                  credible_ratio=1.3,
                                  run_distance=lambda a, b, c: (16, {"m": "q"}))
    assert out["d_probe"] == 16 and out["d_escalated"] is True
    assert out["d_probe_pre_escalation"] == 130
    assert out["S_raw"] == pytest.approx(45 / 820 * 16 * 16 * 202.8)
    assert out["S"] == pytest.approx(out["S_raw"])          # gamma=1


def test_credible_d_not_escalated():
    called = []
    res = _res(2849.0, 16, 820)                              # credible, leave alone
    out = maybe_escalate_distance(None, None, res, verify_cfg=object(),
                                  credible_ratio=1.3,
                                  run_distance=lambda *a: called.append(1) or (1, {}))
    assert "d_escalated" not in out and out["d_probe"] == 16 and not called


def test_no_improvement_keeps_original():
    res = _res(188101.0, 130, 820)
    out = maybe_escalate_distance(None, None, res, verify_cfg=object(),
                                  credible_ratio=1.3,
                                  run_distance=lambda *a: (200, {}))  # worse, keep the original
    assert out["d_probe"] == 130 and out.get("d_escalated_attempted") is True
    assert "d_escalated" not in out


def test_disabled_paths_are_noops():
    res = _res(188101.0, 130, 820)
    # verify_cfg=None
    assert maybe_escalate_distance(None, None, dict(res), None, 1.3)["d_probe"] == 130
    # ratio<=0
    assert maybe_escalate_distance(None, None, dict(res), object(), 0.0)["d_probe"] == 130
    # non-ok result
    bad = {"status": "error"}
    assert maybe_escalate_distance(None, None, bad, object(), 1.3) == bad


def test_run_distance_exception_is_swallowed():
    res = _res(188101.0, 130, 820)
    def boom(*a):
        raise RuntimeError("solver died")
    out = maybe_escalate_distance(None, None, res, object(), 1.3, run_distance=boom)
    assert out["d_probe"] == 130 and "distance_escalation_error" in out
