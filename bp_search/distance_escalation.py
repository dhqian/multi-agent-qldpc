"""Automatic distance escalation: re-run an implausible QDistEvol upper bound with a larger budget.

QDistEvol returns an **upper bound**. An inflated value usually means the probe did not
converge within its budget (too few iterations/generations to find the true low-weight
logical operator). A single inflated reading (e.g. d=130 for a code whose true distance is
16) is amplified by d² in the score and can let the scheduler monopolise compute on one
lineage. For the few codes whose d/√n exceeds a threshold, this module re-runs the distance
probe once with a heavier budget and recomputes S. It runs **inside the scoring subprocess**
(QDistEvol holds the GIL, so it must run in the process that computes it, not in the main
thread).

Pure function with no heavy imports at module level (distance/scoring are imported lazily),
so it can be unit-tested without the SDK or codedistance by injecting a fake
`_run_distance`. The credibility bound matches graph_manager._credible_S: ratio·√n.
"""
from __future__ import annotations


def _run_distance(Hx, Hz, cfg):
    """Thin wrapper around qec_score.distance.distance_probes (easy to monkeypatch in tests). Returns (d, details)."""
    from qec_score.distance import distance_probes
    return distance_probes(Hx, Hz, cfg)


def maybe_escalate_distance(Hx, Hz, result: dict, verify_cfg, credible_ratio: float,
                            run_distance=None) -> dict:
    """If result's d_probe is implausible relative to √n and verify_cfg is given, re-run the distance with the heavy budget and recompute S.

    result: output of score_css_code (must contain status=='ok', d_probe, n, k, G, S_raw).
    verify_cfg: qec_score.Config for the heavy QDistEvol run (larger iters/gencount); None = no escalation.
    credible_ratio: plausibility threshold on d/√n (above it the value is not trusted); <=0 = no escalation.
    Modifies and returns the same result in place (on escalation adds d_escalated=True,
    d_probe_pre_escalation, distance_details). If the conditions are not met or an error
    occurs, result is returned unchanged; never raises.
    """
    if verify_cfg is None or not credible_ratio or credible_ratio <= 0:
        return result
    if not isinstance(result, dict) or result.get("status") != "ok":
        return result
    d0, n = result.get("d_probe"), result.get("n")
    if not d0 or not n:
        return result
    cap = float(credible_ratio) * (float(n) ** 0.5)
    if float(d0) <= cap:                      # already within the plausible bound
        return result

    runner = run_distance or _run_distance
    try:
        d1, det1 = runner(Hx, Hz, verify_cfg)
    except Exception as e:                    # noqa: BLE001 -- on failure keep the original value; never break scoring
        result["distance_escalation_error"] = str(e)[:200]
        return result
    if d1 is None or float(d1) >= float(d0):  # not tightened: keep the original value, mark as attempted
        result["d_escalated_attempted"] = True
        return result

    # Tightened: recompute S (S_raw = (k/n)·d²·G; in the subprocess archive=None -> gamma=1 -> S=S_raw)
    k, G = result.get("k"), result.get("G")
    n_i = float(n)
    if k is not None and G is not None and n_i > 0:
        rate = float(k) / n_i
        S_raw = rate * (float(d1) ** 2) * float(G)
        result["S_raw"] = float(S_raw)
        # Keep the original gamma (always 1 in the subprocess; the main process re-applies
        # novelty against the archive in finalize, so this is unaffected)
        gamma = float(result.get("gamma", 1.0) or 1.0)
        result["S"] = float(gamma * S_raw)
    result["d_probe_pre_escalation"] = int(d0)
    result["d_probe"] = int(d1)
    result["d_escalated"] = True
    result["distance_details"] = det1
    return result
