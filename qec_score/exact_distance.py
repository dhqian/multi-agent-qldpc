"""Exact minimum distance of a CSS code via mixed-integer programming (OR-Tools).

Unlike the QDistEvol probe in `qec_score.distance` (which only ever returns
UPPER BOUNDS), this proves the EXACT distance -- but only when the MILP
solves to optimality. If a per-component time limit is hit, the returned value
is merely an upper bound and is flagged with `proven = False`.

Model (for the Z-distance; X-distance is symmetric with Hz, lz):
    minimize   sum_i x_i
    subject to Hx x = 0 (mod 2)          -> x is in ker(Hx)  (commutes with X-checks)
               x has odd overlap with >=1 X-logical (lx)  -> x is a NONTRIVIAL Z-logical
The optimum is exactly the minimum weight of a nontrivial Z-logical = d_Z.
Code distance d = min(d_X, d_Z).

Requires OR-Tools (installed with codeDistance in the search environment). Standalone:
NOT imported by the scoring pipeline.
"""
from __future__ import annotations

import numpy as np

from . import gf2


def min_weight_milp(H, L, max_time=300.0, solver="SCIP", threads=1):
    """Minimum Hamming weight of x with H x = 0 (mod 2) and x having odd overlap
    with at least one row of L (a nontrivial logical of the complementary type).

    Returns (weight, proven_optimal, wall_ms). `weight` is None if the solver
    found no feasible solution within the time limit. `proven_optimal` is True
    only when the solver certified optimality (i.e. the weight is the exact
    distance); otherwise the weight is just an upper bound.
    """
    from ortools.linear_solver import pywraplp

    H = gf2.as_gf2(H)
    L = gf2.as_gf2(L)
    r, n = H.shape
    k = L.shape[0]

    s = pywraplp.Solver.CreateSolver(solver)
    if s is None:
        raise RuntimeError(f"OR-Tools solver '{solver}' is not available")
    s.SuppressOutput()

    x = [s.BoolVar(f"x{i}") for i in range(n)]
    obj = s.Objective()
    for i in range(n):
        obj.SetCoefficient(x[i], 1)
    obj.SetMinimization()

    # H x = 0 (mod 2):  sum_{i in supp(row)} x_i - 2 * slack = 0
    for j in range(r):
        supp = np.nonzero(H[j])[0]
        if supp.size == 0:
            continue
        sl = s.IntVar(0, s.infinity(), f"sH{j}")
        c = s.RowConstraint(0, 0, f"H{j}")
        c.SetCoefficient(sl, -2)
        for i in supp:
            c.SetCoefficient(x[i], 1)

    # nontrivial: at least one odd overlap with L.  pL_j = (L_j . x) mod 2, sum pL >= 1
    if k > 0:
        pL = [s.BoolVar(f"p{j}") for j in range(k)]
        for j in range(k):
            supp = np.nonzero(L[j])[0]
            sl = s.IntVar(0, s.infinity(), f"sL{j}")
            c = s.RowConstraint(0, 0, f"L{j}")
            c.SetCoefficient(sl, -2)
            c.SetCoefficient(pL[j], -1)
            for i in supp:
                c.SetCoefficient(x[i], 1)
        c = s.RowConstraint(1, s.infinity(), "nontrivial")
        for j in range(k):
            c.SetCoefficient(pL[j], 1)

    if threads and threads > 1:
        s.SetNumThreads(int(threads))
    if max_time and max_time > 0:
        s.set_time_limit(int(max_time * 1000))

    status = s.Solve()
    OPTIMAL, FEASIBLE = pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE
    weight = round(s.Objective().Value()) if status in (OPTIMAL, FEASIBLE) else None
    return weight, (status == OPTIMAL), s.wall_time()


def exact_css_distance(Hx, Hz, max_time=300.0, solver="SCIP", threads=1):
    """Exact CSS code distance d = min(d_X, d_Z).

    Returns a dict with n, k, d, d_X, d_Z, proven, and per-component wall time.
    `d` is the exact distance iff `proven` is True; otherwise it is an upper
    bound (some component's MILP hit the time limit).
    """
    Hx = gf2.as_gf2(Hx)
    Hz = gf2.as_gf2(Hz)
    if Hx.shape[1] != Hz.shape[1] or not gf2.css_check_commute(Hx, Hz):
        return {"status": "invalid", "reason": "not a valid CSS code (Hx Hz^T != 0)",
                "d": None, "proven": False}

    n, k, rx, rz = gf2.css_params(Hx, Hz)
    res = {"status": "ok", "n": n, "k": k, "solver": solver, "max_time_s": max_time}
    if k <= 0:
        res.update(d=None, d_X=None, d_Z=None, proven=True, reason="k<=0 (no logical qubits)")
        return res

    lx, lz = gf2.css_logicals(Hx, Hz)
    dz, pz, tz = min_weight_milp(Hx, lx, max_time, solver, threads)   # Z-distance
    dx, px, tx = min_weight_milp(Hz, lz, max_time, solver, threads)   # X-distance

    vals = [v for v in (dx, dz) if v is not None]
    d = min(vals) if vals else None
    res.update(d=d, d_X=dx, d_Z=dz, proven=bool(px and pz),
               proven_X=bool(px), proven_Z=bool(pz),
               wall_ms={"X": int(tx), "Z": int(tz)})
    return res


def exact_css_distance_bz(Hx, Hz):
    """Cross-check via codeDistance's Brouwer-Zimmermann (exact enumeration).

    Always exact, but has NO time limit -- may hang on large codes. Requires the
    codeDistance package. Returns dict(d, d_X, d_Z).
    """
    from codedistance.distance import CSScodeDistance

    Hx = np.asarray(gf2.as_gf2(Hx))
    Hz = np.asarray(gf2.as_gf2(Hz))
    dz = CSScodeDistance(Hx, Hz, "BZDistMW", {}, "Z", 0)["d"]
    dx = CSScodeDistance(Hx, Hz, "BZDistMW", {}, "X", 0)["d"]
    return {"d": min(dx, dz), "d_X": dx, "d_Z": dz, "method": "BZDistMW"}
