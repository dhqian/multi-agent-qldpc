#!/usr/bin/env python
"""Self-contained, large-scale CSS code-distance computation (Gurobi/CP-SAT, parallel).

Drop this file + a `codes/` folder of *.npz codes onto any multi-core machine.
EACH RUN TARGETS ONE CODE -- set CONFIG['target'] or pass it on the CLI.  Its
results + checkpoint live in results/<code>/ so nodes never interfere and each
resumes independently.

    pip install numpy gurobipy
    python compute_distance.py node-538291e3fec9_t7      # or set CONFIG['target']

For the target code it computes a rigorous distance bracket  d_lower <= d <= d_upper,
marking `exact` when the two meet.  Method (per the 2606.02418 per-logical MILP,
with a selectable single solver backend and a lower-bound ratchet):

  Phase 1  PER-LOGICAL upper bound + exact.  A [[n,k,d]] CSS code has 2k logical
           generators; for each we solve one independent MILP
               minimize sum(x)  s.t.  H x = 0 (mod 2),  gen . x = 1 (mod 2)
           whose optimum is the min weight of a nontrivial logical anticommuting
           with that generator.  d_upper = min incumbent over all 2k; the code is
           EXACT if every instance proves optimality (or the best weight is proven
           and all instances' dual bounds >= it).

  Phase 2  LOWER-BOUND ratchet (only for codes not already exact).  For a weight
           budget `cap`, ask the selected backend whether ANY nontrivial logical of weight <=cap
           exists; INFEASIBLE proves d >= cap+1.  Ratcheting cap upward banks
           rigorous lower-bound gains cheaply and stops when a step gets too hard.

Parallelism: every solve is an independent task fanned across a process
pool -- this task-level parallelism scales near-linearly with cores (MILP solvers
scale only sublinearly with threads-per-solve, so many light tasks beat few heavy
ones).  Results are checkpointed incrementally and the run RESUMES where it left
off, so multi-day runs survive interruption.

Dependencies: numpy plus the selected backend (`gurobipy` or `ortools`).
"""
from __future__ import annotations

# ===========================================================================
#  CONFIG  --  edit these, then `python compute_distance.py`
# ===========================================================================
CONFIG = {
    # --- I/O ---
    "codes_dir": "codes",          # folder of *.npz, each holding arrays 'Hx' and 'Hz'
    "out_dir":   "results",        # per-code subfolder results/<target>/ gets checkpoint + result + log
    "target":    "",               # THE ONE code to compute this run: a filename stem in codes/, e.g.
                                   # "node-538291e3fec9_t7" (a bare node id works if unambiguous).
                                   # CLI overrides it:  python compute_distance.py <target>

    # --- what to compute ---
    "mode": "exact",               # "bracket" = exact where provable else [lb,ub]
                                   # "exact"   = only attempt exact proof (no lower-bound ratchet)

    # --- ONE solver backend for the whole run (never mixes backends) ---
    "solver": "gurobi",            # "gurobi" (recommended) or legacy "cpsat"
    "qdist_result_path": None,       # optional qdist_results/<code>/result.json (or its dir);
                                     # validated X/Z witnesses become per-component cutoffs
                                     # and compatible Gurobi MIP starts
    "known_upper_bound": None,       # optional trusted UB from an ACTUAL logical witness
                                     # (e.g. QDistEvol output). Never put a guessed d here.
                                     # The bound is added as sum(x) <= UB to every MILP.
    "gurobi_mip_focus": 3,          # 1 = find better incumbents; use 3 for later optimality proof
    "gurobi_seed": 0,               # fixed seed recorded in the reproducibility bundle
    "gurobi_soft_mem_limit_gb": 100,  # optional per-model soft memory limit
    "gurobi_nodefile_start_gb": 1,  # spill the MIP tree to disk above this size
    "gurobi_nodefile_dir": "./temp/",        # optional directory for Gurobi node files
    "gurobi_solution_limit": None,      # optional early stop after this many incumbents
    "gurobi_heuristics": None,          # optional Gurobi Heuristics value in [0, 1]

    # --- publication/reproducibility artifacts (exact mode stays unchanged) ---
    "emit_reproducibility_bundle": True,
    "save_solver_logs": True,       # one quiet Gurobi log per per-logical MILP
    "save_mps_models": False,       # optional; can be large for high-k codes

    # --- parallelism (task = one solver model, fanned across a process pool) ---
    "pool_workers": 12,             # phase-1 pool size; 0 = auto (all CPU cores)
    "threads_per_task": 4,         # Gurobi/CP-SAT threads per logical; keep 1 when pool is wide

    # --- phase 1: per-logical upper bound + exact ---
    "per_logical_time_limit_s": 259600,   # time limit per logical MILP

    # --- phase 2: lower-bound ratchet (mode "bracket" only) ---
    "ratchet_start": 5,            # first weight budget to test (raise if you know d is larger)
    "ratchet_time_limit_s": 900,   # time limit per ratchet step
    "ratchet_threads": 8,          # solver threads per ratchet step (these are heavier)
    "ratchet_pool": 0,             # how many ratchet steps run at once; 0 = auto (cores // ratchet_threads)

    # --- resume ---
    "resume": True,                # skip work already recorded in the checkpoint
}
# ===========================================================================

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np


# ===========================================================================
#  Vendored GF(2) linear algebra (n, k, CSS logical operators) -- exact, no deps
# ===========================================================================
def as_gf2(M):
    A = np.asarray(M)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    return (A.astype(np.uint8) & 1)


def _row_reduce(M):
    A = as_gf2(M).copy()
    m, n = A.shape
    pivots, r = [], 0
    for c in range(n):
        if r >= m:
            break
        col = np.nonzero(A[r:, c])[0]
        if col.size == 0:
            continue
        pr = r + int(col[0])
        if pr != r:
            A[[r, pr]] = A[[pr, r]]
        rows = np.nonzero(A[:, c])[0]
        for rr in rows:
            if rr != r:
                A[rr] ^= A[r]
        pivots.append(c)
        r += 1
    return A, pivots


def _rank(M):
    A = as_gf2(M)
    if A.shape[0] == 0 or A.shape[1] == 0:
        return 0
    return len(_row_reduce(A)[1])


def _nullspace(M):
    A = as_gf2(M)
    m, n = A.shape
    if m == 0:
        return np.eye(n, dtype=np.uint8)
    R, pivots = _row_reduce(A)
    pivset = set(pivots)
    free = [c for c in range(n) if c not in pivset]
    basis = []
    for f in free:
        v = np.zeros(n, dtype=np.uint8)
        v[f] = 1
        for i, pc in enumerate(pivots):
            if R[i, f]:
                v[pc] = 1
        basis.append(v)
    return np.array(basis, dtype=np.uint8) if basis else np.zeros((0, n), np.uint8)


class _TriangularBasis:
    def __init__(self, n):
        self.n = n; self.rows = []; self.pivots = []

    def reduce(self, v):
        v = as_gf2(v).reshape(-1).copy()
        for row, pc in zip(self.rows, self.pivots):
            if v[pc]:
                v ^= row
        return v

    def add(self, v):
        rem = self.reduce(v)
        nz = np.nonzero(rem)[0]
        if nz.size == 0:
            return None
        self.rows.append(rem); self.pivots.append(int(nz[0]))
        return rem


def _quotient_basis(A, B):
    A = as_gf2(A); B = as_gf2(B)
    n = A.shape[1] if A.shape[0] else B.shape[1]
    tb = _TriangularBasis(n)
    for row in B:
        tb.add(row)
    out = []
    for row in A:
        rem = tb.add(row)
        if rem is not None:
            out.append(rem.copy())
    return np.array(out, dtype=np.uint8) if out else np.zeros((0, n), np.uint8)


def css_check_commute(Hx, Hz):
    Hx = as_gf2(Hx); Hz = as_gf2(Hz)
    if Hx.shape[1] != Hz.shape[1]:
        return False
    return int(((Hx @ Hz.T) & 1).sum()) == 0


def css_params(Hx, Hz):
    Hx = as_gf2(Hx); Hz = as_gf2(Hz)
    n = Hx.shape[1]; rx = _rank(Hx); rz = _rank(Hz)
    return n, n - rx - rz, rx, rz


def css_logicals(Hx, Hz):
    """(lx, lz): bases of X- and Z-logicals.  lz = ker(Hx)/rowspace(Hz),
    lx = ker(Hz)/rowspace(Hx)."""
    Hx = as_gf2(Hx); Hz = as_gf2(Hz)
    lz = _quotient_basis(_nullspace(Hx), Hz)
    lx = _quotient_basis(_nullspace(Hz), Hx)
    return lx, lz


# ===========================================================================
#  Solver backends (one selected backend per run)
# ===========================================================================
def _code_hash(Hx, Hz):
    """Stable hash used to reject stale checkpoints after a matrix changes."""
    h = hashlib.sha256()
    for A in (as_gf2(Hx), as_gf2(Hz)):
        h.update(str(A.shape).encode("ascii"))
        h.update(A.tobytes(order="C"))
    return h.hexdigest()


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _in_rowspace(v, rows):
    """Exact GF(2) membership test used by the independent witness checker."""
    v = as_gf2(v).reshape(1, -1)
    rows = as_gf2(rows)
    return _rank(np.vstack([rows, v])) == _rank(rows)


def validate_logical_witness(Hx, Hz, component, support, expected_weight=None):
    """Validate a reported X/Z logical directly against the CSS matrices.

    This does not call a solver and does not depend on the logical basis used by
    the MILP.  It checks kernel membership and exclusion from the corresponding
    stabilizer row space using exact GF(2) arithmetic.
    """
    Hx, Hz = as_gf2(Hx), as_gf2(Hz)
    n = Hx.shape[1]
    if (not isinstance(support, (list, tuple))
            or any(isinstance(i, (bool, np.bool_))
                   or not isinstance(i, (int, np.integer)) for i in support)):
        return False, {"reason": "support is not a list of integer indices"}
    support = [int(i) for i in support]
    if len(set(support)) != len(support) or any(i < 0 or i >= n for i in support):
        return False, {"reason": "support contains duplicate or out-of-range indices"}
    v = np.zeros(n, dtype=np.uint8)
    v[support] = 1
    weight = int(v.sum())
    if expected_weight is not None and weight != int(expected_weight):
        return False, {"reason": f"weight {weight} != expected {expected_weight}"}
    if component == "Z":
        in_kernel = not bool(((Hx @ v) & 1).any())
        nontrivial = not _in_rowspace(v, Hz)
    elif component == "X":
        in_kernel = not bool(((Hz @ v) & 1).any())
        nontrivial = not _in_rowspace(v, Hx)
    else:
        return False, {"reason": f"unknown component {component!r}"}
    details = {"component": component, "weight": weight,
               "in_kernel": in_kernel, "outside_stabilizer_rowspace": nontrivial}
    if not in_kernel:
        details["reason"] = "witness is not in the required parity-check kernel"
    elif not nontrivial:
        details["reason"] = "witness is a stabilizer, not a nontrivial logical"
    return bool(in_kernel and nontrivial), details


def _support_fingerprint(component, support):
    """Stable identifier for a component-labelled binary support."""
    payload = f"{component}:" + ",".join(str(int(i)) for i in sorted(support))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def load_qdist_component_witnesses(path, Hx, Hz, expected_code=None):
    """Load and independently validate the best X/Z witnesses from QDist output.

    ``path`` may name the per-code QDist output directory or its top-level
    ``result.json``.  The summary's component source paths are followed so both
    X and Z starts are available even though top-level ``witness.json`` stores
    only the overall winner.
    """
    if not path:
        return {}
    summary_path = os.path.abspath(os.fspath(path))
    if os.path.isdir(summary_path):
        summary_path = os.path.join(summary_path, "result.json")
    if not os.path.isfile(summary_path):
        raise ValueError(f"QDist result does not exist: {summary_path}")
    try:
        with open(summary_path, encoding="utf-8") as fh:
            summary = json.load(fh)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read QDist result {summary_path}: {exc}") from exc
    if summary.get("method") != "QDistEvol":
        raise ValueError("QDist result method must be 'QDistEvol'")
    if expected_code is not None and summary.get("code") != expected_code:
        raise ValueError(
            f"QDist result is for code {summary.get('code')!r}, expected {expected_code!r}")
    matrix_hash = _code_hash(Hx, Hz)
    if summary.get("matrix_hash") != matrix_hash:
        raise ValueError("QDist result matrix hash does not match the target code")

    witnesses = {}
    upper_bounds = summary.get("upper_bounds")
    if not isinstance(upper_bounds, dict):
        raise ValueError("QDist result is missing upper_bounds.X/Z")
    root = os.path.dirname(summary_path)
    for component in ("X", "Z"):
        entry = upper_bounds.get(component)
        if entry is None:
            continue
        if not isinstance(entry, dict) or not entry.get("source_result"):
            raise ValueError(f"QDist upper_bounds.{component} has no source_result")
        source_path = os.path.abspath(os.path.join(root, entry["source_result"]))
        try:
            with open(source_path, encoding="utf-8") as fh:
                record = json.load(fh)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"cannot read QDist {component} witness {source_path}: {exc}") from exc
        weight = record.get("weight")
        support = record.get("support")
        if (record.get("method") != "QDistEvol"
                or record.get("code") != summary.get("code")
                or record.get("matrix_hash") != matrix_hash
                or record.get("component") != component
                or weight != entry.get("d_upper")):
            raise ValueError(f"QDist {component} witness metadata is inconsistent")
        valid, verification = validate_logical_witness(
            Hx, Hz, component, support, weight)
        if not valid:
            raise ValueError(
                f"QDist {component} witness failed independent validation: "
                f"{verification.get('reason')}")
        normalized_support = sorted(int(i) for i in support)
        witnesses[component] = {
            "component": component,
            "weight": int(weight),
            "support": normalized_support,
            "support_fingerprint": _support_fingerprint(
                component, normalized_support),
            "source_result": source_path,
            "source_result_sha256": _file_sha256(source_path),
            "verification": verification,
        }
    if not witnesses:
        raise ValueError("QDist result contains no independently valid X/Z witness")
    return witnesses


def _effective_upper_bound(configured_bound, witness):
    values = []
    if configured_bound is not None:
        values.append(int(configured_bound))
    if witness is not None:
        values.append(int(witness["weight"]))
    return min(values) if values else None


def _compatible_initial_support(H, logical, witness, upper_bound):
    """Return a QDist start only when it is feasible for this logical MILP."""
    if witness is None:
        return None
    support = [int(i) for i in witness["support"]]
    if upper_bound is not None and len(support) > int(upper_bound):
        return None
    v = np.zeros(as_gf2(H).shape[1], dtype=np.uint8)
    v[support] = 1
    if ((as_gf2(H) @ v) & 1).any() or int(as_gf2(logical).ravel() @ v) % 2 != 1:
        return None
    return support


def _git_metadata():
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    try:
        commit = subprocess.run(
            ["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
            text=True, check=True, timeout=5).stdout.strip()
        status = subprocess.run(
            ["git", "-C", repo, "status", "--porcelain"], capture_output=True,
            text=True, check=True, timeout=5).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except Exception as exc:  # git metadata is useful, never required for solving
        return {"commit": None, "dirty": None, "error": str(exc)}


def _environment_metadata(cfg):
    meta = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "solver": cfg.get("solver"),
    }
    if cfg.get("solver") == "gurobi":
        try:
            import gurobipy as gp
            meta["gurobipy"] = getattr(gp, "__version__", None)
            meta["gurobi"] = ".".join(map(str, gp.gurobi.version()))
        except Exception as exc:
            meta["gurobi_version_error"] = str(exc)
    elif cfg.get("solver") == "cpsat":
        try:
            import ortools
            meta["ortools"] = ortools.__version__
        except Exception as exc:
            meta["ortools_version_error"] = str(exc)
    return meta


def _public_config(cfg):
    return {k: v for k, v in cfg.items() if not str(k).startswith("_")}


def _prepare_evidence_bundle(out_dir, cid, code_path, cfg, argv):
    """Create immutable inputs/config snapshots before solver work starts."""
    evidence = os.path.join(out_dir, "evidence")
    codes_copy = os.path.join(evidence, "codes")
    os.makedirs(codes_copy, exist_ok=True)
    for stale in ("manifest.json", "result.json", "witness.json",
                  "checkpoint.jsonl", "distances.jsonl", "run.log"):
        stale_path = os.path.join(evidence, stale)
        if os.path.exists(stale_path):
            os.remove(stale_path)
    os.makedirs(os.path.join(evidence, "solver_logs"), exist_ok=True)
    if cfg.get("save_mps_models"):
        os.makedirs(os.path.join(evidence, "models"), exist_ok=True)

    shutil.copy2(code_path, os.path.join(codes_copy, f"{cid}.npz"))
    shutil.copy2(os.path.abspath(__file__), os.path.join(evidence, "compute_distance.py"))
    req = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
    if os.path.exists(req):
        shutil.copy2(req, os.path.join(evidence, "requirements.txt"))
    environment = _environment_metadata(cfg)
    lock = [f"numpy=={environment['numpy']}"]
    if environment.get("gurobipy"):
        lock.append(f"gurobipy=={environment['gurobipy']}")
    elif environment.get("ortools"):
        lock.append(f"ortools=={environment['ortools']}")
    with open(os.path.join(evidence, "requirements-lock.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lock) + "\n")

    effective = _public_config(cfg)
    _write_json(os.path.join(evidence, "effective_config.json"), effective)
    reproduce = dict(effective)
    reproduce.update({"codes_dir": "codes", "out_dir": "reproduced_results",
                      "target": cid, "resume": False})
    _write_json(os.path.join(evidence, "reproduce_config.json"), reproduce)
    with open(os.path.join(evidence, "REPRODUCE.txt"), "w", encoding="utf-8") as fh:
        fh.write("pip install -r requirements-lock.txt\n")
        fh.write(f"python compute_distance.py {cid} --config reproduce_config.json\n")
        fh.write("\nVerify this evidence bundle without Gurobi:\n")
        fh.write("python compute_distance.py --verify-evidence .\n")

    run_meta = {
        "schema_version": 1,
        "started_at_utc": _utc_now(),
        "argv": list(argv),
        "working_directory": os.getcwd(),
        "input_code_filename": os.path.basename(code_path),
        "input_code_sha256": _file_sha256(code_path),
        "matrix_hash": None,
        "tool_sha256": _file_sha256(__file__),
        "environment": environment,
        "git": _git_metadata(),
    }
    _write_json(os.path.join(evidence, "run_metadata.json"), run_meta)
    return evidence, run_meta


def _artifact_hashes(evidence_dir):
    hashes = {}
    for root, dirs, files in os.walk(evidence_dir):
        dirs[:] = sorted(d for d in dirs if d not in {"reproduced_results", "__pycache__"})
        for name in sorted(files):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, evidence_dir).replace(os.sep, "/")
            if rel == "manifest.json" or name.endswith(".tmp"):
                continue
            hashes[rel] = _file_sha256(path)
    return hashes


def solve_logical(H, gen, max_time, threads, solver="gurobi",
                  known_upper_bound=None, gurobi_mip_focus=3,
                  log_file=None, model_file=None, seed=0,
                  soft_mem_limit_gb=None, nodefile_start_gb=None,
                  nodefile_dir=None, solution_limit=None,
                  heuristics=None, initial_support=None):
    """Dispatch one per-logical optimization to exactly one selected backend."""
    if solver == "gurobi":
        return _solve_logical_gurobi(H, gen, max_time, threads,
                                     known_upper_bound, gurobi_mip_focus,
                                     log_file, model_file, seed,
                                     soft_mem_limit_gb, nodefile_start_gb,
                                     nodefile_dir, solution_limit, heuristics,
                                     initial_support)
    if solver == "cpsat":
        return _solve_logical_cpsat(H, gen, max_time, threads,
                                    known_upper_bound)
    raise ValueError(f"unknown solver backend {solver!r}; use 'gurobi' or 'cpsat'")


def _solve_logical_cpsat(H, gen, max_time, threads, known_upper_bound=None):
    """min weight x with H x = 0 (mod 2) and gen . x = 1 (mod 2).
    Returns dict(weight, proven, lower_bound, wall_ms, status)."""
    from ortools.sat.python import cp_model

    H = as_gf2(H); gen = as_gf2(gen).ravel()
    r, n = H.shape
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    for j in range(r):
        supp = np.nonzero(H[j])[0]
        if supp.size == 0:
            continue
        s = m.NewIntVar(0, int(supp.size) // 2, f"s{j}")
        m.Add(sum(x[int(i)] for i in supp) == 2 * s)
    gsupp = np.nonzero(gen)[0]
    t = m.NewIntVar(0, (int(gsupp.size) - 1) // 2, "t")
    m.Add(sum(x[int(i)] for i in gsupp) == 2 * t + 1)
    if known_upper_bound is not None:
        m.Add(sum(x) <= int(known_upper_bound))
    m.Minimize(sum(x))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(max_time)
    solver.parameters.num_search_workers = max(1, int(threads))
    t0 = time.perf_counter()
    status = solver.Solve(m)
    wall_ms = int((time.perf_counter() - t0) * 1000)

    proven = status == cp_model.OPTIMAL
    have = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    weight = int(round(solver.ObjectiveValue())) if have else None
    bnd = getattr(solver, "BestObjectiveBound", None)
    bnd = bnd() if callable(bnd) else bnd
    lb = int(math.ceil(bnd - 1e-6)) if bnd is not None else None
    if status == cp_model.INFEASIBLE and known_upper_bound is not None:
        lb = int(known_upper_bound) + 1
    if proven and weight is not None:
        lb = weight
    return {"weight": weight, "proven": bool(proven), "lower_bound": lb,
            "wall_ms": wall_ms, "status": int(status),
            "status_name": solver.StatusName(status), "solver": "cpsat",
            "upper_bound_cap": known_upper_bound,
            "witness_support": ([i for i, xi in enumerate(x) if solver.Value(xi)]
                                if have else None)}


def _solve_logical_gurobi(H, gen, max_time, threads, known_upper_bound=None,
                          mip_focus=3, log_file=None, model_file=None, seed=0,
                          soft_mem_limit_gb=None, nodefile_start_gb=None,
                          nodefile_dir=None, solution_limit=None,
                          heuristics=None, initial_support=None):
    """Direct gurobipy MILP for one logical generator, with rigorous bounds."""
    import gurobipy as gp

    H = as_gf2(H); gen = as_gf2(gen).ravel()
    r, n = H.shape
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model(env=env)
    try:
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = float(max_time)
        model.Params.Threads = max(1, int(threads))
        model.Params.MIPGap = 0.0
        model.Params.MIPFocus = int(mip_focus)
        model.Params.Seed = int(seed)
        if soft_mem_limit_gb is not None:
            model.Params.SoftMemLimit = float(soft_mem_limit_gb)
        if nodefile_start_gb is not None:
            model.Params.NodefileStart = float(nodefile_start_gb)
        if nodefile_dir:
            os.makedirs(os.path.abspath(nodefile_dir), exist_ok=True)
            model.Params.NodefileDir = os.path.abspath(nodefile_dir)
        if solution_limit is not None:
            model.Params.SolutionLimit = max(1, int(solution_limit))
        if heuristics is not None:
            model.Params.Heuristics = float(heuristics)
        if log_file:
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
            if os.path.exists(log_file):
                os.remove(log_file)
            model.Params.LogToConsole = 0
            model.Params.LogFile = os.path.abspath(log_file)
            model.Params.OutputFlag = 1

        x = model.addVars(n, vtype=gp.GRB.BINARY, name="x")
        normalized_start = None
        if initial_support is not None:
            normalized_start = sorted(int(i) for i in initial_support)
            if (len(set(normalized_start)) != len(normalized_start)
                    or any(i < 0 or i >= n for i in normalized_start)):
                raise ValueError(
                    "initial_support contains duplicate or out-of-range indices")
            start_vector = np.zeros(n, dtype=np.uint8)
            start_vector[normalized_start] = 1
            if (((H @ start_vector) & 1).any()
                    or int(gen @ start_vector) % 2 != 1):
                raise ValueError("initial_support is infeasible for this logical MILP")
            if (known_upper_bound is not None
                    and len(normalized_start) > int(known_upper_bound)):
                raise ValueError("initial_support exceeds known_upper_bound")
            for index in range(n):
                x[index].Start = 1.0 if index in normalized_start else 0.0
        objective = gp.quicksum(x[i] for i in range(n))
        for j in range(r):
            supp = np.nonzero(H[j])[0]
            if supp.size == 0:
                continue
            slack = model.addVar(vtype=gp.GRB.INTEGER, lb=0,
                                 ub=int(supp.size) // 2, name=f"sH{j}")
            model.addConstr(gp.quicksum(x[int(i)] for i in supp) == 2 * slack,
                            name=f"H{j}")
        gsupp = np.nonzero(gen)[0]
        slack = model.addVar(vtype=gp.GRB.INTEGER, lb=0,
                             ub=(int(gsupp.size) - 1) // 2, name="sL")
        model.addConstr(gp.quicksum(x[int(i)] for i in gsupp) == 2 * slack + 1,
                        name="logical")
        if known_upper_bound is not None:
            model.addConstr(objective <= int(known_upper_bound), name="known_ub")
        model.setObjective(objective, gp.GRB.MINIMIZE)
        if model_file:
            os.makedirs(os.path.dirname(os.path.abspath(model_file)), exist_ok=True)
            model.update()
            model.write(os.path.abspath(model_file))

        t0 = time.perf_counter()
        model.optimize()
        wall_ms = int((time.perf_counter() - t0) * 1000)
        status = int(model.Status)
        have = model.SolCount > 0
        weight = int(round(model.ObjVal)) if have else None
        bound = float(model.ObjBound)
        lb = int(math.ceil(bound - 1e-6)) if math.isfinite(bound) else None
        if status == gp.GRB.INFEASIBLE and known_upper_bound is not None:
            lb = int(known_upper_bound) + 1
        proven = status == gp.GRB.OPTIMAL
        if proven and weight is not None:
            lb = weight
        support = [i for i in range(n) if x[i].X > 0.5] if have else None
        if support is not None:
            v = np.zeros(n, dtype=np.uint8); v[support] = 1
            if ((H @ v) & 1).any() or int(gen @ v) % 2 != 1 or len(support) != weight:
                raise RuntimeError("Gurobi returned an invalid logical witness")
        gap = float(model.MIPGap) if have and math.isfinite(float(model.MIPGap)) else None
        return {"weight": weight, "proven": bool(proven), "lower_bound": lb,
                "wall_ms": wall_ms, "status": status,
                "status_name": _gurobi_status_name(status, gp), "solver": "gurobi",
                "upper_bound_cap": known_upper_bound, "gap": gap,
                "nodes": int(model.NodeCount), "witness_support": support,
                "gurobi_seed": int(seed),
                "soft_mem_limit_gb": soft_mem_limit_gb,
                "nodefile_start_gb": nodefile_start_gb,
                "nodefile_dir": (os.path.abspath(nodefile_dir)
                                 if nodefile_dir else None),
                "solution_limit": solution_limit,
                "heuristics": heuristics,
                "initial_support_weight": (len(normalized_start)
                                           if normalized_start is not None else None),
                "initial_support_fingerprint": (
                    _support_fingerprint("unlabelled", normalized_start)
                    if normalized_start is not None else None)}
    finally:
        model.dispose()
        env.dispose()


def _gurobi_status_name(status, gp):
    names = {
        gp.GRB.LOADED: "LOADED", gp.GRB.OPTIMAL: "OPTIMAL",
        gp.GRB.INFEASIBLE: "INFEASIBLE", gp.GRB.INF_OR_UNBD: "INF_OR_UNBD",
        gp.GRB.UNBOUNDED: "UNBOUNDED", gp.GRB.CUTOFF: "CUTOFF",
        gp.GRB.ITERATION_LIMIT: "ITERATION_LIMIT", gp.GRB.NODE_LIMIT: "NODE_LIMIT",
        gp.GRB.TIME_LIMIT: "TIME_LIMIT", gp.GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        gp.GRB.INTERRUPTED: "INTERRUPTED", gp.GRB.NUMERIC: "NUMERIC",
        gp.GRB.SUBOPTIMAL: "SUBOPTIMAL", gp.GRB.INPROGRESS: "INPROGRESS",
        gp.GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
    }
    return names.get(status, str(status))


def feasible_leq(H, Lg, cap, max_time, threads, solver="gurobi",
                 gurobi_mip_focus=3):
    if solver == "gurobi":
        return _feasible_leq_gurobi(H, Lg, cap, max_time, threads,
                                    gurobi_mip_focus)
    if solver == "cpsat":
        return _feasible_leq_cpsat(H, Lg, cap, max_time, threads)
    raise ValueError(f"unknown solver backend {solver!r}; use 'gurobi' or 'cpsat'")


def _feasible_leq_cpsat(H, Lg, cap, max_time, threads):
    """Does a nontrivial logical (x in ker(H), anticommuting with some row of Lg)
    of weight <= cap exist?  Returns ('unsat'|'sat'|'unknown', witness_weight)."""
    from ortools.sat.python import cp_model

    H = as_gf2(H); Lg = as_gf2(Lg)
    r, n = H.shape; k = Lg.shape[0]
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    for j in range(r):
        supp = np.nonzero(H[j])[0]
        if supp.size == 0:
            continue
        s = m.NewIntVar(0, int(supp.size) // 2, f"s{j}")
        m.Add(sum(x[int(i)] for i in supp) == 2 * s)
    pL = [m.NewBoolVar(f"p{j}") for j in range(k)]
    for j in range(k):
        supp = np.nonzero(Lg[j])[0]
        if supp.size == 0:
            m.Add(pL[j] == 0); continue
        sl = m.NewIntVar(0, int(supp.size) // 2, f"sL{j}")
        m.Add(sum(x[int(i)] for i in supp) == 2 * sl + pL[j])
    m.Add(sum(pL) >= 1)
    m.Add(sum(x) <= int(cap))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(max_time)
    solver.parameters.num_search_workers = max(1, int(threads))
    status = solver.Solve(m)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "sat", int(round(sum(solver.Value(xi) for xi in x)))
    if status == cp_model.INFEASIBLE:
        return "unsat", None
    return "unknown", None


def _feasible_leq_gurobi(H, Lg, cap, max_time, threads, mip_focus=3):
    """Gurobi decision model: is any nontrivial logical of weight <= cap present?"""
    import gurobipy as gp

    H = as_gf2(H); Lg = as_gf2(Lg)
    r, n = H.shape; k = Lg.shape[0]
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model(env=env)
    try:
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = float(max_time)
        model.Params.Threads = max(1, int(threads))
        model.Params.MIPFocus = int(mip_focus)
        x = model.addVars(n, vtype=gp.GRB.BINARY, name="x")
        weight = gp.quicksum(x[i] for i in range(n))
        for j in range(r):
            supp = np.nonzero(H[j])[0]
            if supp.size == 0:
                continue
            slack = model.addVar(vtype=gp.GRB.INTEGER, lb=0,
                                 ub=int(supp.size) // 2, name=f"sH{j}")
            model.addConstr(gp.quicksum(x[int(i)] for i in supp) == 2 * slack)
        parity = []
        for j in range(k):
            supp = np.nonzero(Lg[j])[0]
            pj = model.addVar(vtype=gp.GRB.BINARY, name=f"p{j}")
            parity.append(pj)
            if supp.size == 0:
                model.addConstr(pj == 0)
                continue
            slack = model.addVar(vtype=gp.GRB.INTEGER, lb=0,
                                 ub=int(supp.size) // 2, name=f"sL{j}")
            model.addConstr(gp.quicksum(x[int(i)] for i in supp) == 2 * slack + pj)
        model.addConstr(gp.quicksum(parity) >= 1)
        model.addConstr(weight <= int(cap))
        model.setObjective(0.0)
        model.optimize()
        if model.SolCount > 0:
            support = [i for i in range(n) if x[i].X > 0.5]
            return "sat", len(support)
        if model.Status == gp.GRB.INFEASIBLE:
            return "unsat", None
        return "unknown", None
    finally:
        model.dispose()
        env.dispose()


# ===========================================================================
#  Process-pool task workers (module-level -> picklable)
# ===========================================================================
def _phase1_worker(task):
    (code, matrix_hash, comp, gi, H, gen, tlim, thr, solver, known_ub,
     focus, log_file, model_file, seed, soft_mem_limit_gb,
     nodefile_start_gb, nodefile_dir, solution_limit, heuristics,
     initial_support, initial_source, qdist_support_fingerprint) = task
    r = solve_logical(H, gen, tlim, thr, solver, known_ub, focus,
                      log_file, model_file, seed, soft_mem_limit_gb,
                      nodefile_start_gb, nodefile_dir, solution_limit,
                      heuristics, initial_support)
    solver_log = (f"solver_logs/{os.path.basename(log_file)}" if log_file else None)
    model_artifact = (f"models/{os.path.basename(model_file)}" if model_file else None)
    return {"kind": "logical", "code": code, "matrix_hash": matrix_hash,
            "comp": comp, "gen": gi, "time_limit_s": tlim,
            "threads": thr, "solver_log": solver_log,
            "model_file": model_artifact,
            "initial_witness_source": initial_source,
            "qdist_support_fingerprint": qdist_support_fingerprint,
            **r}


def _phase2_worker(task):
    """Full lower-bound ratchet for one (code, component)."""
    code, matrix_hash, comp, H, Lg, start, ub, tlim, thr, solver, focus = task
    proven_lb, exact, ub_c = None, None, ub
    steps, cap = [], int(start)
    while cap <= ub - 1:
        t0 = time.perf_counter()
        res, w = feasible_leq(H, Lg, cap, tlim, thr, solver, focus)
        steps.append({"cap": cap, "result": res, "witness": w,
                      "ms": int((time.perf_counter() - t0) * 1000)})
        if res == "unsat":
            proven_lb = cap + 1; cap += 1
        elif res == "sat":
            ub_c = min(ub_c, w)
            if proven_lb is not None and proven_lb >= cap:
                exact = w
            break
        else:
            break
    return {"kind": "ratchet", "code": code, "matrix_hash": matrix_hash,
            "comp": comp, "solver": solver, "time_limit_s": tlim,
            "threads": thr, "ratchet_start": start, "ub_input": ub,
            "lb": proven_lb, "ub": ub_c, "exact": exact, "steps": steps}


# ===========================================================================
#  Orchestration
# ===========================================================================
def _log(msg, out_dir):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(out_dir, "log.txt"), "a") as fh:
        fh.write(line + "\n")


def list_codes(codes_dir):
    """Return {stem: path} for every *.npz in codes_dir."""
    return {os.path.splitext(os.path.basename(p))[0]: p
            for p in sorted(glob.glob(os.path.join(codes_dir, "*.npz")))}


def resolve_one_code(codes_dir, target):
    """Resolve `target` to exactly one (code_id, Hx, Hz).  Accepts a filename stem,
    a full filename, or a bare node id if it matches a single file."""
    stems = list_codes(codes_dir)
    if not stems:
        raise FileNotFoundError(f"no *.npz in {codes_dir}/")
    t = target[:-4] if target.endswith(".npz") else target
    if t in stems:
        path = stems[t]
    else:
        hits = [s for s in stems if s == t or s.startswith(t) or t in s]
        if len(hits) == 1:
            path = stems[hits[0]]
        elif not hits:
            raise FileNotFoundError(
                f"no code matches '{target}' in {codes_dir}/ (have: {', '.join(stems)})")
        else:
            raise ValueError(f"'{target}' is ambiguous -> {', '.join(hits)}")
    cid = os.path.splitext(os.path.basename(path))[0]
    with np.load(path, allow_pickle=False) as z:
        if "Hx" not in z or "Hz" not in z:
            raise ValueError(f"{path} needs arrays 'Hx' and 'Hz' (found {list(z.files)})")
        Hx, Hz = z["Hx"].copy(), z["Hz"].copy()
    return cid, Hx, Hz


def _load_checkpoint(path):
    done = {}
    if not os.path.exists(path):
        return done
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["kind"] == "logical":
                done[("logical", rec["code"], rec["comp"], rec["gen"])] = rec
            elif rec["kind"] == "ratchet":
                done[("ratchet", rec["code"], rec["comp"])] = rec
    return done


def _append_checkpoint(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _aggregate_phase1(code_recs, known_upper_bound=None, expected_count=None):
    """From a code's per-logical records -> (d_upper, exact, d_lower_p1, all_proven)."""
    solver_incs = [r["weight"] for r in code_recs if r["weight"] is not None]
    incs = list(solver_incs)
    if known_upper_bound is not None:
        incs.append(int(known_upper_bound))
    d_upper = min(incs) if incs else None
    complete = bool(code_recs) and (expected_count is None or len(code_recs) == expected_count)
    all_proven = complete and all(r["proven"] for r in code_recs)
    # A configured number helps prune, but exact output still requires a solver-validated
    # witness at the reported upper bound.  This catches typos/guesses in known_upper_bound.
    upper_validated = d_upper is not None and any(w <= d_upper for w in solver_incs)
    exact_via_lb = complete and upper_validated and d_upper is not None and all(
        (r["lower_bound"] is not None and r["lower_bound"] >= d_upper) for r in code_recs)
    lbs = [r["lower_bound"] for r in code_recs if r["lower_bound"] is not None]
    d_lower_p1 = min(lbs) if complete and lbs and len(lbs) == len(code_recs) else None
    return d_upper, (all_proven or exact_via_lb), d_lower_p1, all_proven


def _select_final_witness(code, matrix_hash, Hx, Hz, code_recs, weight):
    """Select and independently validate the solver witness establishing d <= weight."""
    if weight is None:
        return None
    candidates = sorted(
        (r for r in code_recs
         if r.get("weight") == int(weight) and r.get("witness_support") is not None),
        key=lambda r: (r.get("comp", ""), int(r.get("gen", 0))))
    for rec in candidates:
        ok, details = validate_logical_witness(
            Hx, Hz, rec.get("comp"), rec.get("witness_support"), weight)
        if ok:
            return {
                "schema_version": 1,
                "code": code,
                "matrix_hash": matrix_hash,
                "component": rec["comp"],
                "generator_index": int(rec["gen"]),
                "weight": int(weight),
                "support": [int(i) for i in rec["witness_support"]],
                "verification": details,
                "source_solver": rec.get("solver"),
                "source_status": rec.get("status_name"),
            }
    return None


def _finalize_evidence_bundle(evidence_dir, run_meta, verdict, witness,
                              matrix_hash, checkpoint_path, result_path, log_path):
    """Freeze final solver records and write a hash manifest for publication."""
    if not evidence_dir:
        return
    run_meta = dict(run_meta)
    run_meta["matrix_hash"] = matrix_hash
    run_meta["finished_at_utc"] = _utc_now()
    _write_json(os.path.join(evidence_dir, "run_metadata.json"), run_meta)
    _write_json(os.path.join(evidence_dir, "result.json"), verdict)
    if witness is not None:
        _write_json(os.path.join(evidence_dir, "witness.json"), witness)
    for src, dst in ((checkpoint_path, "checkpoint.jsonl"),
                     (result_path, "distances.jsonl"),
                     (log_path, "run.log")):
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(evidence_dir, dst))
    manifest = {
        "schema_version": 1,
        "code": verdict.get("code"),
        "matrix_hash": matrix_hash,
        "distance": verdict.get("d_upper") if verdict.get("exact") else None,
        "exact": bool(verdict.get("exact")),
        "proof_level": verdict.get("proof_level"),
        "independently_certified": False,
        "claim": (
            "The lower bound is solver-attested by the recorded Gurobi/CP-SAT "
            "global bounds. The included checker independently validates hashes, "
            "aggregation, and the explicit logical witness; it does not replace "
            "the solver lower-bound proof with a formal certificate."
        ),
        "artifacts_sha256": _artifact_hashes(evidence_dir),
    }
    _write_json(os.path.join(evidence_dir, "manifest.json"), manifest)


def verify_evidence_bundle(evidence_dir):
    """Verify a saved bundle without importing or invoking a MILP solver."""
    evidence_dir = os.path.abspath(evidence_dir)
    errors, checks = [], []
    required = ["manifest.json", "result.json", "run_metadata.json",
                "checkpoint.jsonl", "effective_config.json"]
    for name in required:
        if not os.path.exists(os.path.join(evidence_dir, name)):
            errors.append(f"missing {name}")
    if errors:
        return False, checks, errors
    with open(os.path.join(evidence_dir, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    with open(os.path.join(evidence_dir, "result.json"), encoding="utf-8") as fh:
        result = json.load(fh)
    with open(os.path.join(evidence_dir, "effective_config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)

    for rel, expected in manifest.get("artifacts_sha256", {}).items():
        path = os.path.join(evidence_dir, *rel.split("/"))
        if not os.path.exists(path):
            errors.append(f"hashed artifact is missing: {rel}")
        elif _file_sha256(path) != expected:
            errors.append(f"SHA-256 mismatch: {rel}")
    if not errors:
        checks.append("artifact SHA-256 hashes")

    cid = result.get("code")
    code_path = os.path.join(evidence_dir, "codes", f"{cid}.npz")
    if not os.path.exists(code_path):
        errors.append(f"missing codes/{cid}.npz")
        return False, checks, errors
    with np.load(code_path, allow_pickle=False) as z:
        Hx, Hz = z["Hx"], z["Hz"]
    if not css_check_commute(Hx, Hz):
        errors.append("bundled matrices do not define a commuting CSS code")
    matrix_hash = _code_hash(Hx, Hz)
    if matrix_hash != result.get("matrix_hash") or matrix_hash != manifest.get("matrix_hash"):
        errors.append("canonical matrix hash does not match result/manifest")
    else:
        checks.append("CSS matrices and canonical matrix hash")

    n, k, _, _ = css_params(Hx, Hz)
    if n != result.get("n") or k != result.get("k"):
        errors.append(f"computed [[{n},{k}]] parameters do not match result")

    witness_path = os.path.join(evidence_dir, "witness.json")
    if k <= 0:
        if result.get("d_upper") is not None:
            errors.append("k<=0 code must not report a finite logical distance")
        else:
            checks.append("no logical qubits (k<=0)")
    elif not os.path.exists(witness_path):
        errors.append("missing witness.json")
    else:
        with open(witness_path, encoding="utf-8") as fh:
            witness = json.load(fh)
        ok, details = validate_logical_witness(
            Hx, Hz, witness.get("component"), witness.get("support"),
            witness.get("weight"))
        if not ok:
            errors.append(f"invalid logical witness: {details.get('reason')}")
        elif witness.get("weight") != result.get("d_upper"):
            errors.append("witness weight does not equal the reported upper bound")
        else:
            checks.append(f"explicit weight-{witness['weight']} logical witness")

    done = _load_checkpoint(os.path.join(evidence_dir, "checkpoint.jsonl"))
    recs = [r for key, r in done.items() if key[0] == "logical" and key[1] == cid]
    expected_count = 2 * k
    if expected_count == 0 and not recs:
        checks.append("zero per-logical instances, as expected for k<=0")
    elif len(recs) != expected_count:
        errors.append(f"have {len(recs)} per-logical records, expected {expected_count}")
    else:
        d_up, exact, d_lo, _ = _aggregate_phase1(
            recs, cfg.get("known_upper_bound"), expected_count=expected_count)
        if d_up != result.get("d_upper") or d_lo != result.get("d_lower"):
            errors.append("checkpoint aggregation does not reproduce reported bounds")
        if bool(exact) != bool(result.get("exact")):
            errors.append("checkpoint aggregation does not reproduce exact flag")
        if not errors:
            checks.append("all per-logical records and bound aggregation")

    if result.get("exact") and not manifest.get("independently_certified", False):
        checks.append("proof level: solver-attested global optimality (not a formal certificate)")
    return not errors, checks, errors


def _logical_record_reusable(rec, matrix_hash, cfg, upper_bound=None,
                             qdist_support_fingerprint=None):
    """Reuse only records from the same matrices, backend, cap, and adequate budget."""
    if not rec:
        return False
    # A worker/process failure is not completed solver work.  In particular,
    # BrokenProcessPool marks every still-running or pending future as failed
    # after a single worker is killed; those units must be retried even when
    # their recorded time-limit matches the current configuration.
    if rec.get("error"):
        return False
    if rec.get("matrix_hash") != matrix_hash or rec.get("solver") != cfg["solver"]:
        return False
    evidence_dir = cfg.get("_evidence_dir")
    if (cfg.get("emit_reproducibility_bundle") and cfg.get("save_solver_logs")
            and cfg.get("solver") == "gurobi"):
        rel = rec.get("solver_log")
        if not rel or not evidence_dir or not os.path.exists(os.path.join(evidence_dir, rel)):
            return False
    if (cfg.get("emit_reproducibility_bundle") and cfg.get("save_mps_models")
            and cfg.get("solver") == "gurobi"):
        rel = rec.get("model_file")
        if not rel or not evidence_dir or not os.path.exists(os.path.join(evidence_dir, rel)):
            return False
    # A proven optimum remains valid when an upper-bound cutoff changes: an
    # upper cutoff never removes any solution lighter than that optimum.  This
    # lets a solver-validated global incumbent discovered in an earlier run be
    # fed back into only the unresolved models without recomputing proven ones.
    if rec.get("proven"):
        return True
    if rec.get("upper_bound_cap") != upper_bound:
        return False
    if rec.get("qdist_support_fingerprint") != qdist_support_fingerprint:
        return False
    known_ub = upper_bound
    if known_ub is not None and rec.get("lower_bound") is not None:
        if rec["lower_bound"] >= int(known_ub):
            return True
    return float(rec.get("time_limit_s", 0)) >= float(cfg["per_logical_time_limit_s"])


def _ratchet_record_reusable(rec, matrix_hash, cfg, ub):
    if not rec:
        return False
    return (rec.get("matrix_hash") == matrix_hash
            and rec.get("solver") == cfg["solver"]
            and rec.get("ratchet_start") == cfg["ratchet_start"]
            and rec.get("ub_input") == ub
            and float(rec.get("time_limit_s", 0)) >= float(cfg["ratchet_time_limit_s"]))


def _parse_cli(argv):
    parser = argparse.ArgumentParser(
        description="Compute or verify a reproducible CSS distance result.")
    parser.add_argument("target", nargs="?", help="code filename/stem or unique node id")
    parser.add_argument(
        "--config", help="JSON config; relative codes_dir/out_dir are resolved beside this file")
    parser.add_argument("--out-dir", help="override the configured output root")
    parser.add_argument("--no-resume", action="store_true", help="ignore existing checkpoint")
    parser.add_argument(
        "--verify-evidence", metavar="DIR",
        help="verify a saved evidence bundle without running/importing a solver")
    return parser.parse_args(argv)


def _load_effective_config(args):
    cfg = dict(CONFIG)
    if args.config:
        config_path = os.path.abspath(args.config)
        with open(config_path, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError("config JSON must contain an object")
        cfg.update(loaded)
        base = os.path.dirname(config_path)
        for key in ("codes_dir", "out_dir", "qdist_result_path"):
            if cfg.get(key) and not os.path.isabs(cfg[key]):
                cfg[key] = os.path.join(base, cfg[key])
    elif cfg.get("qdist_result_path") and not os.path.isabs(cfg["qdist_result_path"]):
        cfg["qdist_result_path"] = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), cfg["qdist_result_path"])
    if args.out_dir:
        cfg["out_dir"] = os.path.abspath(args.out_dir)
    if args.no_resume:
        cfg["resume"] = False
    return cfg


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    args = _parse_cli(argv)
    if args.verify_evidence:
        ok, checks, errors = verify_evidence_bundle(args.verify_evidence)
        for check in checks:
            print(f"PASS {check}")
        for error in errors:
            print(f"FAIL {error}")
        print("VERIFIED" if ok else "VERIFICATION FAILED")
        return 0 if ok else 2
    try:
        cfg = _load_effective_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"configuration error: {exc}")
        return 2
    cores = os.cpu_count() or 2
    if cfg.get("solver") not in {"gurobi", "cpsat"}:
        raise ValueError("CONFIG['solver'] must be 'gurobi' or 'cpsat'")
    if cfg.get("known_upper_bound") is not None:
        cfg["known_upper_bound"] = int(cfg["known_upper_bound"])
        if cfg["known_upper_bound"] <= 0:
            raise ValueError("CONFIG['known_upper_bound'] must be a positive witness weight")

    target = (args.target or cfg.get("target", "")).strip()
    if not target:
        avail = list(list_codes(cfg["codes_dir"]))
        print("No target set. Pass a code on the CLI or set CONFIG['target']:\n"
              "  python compute_distance.py <code>\n"
              f"Available codes in {cfg['codes_dir']}/:")
        for a in avail:
            print("   ", a)
        return 1
    try:
        cid, Hx, Hz = resolve_one_code(cfg["codes_dir"], target)
    except (FileNotFoundError, ValueError) as e:
        print(f"target '{target}': {e}")
        return 1
    codes = [(cid, Hx, Hz)]
    code_path = list_codes(cfg["codes_dir"])[cid]

    out_dir = os.path.join(cfg["out_dir"], cid)     # per-code: results/<code>/
    os.makedirs(out_dir, exist_ok=True)
    evidence_dir, run_meta = None, None
    if cfg.get("emit_reproducibility_bundle"):
        evidence_dir, run_meta = _prepare_evidence_bundle(
            out_dir, cid, code_path, cfg, argv)
    cfg["_evidence_dir"] = evidence_dir
    ckpt = os.path.join(out_dir, "checkpoint.jsonl")
    _log(f"target={cid} ; solver={cfg['solver']} ; cores={cores} ; "
         f"known_ub={cfg.get('known_upper_bound')} ; results -> {out_dir}/", out_dir)

    done = _load_checkpoint(ckpt) if cfg["resume"] else {}
    if done:
        _log(f"resume: {len(done)} completed unit(s) in checkpoint", out_dir)

    # ---- metadata + validity per code ----
    meta = {}
    for cid, Hx, Hz in codes:
        if not css_check_commute(Hx, Hz):
            meta[cid] = {"valid": False, "reason": "Hx Hz^T != 0"}
            _log(f"{cid}: INVALID CSS (Hx Hz^T != 0) -- skipped", out_dir)
            continue
        n, k, rx, rz = css_params(Hx, Hz)
        lx, lz = css_logicals(Hx, Hz)
        meta[cid] = {"valid": True, "n": n, "k": k, "lx": lx, "lz": lz,
                     "Hx": Hx, "Hz": Hz, "matrix_hash": _code_hash(Hx, Hz)}
        try:
            qdist_witnesses = load_qdist_component_witnesses(
                cfg.get("qdist_result_path"), Hx, Hz, expected_code=cid)
        except ValueError as exc:
            print(f"QDist witness configuration error: {exc}")
            return 2
        meta[cid]["qdist_witnesses"] = qdist_witnesses
        if qdist_witnesses:
            summary = ", ".join(
                f"{component}=w{record['weight']}"
                for component, record in sorted(qdist_witnesses.items()))
            _log(f"validated QDist MIP starts: {summary}", out_dir)

    # ---- Phase 1: per-logical (upper bound + exact) ----
    p1_tasks = []
    def artifact_paths(comp, gi):
        if not evidence_dir or cfg["solver"] != "gurobi":
            return None, None
        log_file = (os.path.join(evidence_dir, "solver_logs", f"{comp}_{gi:04d}.log")
                    if cfg.get("save_solver_logs") else None)
        model_file = (os.path.join(evidence_dir, "models", f"{comp}_{gi:04d}.mps")
                      if cfg.get("save_mps_models") else None)
        return log_file, model_file

    for cid, m in meta.items():
        if not m["valid"] or m["k"] <= 0:
            continue
        qdist_witnesses = m.get("qdist_witnesses", {})
        for gi, g in enumerate(m["lx"]):
            key = ("logical", cid, "Z", gi)
            qdist_witness = qdist_witnesses.get("Z")
            upper_bound = _effective_upper_bound(
                cfg.get("known_upper_bound"), qdist_witness)
            initial_support = _compatible_initial_support(
                m["Hx"], g, qdist_witness, upper_bound)
            if cfg["solver"] != "gurobi":
                initial_support = None
            initial_fingerprint = (
                qdist_witness["support_fingerprint"]
                if initial_support is not None else None)
            if not _logical_record_reusable(
                    done.get(key), m["matrix_hash"], cfg, upper_bound,
                    initial_fingerprint):
                log_file, model_file = artifact_paths("Z", gi)
                p1_tasks.append((cid, m["matrix_hash"], "Z", gi, m["Hx"], g,
                                 cfg["per_logical_time_limit_s"], cfg["threads_per_task"],
                                 cfg["solver"], upper_bound,
                                 cfg.get("gurobi_mip_focus", 3), log_file, model_file,
                                 cfg.get("gurobi_seed", 0),
                                 cfg.get("gurobi_soft_mem_limit_gb"),
                                 cfg.get("gurobi_nodefile_start_gb"),
                                 cfg.get("gurobi_nodefile_dir"),
                                 cfg.get("gurobi_solution_limit"),
                                 cfg.get("gurobi_heuristics"),
                                 initial_support,
                                 (qdist_witness.get("source_result")
                                  if initial_support is not None else None),
                                 initial_fingerprint))
        for gi, g in enumerate(m["lz"]):
            key = ("logical", cid, "X", gi)
            qdist_witness = qdist_witnesses.get("X")
            upper_bound = _effective_upper_bound(
                cfg.get("known_upper_bound"), qdist_witness)
            initial_support = _compatible_initial_support(
                m["Hz"], g, qdist_witness, upper_bound)
            if cfg["solver"] != "gurobi":
                initial_support = None
            initial_fingerprint = (
                qdist_witness["support_fingerprint"]
                if initial_support is not None else None)
            if not _logical_record_reusable(
                    done.get(key), m["matrix_hash"], cfg, upper_bound,
                    initial_fingerprint):
                log_file, model_file = artifact_paths("X", gi)
                p1_tasks.append((cid, m["matrix_hash"], "X", gi, m["Hz"], g,
                                 cfg["per_logical_time_limit_s"], cfg["threads_per_task"],
                                 cfg["solver"], upper_bound,
                                 cfg.get("gurobi_mip_focus", 3), log_file, model_file,
                                 cfg.get("gurobi_seed", 0),
                                 cfg.get("gurobi_soft_mem_limit_gb"),
                                 cfg.get("gurobi_nodefile_start_gb"),
                                 cfg.get("gurobi_nodefile_dir"),
                                 cfg.get("gurobi_solution_limit"),
                                 cfg.get("gurobi_heuristics"),
                                 initial_support,
                                 (qdist_witness.get("source_result")
                                  if initial_support is not None else None),
                                 initial_fingerprint))

    pw = min(len(p1_tasks), cfg["pool_workers"] or cores) if p1_tasks else 0
    start_count = sum(task[19] is not None for task in p1_tasks)
    _log(f"phase 1: {len(p1_tasks)} per-logical {cfg['solver']} task(s) to run, "
         f"pool={pw}, threads/task={cfg['threads_per_task']}, "
         f"QDist MIP starts={start_count}", out_dir)
    if p1_tasks:
        with ProcessPoolExecutor(max_workers=pw) as ex:
            futs = {ex.submit(_phase1_worker, t): t for t in p1_tasks}
            n_done = 0
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001
                    t = futs[fut]
                    rec = {"kind": "logical", "code": t[0], "matrix_hash": t[1],
                           "comp": t[2], "gen": t[3], "solver": t[8],
                           "upper_bound_cap": t[9], "time_limit_s": t[6],
                           "solver_log": (f"solver_logs/{os.path.basename(t[11])}"
                                          if t[11] else None),
                           "model_file": (f"models/{os.path.basename(t[12])}"
                                          if t[12] else None),
                           "initial_witness_source": t[20],
                           "qdist_support_fingerprint": t[21],
                           "weight": None, "proven": False, "lower_bound": None,
                           "wall_ms": 0, "status": -1, "error": str(e)}
                done[(rec["kind"], rec["code"], rec["comp"], rec["gen"])] = rec
                _append_checkpoint(ckpt, rec)
                n_done += 1
                w, pv = rec.get("weight"), rec.get("proven")
                lb = rec.get("lower_bound")
                _log(f"  p1 [{n_done}/{len(p1_tasks)}] {rec['code']} {rec['comp']}#{rec['gen']}"
                     f" w={w} lb={lb} {rec.get('status_name', '')}"
                     f" {'proven' if pv else 'open'}", out_dir)

    # ---- assemble phase-1 verdict per code ----
    verdict = {}
    for cid, m in meta.items():
        if not m["valid"]:
            verdict[cid] = {"code": cid, "valid": False, "reason": m["reason"]}
            continue
        if m["k"] <= 0:
            verdict[cid] = {"code": cid, "valid": True, "n": m["n"], "k": m["k"],
                            "d_lower": None, "d_upper": None, "exact": True,
                            "note": "k<=0 (no logical qubits)"}
            continue
        recs = [done[k] for k in done if k[0] == "logical" and k[1] == cid]
        d_up, exact, d_lo_p1, all_proven = _aggregate_phase1(
            recs, cfg.get("known_upper_bound"), expected_count=2 * m["k"])
        if d_up is not None and d_lo_p1 is not None and d_lo_p1 > d_up:
            raise RuntimeError(
                f"known_upper_bound={d_up} contradicts the solver proof d>={d_lo_p1}; "
                "supply a weight from an actual validated logical witness, not a guess")
        ub_validated = d_up is not None and any(
            r.get("weight") is not None and r["weight"] <= d_up for r in recs)
        verdict[cid] = {"code": cid, "valid": True, "n": m["n"], "k": m["k"],
                        "d_lower": d_lo_p1, "d_upper": d_up, "exact": bool(exact),
                        "all_logicals_proven": all_proven, "solver": cfg["solver"],
                        "known_upper_bound": cfg.get("known_upper_bound"),
                        "qdist_result_path": cfg.get("qdist_result_path"),
                        "upper_bound_validated_by_solver": ub_validated,
                        "matrix_hash": m["matrix_hash"]}

    # ---- Phase 2: lower-bound ratchet for non-exact codes (mode "bracket") ----
    if cfg["mode"] == "bracket":
        p2_tasks = []
        for cid, m in meta.items():
            v = verdict[cid]
            if not m.get("valid") or m.get("k", 0) <= 0 or v.get("exact"):
                continue
            ub = v["d_upper"]
            if ub is None:            # no incumbent at all -> cap ratchet at n
                ub = m["n"]
            for comp, H, Lg in (("Z", m["Hx"], m["lx"]), ("X", m["Hz"], m["lz"])):
                key = ("ratchet", cid, comp)
                if _ratchet_record_reusable(done.get(key), m["matrix_hash"], cfg, ub):
                    continue
                p2_tasks.append((cid, m["matrix_hash"], comp, H, Lg,
                                 cfg["ratchet_start"], ub, cfg["ratchet_time_limit_s"],
                                 cfg["ratchet_threads"], cfg["solver"],
                                 cfg.get("gurobi_mip_focus", 3)))
        rpool = cfg["ratchet_pool"] or max(1, cores // max(1, cfg["ratchet_threads"]))
        rpool = min(len(p2_tasks), rpool) if p2_tasks else 0
        _log(f"phase 2: {len(p2_tasks)} ratchet task(s) to run, pool={rpool}", out_dir)
        if p2_tasks:
            with ProcessPoolExecutor(max_workers=rpool) as ex:
                futs = {ex.submit(_phase2_worker, t): t for t in p2_tasks}
                n_done = 0
                for fut in as_completed(futs):
                    try:
                        rec = fut.result()
                    except Exception as e:  # noqa: BLE001
                        t = futs[fut]
                        rec = {"kind": "ratchet", "code": t[0], "matrix_hash": t[1],
                               "comp": t[2], "solver": t[9], "ratchet_start": t[5],
                               "ub_input": t[6], "time_limit_s": t[7],
                               "lb": None, "ub": t[6], "exact": None, "steps": [],
                               "error": str(e)}
                    done[("ratchet", rec["code"], rec["comp"])] = rec
                    _append_checkpoint(ckpt, rec)
                    n_done += 1
                    _log(f"  p2 [{n_done}/{len(p2_tasks)}] {rec['code']} {rec['comp']}"
                         f" -> lb>={rec['lb']} ub<={rec['ub']}", out_dir)

        # fold ratchet results into the verdict
        for cid, m in meta.items():
            v = verdict[cid]
            if not m.get("valid") or m.get("k", 0) <= 0 or v.get("exact"):
                continue
            comp_lb, comp_ub = [], []
            for comp in ("Z", "X"):
                rr = done.get(("ratchet", cid, comp))
                if not rr:
                    continue
                lb = rr["exact"] if rr["exact"] is not None else rr["lb"]
                comp_lb.append(lb if lb is not None else (v["d_lower"] or 1))
                comp_ub.append(rr["ub"])
            if comp_lb:
                v["d_lower"] = min(comp_lb)
            if comp_ub:
                v["d_upper"] = min([u for u in comp_ub if u is not None] or [v["d_upper"]])
            v["exact"] = v["d_lower"] is not None and v["d_lower"] == v["d_upper"]

    # ---- select a publication witness and label the strength of the claim ----
    witnesses = {}
    for cid, m in meta.items():
        v = verdict[cid]
        if not m.get("valid") or m.get("k", 0) <= 0:
            continue
        recs = [done[key] for key in done
                if key[0] == "logical" and key[1] == cid]
        witness = _select_final_witness(
            cid, m["matrix_hash"], m["Hx"], m["Hz"], recs, v.get("d_upper"))
        if v.get("exact") and witness is None:
            raise RuntimeError(
                f"{cid}: exact lower bound was obtained but no independently valid "
                "weight-{v.get('d_upper')} logical witness is available")
        if witness is not None:
            witnesses[cid] = witness
        if v.get("exact"):
            v["proof_level"] = f"{cfg['solver']}_global_optimality"
        else:
            v["proof_level"] = "distance_bracket"
        v["independently_certified"] = False
        v["witness_available"] = witness is not None
        if evidence_dir:
            v["evidence_bundle"] = "evidence"

    # ---- write final results ----
    res_path = os.path.join(out_dir, "distances.jsonl")
    with open(res_path, "w", encoding="utf-8") as fh:
        for cid in sorted(verdict):
            fh.write(json.dumps(verdict[cid]) + "\n")
    target_cid = codes[0][0]
    if target_cid in witnesses:
        _write_json(os.path.join(out_dir, "witness.json"), witnesses[target_cid])
    if evidence_dir:
        _log("freezing reproducibility evidence bundle", out_dir)
        _finalize_evidence_bundle(
            evidence_dir, run_meta, verdict[target_cid], witnesses.get(target_cid),
            meta[target_cid].get("matrix_hash"), ckpt, res_path,
            os.path.join(out_dir, "log.txt"))

    print("\n" + "=" * 66)
    print(f"{'code':<28} {'n':>5} {'k':>4}   distance")
    print("-" * 66)
    for cid in sorted(verdict):
        v = verdict[cid]
        if not v.get("valid"):
            print(f"{cid:<28} {'':>5} {'':>4}   INVALID ({v.get('reason')})")
            continue
        lo, hi = v.get("d_lower"), v.get("d_upper")
        if v.get("exact"):
            print(f"{cid:<28} {v['n']:>5} {v['k']:>4}   d = {hi}   [EXACT]")
        else:
            print(f"{cid:<28} {v['n']:>5} {v['k']:>4}   {lo} <= d <= {hi}")
    print("=" * 66)
    print(f"results -> {res_path}\ncheckpoint -> {ckpt} (delete to recompute)")
    if evidence_dir:
        print(f"evidence -> {evidence_dir}\nverify -> python compute_distance.py "
              f"--verify-evidence {evidence_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
