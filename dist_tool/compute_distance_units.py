#!/usr/bin/env python
"""Selected-unit companion to compute_distance.py: prove d >= D with only the per-logical MILPs that the
code's symmetry and parity actually require, using compute_distance's own model and worker.

    python compute_distance_units.py node-538291e3fec9_t7 --qdist <qdist result.json> --plan
    python compute_distance_units.py node-538291e3fec9_t7 --qdist <qdist result.json> --workers 4 --threads 6
    python compute_distance_units.py --verify-evidence results_units/node-538291e3fec9_t7/evidence

A "unit" is compute_distance's per-logical MILP Z#i (minimize |x| s.t. Hx x = 0, lx[i].x = 1 mod 2) or X#i
(Hz, lz[i]), with (lx, lz) = compute_distance.css_logicals(Hx, Hz): same indices, same model, same Gurobi
parameters, same worker (compute_distance._phase1_worker), so records are interchangeable with a full
compute_distance run and can be imported from one (--import-checkpoint).  unit(s) is the weight of the
lightest Z logical anticommuting with s.  Why a few units suffice (each fact is checked exactly here and
again by --verify-evidence):

  spanning  If vectors S together with rowspan(Hx) span ker(Hz), every nontrivial Z logical anticommutes
            with some s in S, so d_Z >= min over S of unit(s).  compute_distance uses S = all lx[i].
  symmetry  A qubit permutation q mapping rowspan(Hx) and rowspan(Hz) onto themselves has
            unit(q s) = unit(s): one MILP on s also covers every image q s.  For two-block codes
            Hx = [A|B], Hz ~ [B^T|A^T] they come from index maps p with A[p,p] = A and B[p,p] = B.
  swap      A permutation t with t rowspan(Hx) = rowspan(Hz) and t rowspan(Hz) = rowspan(Hx) gives
            d_X = d_Z, so covering one side is enough.
  parity    If the all-ones vector is a sum of rows of Hx, every Z logical has even weight, so a Z-side
            lower bound L rounds up to L + (L mod 2).

Default ("target" caps): with D the lightest independently validated witness, each Z unit gets the cap
sum(x) <= D-1 (D-2 when parity applies) and no MIP start, so a unit is settled as soon as Gurobi proves the
capped model INFEASIBLE.  Once the settled units' orbits span both sides (one side with a swap), d = D.
"""
from __future__ import annotations

# ===========================================================================
#  CONFIG  --  defaults; a --config JSON and the CLI flags override them
# ===========================================================================
CONFIG = {
    # --- I/O (relative paths: beside --config if given, else the current directory) ---
    "codes_dir": "codes",            # folder of *.npz with arrays 'Hx' and 'Hz' (as compute_distance)
    "out_dir": "results_units",      # results_units/<code>/ gets checkpoint, log, result, evidence/
    "target": "",                    # code filename stem (CLI positional argument overrides)

    # --- upper-bound witnesses (only validated logicals count) ---
    "qdist_result_path": None,       # QDistEvol result.json (or its dir), as compute_distance
    "known_upper_bound": None,       # trusted UB from an actual witness; caps the target like D
    "witness_files": [],             # extra JSON witnesses {component, support} (e.g. a witness.json)

    # --- which units, which cap ---
    "units": "auto",                 # "auto" = fewest units by symmetry, "all" = all 2k, or "Z0,Z20,X3"
    "side": "auto",                  # with an X<->Z swap: "auto" (fewer units), "Z" or "X"
    "cap_mode": "target",            # "target": cap D-1 (D-2 with parity), no MIP start
                                     # "cd": compute_distance's cap min(known_ub, QDist) + QDist MIP start
    "import_checkpoints": [],        # compute_distance results/<code> dirs whose records may be reused

    # --- Gurobi (same meaning as in compute_distance) ---
    "gurobi_mip_focus": 3,
    "gurobi_seed": 0,
    "gurobi_soft_mem_limit_gb": None,
    "gurobi_nodefile_start_gb": 1,
    "gurobi_nodefile_dir": "./temp/",
    "gurobi_solution_limit": None,
    "gurobi_heuristics": None,

    # --- parallelism: pool_workers processes, each one Gurobi model with threads_per_task threads ---
    "pool_workers": 0,               # 0 = auto = cores // threads_per_task (capped at the task count)
    "threads_per_task": 4,
    "per_logical_time_limit_s": 259200,

    # --- resume ---
    "resume": True,                  # reuse this code's checkpoint (False needs an empty out dir)
}
# ===========================================================================

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import compute_distance as cd  # noqa: E402  (same folder; never modified by this tool)

TOOL_NAME = "compute_distance_units.py"


# ===========================================================================
#  GF(2) row spaces as Python-int bitsets (bit j = qubit j)
# ===========================================================================
def _rows_bits(M):
    M = cd.as_gf2(M)
    if M.shape[0] == 0:
        return []
    packed = np.packbits(M, axis=1, bitorder="little")
    return [int.from_bytes(r.tobytes(), "little") for r in packed]


class _Span:
    """Incremental GF(2) span; rows are stored by their leading bit."""

    def __init__(self, rows=()):
        self.rows = {}
        for r in rows:
            self.add(r)

    def reduce(self, v):
        while v:
            r = self.rows.get(v.bit_length() - 1)
            if r is None:
                return v
            v ^= r
        return 0

    def add(self, v):
        v = self.reduce(v)
        if v:
            self.rows[v.bit_length() - 1] = v
        return bool(v)

    def copy(self):
        s = _Span()
        s.rows = dict(self.rows)
        return s

    def __len__(self):
        return len(self.rows)


def _permute_rows(M, q):
    """Apply the qubit permutation q (coordinate j -> q[j]) to every row of M."""
    M = cd.as_gf2(M)
    out = np.zeros_like(M)
    out[:, np.asarray(q)] = M
    return out


def _orbit_bits(v, Q, post=None):
    """Bitsets of {q v : q in Q} for a (P, n) array of permutations; with `post` = t, of {t^-1 q v}."""
    v = cd.as_gf2(v).ravel()
    O = np.zeros(Q.shape, dtype=np.uint8)
    O[np.arange(Q.shape[0])[:, None], Q] = v[None, :]
    return _rows_bits(O if post is None else O[:, post])


def _parity_rows(H):
    """Row indices of H summing to the all-ones vector over GF(2), or None."""
    H = cd.as_gf2(H)
    basis = {}
    for i, r in enumerate(_rows_bits(H)):
        tag = 1 << i
        while r:
            b = r.bit_length() - 1
            if b not in basis:
                basis[b] = (r, tag)
                break
            r ^= basis[b][0]
            tag ^= basis[b][1]
    v, tag = (1 << H.shape[1]) - 1, 0
    while v:
        b = v.bit_length() - 1
        if b not in basis:
            return None
        v ^= basis[b][0]
        tag ^= basis[b][1]
    return [i for i in range(H.shape[0]) if tag >> i & 1]


# ===========================================================================
#  Code symmetries: search (two-block codes) and exact certificate check
# ===========================================================================
def _walk_words(gens, depth):
    N = gens[0].shape[0]
    words, frontier = [np.eye(N, dtype=np.int64)], [np.eye(N, dtype=np.int64)]
    for _ in range(depth):
        frontier = [g @ W for W in frontier for g in gens]
        words += frontier
    return np.stack(words)


def _matching_maps(A, B, transpose, depth=3, max_bases=6):
    """All index maps p with A[p r, p c] = (A or A^T)[r, c] and B likewise (exhaustive given the
    walk-count fingerprints relative to individualized base vertices; each map is verified exactly).
    Returns None when the fingerprints cannot separate the vertices (then no symmetry is used)."""
    Ai, Bi = A.astype(np.int64), B.astype(np.int64)
    N = A.shape[0]
    F = _walk_words([Ai, Bi, Ai.T, Bi.T], depth)
    Fs = _walk_words([Ai.T, Bi.T, Ai, Bi], depth) if transpose else F

    def rel(Fm, v, bs):
        return b"".join(Fm[:, v, b].tobytes() for b in bs)

    bases = [0]
    while True:
        classes = {}
        for v in range(N):
            classes.setdefault(rel(Fs, v, bases), []).append(v)
        if len(classes) == N:
            break
        if len(bases) == max_bases:
            return None
        bases.append(min((c for c in classes.values() if len(c) > 1), key=len)[0])
    src = [rel(Fs, v, bases) for v in range(N)]
    TA, TB = (A.T, B.T) if transpose else (A, B)
    maps = []

    def extend(imgs):
        m = len(imgs)
        if m == len(bases):
            ft = {rel(F, w, imgs): w for w in range(N)}
            p = np.array([ft.get(x, -1) for x in src])
            if ((p >= 0).all() and len(set(p.tolist())) == N
                    and (A[np.ix_(p, p)] == TA).all() and (B[np.ix_(p, p)] == TB).all()):
                maps.append(p)
            return
        want = rel(Fs, bases[m], bases[:m])
        for w in range(N):
            if rel(F, w, imgs) == want:
                extend(imgs + [w])

    extend([])
    return maps


def find_symmetry(Hx, Hz):
    """Symmetry/parity certificate for (Hx, Hz).  Always valid (identity only when nothing is found);
    check_certificate() re-verifies every map before use."""
    Hx, Hz = cd.as_gf2(Hx), cd.as_gf2(Hz)
    n = Hx.shape[1]
    cert = {"schema_version": 1, "matrix_hash": cd._code_hash(Hx, Hz), "n": int(n),
            "perms": [list(range(n))], "swap": None,
            "parity": {"Z": _parity_rows(Hx), "X": _parity_rows(Hz)},
            "search": "two-block [A|B], [B^T|A^T] index maps (walk-count fingerprints, depth 3)"}
    N = n // 2
    if n % 2 or Hx.shape[0] != N:
        cert["note"] = "not in two-block form: identity only (every unit is its own orbit)"
        return cert
    A, B = Hx[:, :N], Hx[:, N:]
    sz = _Span(_rows_bits(Hz))
    std = _rows_bits(np.hstack([B.T, A.T]))
    if len(_Span(std)) != len(sz) or any(sz.reduce(r) for r in std):
        cert["note"] = "rowspan(Hz) != rowspan([B^T|A^T]): identity only"
        return cert
    auts = _matching_maps(A, B, transpose=False)
    if not auts:
        cert["note"] = "fingerprints do not separate vertices: identity only"
        return cert
    perms = {tuple(range(n))}
    perms.update(tuple(np.concatenate([p, N + p]).tolist()) for p in auts)
    cert["perms"] = [list(p) for p in sorted(perms)]
    for p in _matching_maps(A, B, transpose=True) or []:
        t = np.concatenate([N + p, p]).tolist()
        if not _check_swap(t, Hx, Hz):
            cert["swap"] = t
            break
    cert["note"] = f"{len(auts)} two-block automorphisms; X<->Z swap {'found' if cert['swap'] else 'not found'}"
    return cert


def _maps_into(M, q, target_rows, target_span):
    rows = _rows_bits(_permute_rows(M, q))
    return all(r in target_rows or target_span.reduce(r) == 0 for r in rows)


def _is_perm(q, n):
    return (isinstance(q, list) and len(q) == n and all(isinstance(i, int) for i in q)
            and sorted(q) == list(range(n)))


def _check_swap(t, Hx, Hz):
    """Errors (empty list = valid) for an X<->Z swapping permutation t."""
    n = Hx.shape[1]
    if not _is_perm(t, n):
        return ["swap is not a permutation of the qubits"]
    bx, bz = _rows_bits(Hx), _rows_bits(Hz)
    if not _maps_into(Hx, t, set(bz), _Span(bz)) or not _maps_into(Hz, t, set(bx), _Span(bx)):
        return ["swap does not exchange rowspan(Hx) and rowspan(Hz)"]
    return []


def check_certificate(cert, Hx, Hz):
    """Exact re-check of a certificate.  Returns (Q permutations array, swap or None,
    {"Z": bool, "X": bool} parity, errors)."""
    Hx, Hz = cd.as_gf2(Hx), cd.as_gf2(Hz)
    n = Hx.shape[1]
    errors = []
    if cert.get("matrix_hash") != cd._code_hash(Hx, Hz):
        errors.append("symmetry certificate is for a different matrix")
        return None, None, {"Z": False, "X": False}, errors
    bx, bz = _rows_bits(Hx), _rows_bits(Hz)
    sx, sz, setx, setz = _Span(bx), _Span(bz), set(bx), set(bz)
    perms = cert.get("perms") or []
    for j, q in enumerate(perms):
        if not _is_perm(q, n):
            errors.append(f"perm {j} is not a permutation of the qubits")
        elif not (_maps_into(Hx, q, setx, sx) and _maps_into(Hz, q, setz, sz)):
            errors.append(f"perm {j} does not preserve rowspan(Hx) and rowspan(Hz)")
    if list(range(n)) not in perms:
        perms = [list(range(n))] + list(perms)
    swap = cert.get("swap")
    if swap is not None:
        errors += _check_swap(swap, Hx, Hz)
    parity = {}
    for comp, H in (("Z", Hx), ("X", Hz)):
        rows = (cert.get("parity") or {}).get(comp)
        parity[comp] = False
        if rows is None:
            continue
        if (not isinstance(rows, list) or any(not isinstance(i, int) or i < 0 or i >= H.shape[0] for i in rows)
                or not (np.bitwise_xor.reduce(H[rows], axis=0) == 1).all()):
            errors.append(f"parity rows for {comp} do not sum to the all-ones vector")
        else:
            parity[comp] = True
    return np.array(perms, dtype=np.int64), (np.array(swap) if swap is not None else None), parity, errors


# ===========================================================================
#  Witnesses (upper bounds) and solver records (lower bounds)
# ===========================================================================
def _witness(Hx, Hz, comp, support, source, extra=None):
    ok, det = cd.validate_logical_witness(Hx, Hz, comp, support)
    if not ok:
        raise ValueError(f"{source}: invalid {comp} witness ({det.get('reason')})")
    s = sorted(int(i) for i in support)
    w = {"component": comp, "weight": len(s), "support": s, "source": source,
         "support_fingerprint": cd._support_fingerprint(comp, s), "verification": det}
    w.update(extra or {})
    return w


def load_witnesses(cfg, cid, Hx, Hz, matrix_hash):
    """Independently validated witnesses from the QDist result and the witness files.
    Returns (witness list, raw QDist component witnesses as compute_distance loads them)."""
    qdist = cd.load_qdist_component_witnesses(cfg.get("qdist_result_path"), Hx, Hz, expected_code=cid)
    out = [_witness(Hx, Hz, comp, w["support"], w["source_result"],
                    {"source_sha256": w["source_result_sha256"]}) for comp, w in sorted(qdist.items())]
    for path in cfg.get("witness_files") or []:
        with open(path, encoding="utf-8") as fh:
            obj = json.load(fh)
        for j, w in enumerate(obj if isinstance(obj, list) else [obj]):
            if not isinstance(w, dict) or w.get("matrix_hash") not in (None, matrix_hash):
                raise ValueError(f"{path}: entry {j} is not a witness for this matrix")
            entry = _witness(Hx, Hz, w.get("component"), w.get("support"), f"{os.path.abspath(path)}#{j}",
                             {"source_sha256": cd._file_sha256(path)})
            if w.get("weight") is not None and int(w["weight"]) != entry["weight"]:
                raise ValueError(f"{path}: entry {j} weight {w['weight']} != support size {entry['weight']}")
            out.append(entry)
    return out, qdist


_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|-)"
_RE_MODEL = re.compile(r"Optimize a model with (\d+) rows, (\d+) columns and (\d+) nonzeros")
_RE_BEST = re.compile(r"Best objective " + _NUM + r", best bound " + _NUM + r", gap")


def _log_params(text):
    """The 'Non-default parameters:' block of a Gurobi log as {name: value}."""
    m = re.search(r"Non-default parameters:\n((?:[A-Za-z]\w*[ \t]+[^\n]*\n)+)", text)
    return dict(line.strip().split(None, 1) for line in m.group(1).splitlines()) if m else {}


def _model_size(H, gen, cap):
    """(rows, columns, nonzeros) of compute_distance's per-logical model as Gurobi logs it."""
    H = cd.as_gf2(H)
    w = H.sum(axis=1).astype(np.int64)
    w = w[w > 0]
    n, capped = H.shape[1], cap is not None
    return (int(w.size) + 1 + capped, n + int(w.size) + 1,
            int((w + 1).sum()) + int(cd.as_gf2(gen).sum()) + 1 + (n if capped else 0))


def check_record(rec, log_path, H, gen, Hx, Hz):
    """Rigorous lower bound on unit(gen) from one compute_distance record, or (None, reason).

    A record counts only if its own Gurobi log reproduces it: model size for this H, generator and cap;
    TimeLimit/Threads/Seed; final status, objective and best bound.  Its witness, if any, must be a valid
    logical anticommuting with gen.  A capped model that is not solved to optimality bounds the unit
    only up to cap+1 (no solution <= cap means unit >= cap+1)."""
    if rec.get("error"):
        return None, f"worker error: {rec['error']}"
    if rec.get("solver") != "gurobi":
        return None, "not a Gurobi record"
    if not log_path or not os.path.isfile(log_path):
        return None, "solver log missing"
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    cap = rec.get("upper_bound_cap")
    sizes = _RE_MODEL.findall(text)
    if len(sizes) != 1 or tuple(map(int, sizes[0])) != _model_size(H, gen, cap):
        return None, "log model size does not match this unit and cap"
    params = _log_params(text)
    try:
        if (float(params.get("TimeLimit", "inf")) != float(rec.get("time_limit_s"))
                or int(params.get("Threads", 0)) != max(1, int(rec.get("threads")))
                or int(params.get("Seed", 0)) != int(rec.get("gurobi_seed") or 0)):
            return None, "log TimeLimit/Threads/Seed differ from the record"
    except (TypeError, ValueError):
        return None, "log parameters unreadable"
    best = _RE_BEST.findall(text)
    if not best:
        return None, "log has no final status (killed, or overwritten by a later run)"
    obj, bound = best[-1]
    status, weight, lb = rec.get("status_name"), rec.get("weight"), rec.get("lower_bound")
    if (obj == "-") != (weight is None) or (weight is not None and abs(float(obj) - weight) > 1e-6):
        return None, "log objective differs from the record"
    if status == "INFEASIBLE":
        if "Model is infeasible" not in text or cap is None or lb != int(cap) + 1:
            return None, "infeasible record not confirmed by the log"
    else:
        log_lb = None if bound == "-" else int(math.ceil(float(bound) - 1e-6))
        if status == "OPTIMAL" and ("Optimal solution found" not in text or log_lb != weight):
            return None, "optimal record not confirmed by the log"
        if status == "TIME_LIMIT" and "Time limit reached" not in text:
            return None, "time-limit record not confirmed by the log"
        if log_lb != lb:
            return None, "log best bound differs from the record"
    if weight is not None:
        sup = rec.get("witness_support")
        ok, _ = cd.validate_logical_witness(Hx, Hz, rec.get("comp"), sup, weight)
        v = np.zeros(H.shape[1], dtype=np.int64)
        if ok:
            v[sup] = 1
        if (not ok or int(cd.as_gf2(gen).ravel().astype(np.int64) @ v) % 2 != 1
                or (cap is not None and weight > cap)):
            return None, "record witness is not a valid logical for this unit"
    if status == "OPTIMAL":
        return int(weight), None
    if lb is None:
        return 0, None
    return (int(lb) if cap is None else min(int(lb), int(cap) + 1)), None


def _round_parity(lb, parity):
    return lb + (lb & 1) if parity and lb else lb


def _read_records(path):
    """Every checkpoint line, in order (a torn last line from a crash is skipped)."""
    recs = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    print(f"warning: {path} line {line_no} is not JSON; skipped")
                    continue
                rec["_line"] = line_no
                recs.append(rec)
    return recs


def _unique_log_name(evidence_dir, stem):
    """A solver-log name not used yet: compute_distance deletes an existing log before solving, which
    would orphan the record that log belongs to."""
    name, r = f"{stem}.log", 1
    while os.path.exists(os.path.join(evidence_dir, "solver_logs", name)):
        r += 1
        name = f"{stem}_r{r}.log"
    return name


# ===========================================================================
#  Spanning problems ("sides")
# ===========================================================================
def _unit_name(u):
    return f"{u[0]}#{u[1]}"


class _Side:
    """Units whose generators, mapped into one space, must span it together with rowspan(base).

    Without a swap there are two sides: "Z" (the Z units; base Hx; space ker Hz) and "X" (the X units;
    base Hz; space ker Hx).  With a swap t, X generator g enters the Z space as t^-1 g, because
    unit_Z(t^-1 g) = unit_X(g); then one side "Z+X" holds all 2k units and d = d_Z = d_X."""

    def __init__(self, name, base, target, members, Q):
        self.name, self.target, self.Q = name, int(target), Q
        self.base = _Span(_rows_bits(base))
        self.members = members                  # {unit: (generator, post permutation or None)}
        self._orbits = {}

    def orbit(self, u):
        if u not in self._orbits:
            g, post = self.members[u]
            self._orbits[u] = _orbit_bits(g, self.Q, post)
        return self._orbits[u]

    def span_of(self, units):
        s = self.base.copy()
        for u in units:
            for b in self.orbit(u):
                s.add(b)
        return s

    def bound(self, lbs):
        """Largest L such that the orbits of the units with lower bound >= L span (every logical has
        weight >= 1, so a unit without a record counts as 1)."""
        s = self.base.copy()
        for u in sorted(self.members, key=lambda u: (-lbs.get(u, 1), u)):
            for b in self.orbit(u):
                s.add(b)
            if len(s) == self.target:
                return lbs.get(u, 1)
        raise RuntimeError(f"side {self.name}: the logical generators do not span")

    def greedy(self, have, candidates):
        """Fewest candidates (lazy max-gain greedy; ties -> listed order) whose orbits complete the span
        of `have`; None when even all candidates cannot."""
        s = self.span_of(have)
        heap = [(-self.target, i, u) for i, u in enumerate(candidates)]
        chosen = []
        while len(s) < self.target and heap:
            _, i, u = heapq.heappop(heap)
            t = s.copy()
            gain = sum(t.add(b) for b in self.orbit(u))
            if gain and heap and (-gain, i) > heap[0][:2]:   # a stale entry may still do as well
                heapq.heappush(heap, (-gain, i, u))
            elif gain:
                s = t
                chosen.append(u)
        return chosen if len(s) == self.target else None


def build_sides(Hx, Hz, lx, lz, Q, swap):
    Hx, Hz = cd.as_gf2(Hx), cd.as_gf2(Hz)
    n = Hx.shape[1]
    zs = {("Z", i): (cd.as_gf2(g).ravel(), None) for i, g in enumerate(lx)}
    xs = {("X", i): (cd.as_gf2(g).ravel(), None) for i, g in enumerate(lz)}
    if swap is not None:
        zs.update({u: (g, np.asarray(swap)) for u, (g, _) in xs.items()})
        sides = [_Side("Z+X", Hx, n - cd._rank(Hz), zs, Q)]
    else:
        sides = [_Side("Z", Hx, n - cd._rank(Hz), zs, Q), _Side("X", Hz, n - cd._rank(Hx), xs, Q)]
    for side in sides:                          # members must lie in the space they are to span
        K = Hz if side.name != "X" else Hx
        for u, (g, post) in side.members.items():
            if ((K @ (g if post is None else g[post]).astype(np.int64)) % 2).any():
                raise RuntimeError(f"{_unit_name(u)} generator is not in side {side.name}'s space")
    return sides


class _Code:
    """One code with its compute_distance logical basis, checked symmetry certificate and sides."""

    def __init__(self, cid, Hx, Hz, cert):
        self.cid, self.Hx, self.Hz = cid, cd.as_gf2(Hx), cd.as_gf2(Hz)
        if not cd.css_check_commute(self.Hx, self.Hz):
            raise ValueError(f"{cid}: Hx Hz^T != 0 (not a CSS code)")
        self.n, self.k, _, _ = cd.css_params(self.Hx, self.Hz)
        if self.k <= 0:
            raise ValueError(f"{cid}: no logical qubits (k={self.k})")
        self.matrix_hash = cd._code_hash(self.Hx, self.Hz)
        self.lx, self.lz = cd.css_logicals(self.Hx, self.Hz)
        self.cert = cert
        self.Q, self.swap, self.parity, errors = check_certificate(cert, self.Hx, self.Hz)
        if errors:
            raise ValueError(f"{cid}: symmetry certificate rejected: " + "; ".join(errors))
        self.units = [("Z", i) for i in range(self.k)] + [("X", i) for i in range(self.k)]
        self.sides = build_sides(self.Hx, self.Hz, self.lx, self.lz, self.Q, self.swap)

    def H(self, comp):
        return self.Hx if comp == "Z" else self.Hz

    def gen(self, u):
        return (self.lx if u[0] == "Z" else self.lz)[u[1]]


def evaluate(code, entries, witnesses, known_ub=None):
    """Bounds from validated records [(record, absolute log path)] and witnesses.

    Returns {lbs: unit -> best lower bound (parity-rounded), valid: unit -> [(lb, record)],
    rejected: [(unit, record, reason)], witnesses, D (lightest witness), T (target), L: side -> bound,
    d_lower, exact}."""
    lbs, valid, rejected, wits = {}, {}, [], list(witnesses)
    for rec, log in entries:
        if rec.get("kind") != "logical" or rec.get("matrix_hash") != code.matrix_hash:
            continue
        u = (rec.get("comp"), rec.get("gen"))
        if u not in code.units:
            rejected.append((u, rec, "no such unit"))
            continue
        lb, why = check_record(rec, log, code.H(u[0]), code.gen(u), code.Hx, code.Hz)
        if lb is None:
            rejected.append((u, rec, why))
            continue
        lb = _round_parity(lb, code.parity[u[0]])
        valid.setdefault(u, []).append((lb, rec))
        lbs[u] = max(lbs.get(u, 0), lb)
        if rec.get("weight") is not None:
            wits.append(_witness(code.Hx, code.Hz, u[0], rec["witness_support"],
                                 f"record {_unit_name(u)} ({rec.get('solver_log')})"))
    D = min((w["weight"] for w in wits), default=None)
    T = min((v for v in (D, known_ub) if v is not None), default=None)
    L = {side.name: side.bound(lbs) for side in code.sides}
    d_lower = min(L.values())
    if D is not None and d_lower > D:
        raise RuntimeError(f"{code.cid}: proven d >= {d_lower} contradicts a validated weight-{D} logical")
    return {"lbs": lbs, "valid": valid, "rejected": rejected, "witnesses": wits, "D": D, "T": T,
            "L": L, "d_lower": d_lower, "exact": D is not None and d_lower >= D}


def unit_spec(cfg, code, u, T, qdist):
    """(cap, MIP start, start source, start fingerprint) for unit u, as the task will be run."""
    if cfg["cap_mode"] == "cd":                 # exactly compute_distance's choice
        w = qdist.get(u[0])
        cap = cd._effective_upper_bound(cfg.get("known_upper_bound"), w)
        start = cd._compatible_initial_support(code.H(u[0]), code.gen(u), w, cap)
        if start is None:
            return cap, None, None, None
        return cap, start, w["source_result"], w["support_fingerprint"]
    if T is None:
        raise ValueError("cap_mode 'target' needs an upper bound: pass --qdist, --witness or --known-ub")
    cap = T - 1
    if code.parity[u[0]] and cap % 2:
        cap -= 1                                # even weights only: no solution <= T-2 means >= T
    return cap, None, None, None


def plan_units(cfg, code, state, qdist, attempted=()):
    """Units to run now, and a per-side report."""
    T, lbs = state["T"], state["lbs"]
    specs = {u: unit_spec(cfg, code, u, T, qdist) for u in code.units}
    limit = float(cfg["per_logical_time_limit_s"])
    sufficient = {u for u in code.units if T is not None and lbs.get(u, 0) >= T}
    exhausted = {u for u in code.units if u not in sufficient and any(
        rec.get("upper_bound_cap") == specs[u][0] and rec.get("qdist_support_fingerprint") == specs[u][3]
        and float(rec.get("time_limit_s") or 0) >= limit for _, rec in state["valid"].get(u, []))}
    side_filter = cfg.get("side", "auto")

    def open_unit(u):
        return u not in sufficient and u not in exhausted and u not in attempted

    report = {"T": T, "specs": specs, "sufficient": sufficient, "exhausted": exhausted, "sides": {}}
    if cfg["_units"] != "auto":
        wanted = code.units if cfg["_units"] == "all" else cfg["_units"]
        for side in code.sides:
            have = [u for u in side.members if u in sufficient]
            mine = [u for u in wanted if u in side.members and u not in sufficient]
            full = len(side.span_of(have + mine)) == side.target
            report["sides"][side.name] = {"have": have, "chosen": mine, "status": (
                f"explicit list ({len(mine)} open unit(s)): "
                + ("completes the span if each reaches T" if full else "cannot complete the span (d_lower stays below T)"))}
        return [u for u in wanted if open_unit(u)], report
    if T is None:
        raise ValueError("units 'auto' needs an upper bound: pass --qdist, --witness or --known-ub "
                         "(or choose --units all / an explicit list)")
    run = []
    for side in code.sides:
        have = [u for u in side.members if u in sufficient]
        cands = [u for u in side.members if open_unit(u) and side_filter in ("auto", u[0])]
        chosen = side.greedy(have, cands)
        if chosen is None and side_filter not in ("auto",) and len(code.sides) == 2 and side.name != side_filter:
            status = f"skipped (--side {side_filter})"
        elif chosen is None:
            status = "BLOCKED: the remaining units cannot complete the span (raise the time limit)"
        else:
            status = "complete" if not chosen else f"run {len(chosen)} unit(s)"
            run += chosen
        report["sides"][side.name] = {"have": have, "chosen": chosen or [], "status": status}
    return run, report


# ===========================================================================
#  Checkpoints: this run's records and records imported from other runs
# ===========================================================================
def _log_path(evidence_dir, rec):
    rel = rec.get("solver_log")
    return os.path.join(evidence_dir, *rel.split("/")) if rel else None


def own_entries(ckpt, evidence_dir):
    return [(rec, _log_path(evidence_dir, rec)) for rec in _read_records(ckpt)]


def _import_source(path):
    """(checkpoint, evidence dir) of a compute_distance results/<code> dir (its live checkpoint) or of an
    evidence dir."""
    path = os.path.abspath(path)
    for ck, ev in ((os.path.join(path, "checkpoint.jsonl"), os.path.join(path, "evidence")),
                   (os.path.join(path, "checkpoint.jsonl"), path)):
        if os.path.isfile(ck) and os.path.isdir(os.path.join(ev, "solver_logs")):
            return ck, ev
    raise ValueError(f"{path}: no checkpoint.jsonl with an evidence/solver_logs folder")


def import_checkpoints(cfg, code, entries, witnesses, evidence_dir=None, ckpt=None):
    """Bring in valid records (log-checked) of the same matrices from other compute_distance runs, where
    they beat ours.  The solver log is copied into this bundle and the record says where it came from.
    With evidence_dir None it is a dry run: entries are extended in memory with the source logs.
    Returns (imported [(unit, lb, status, checkpoint, line)], skipped [(unit, checkpoint, line, reason)])."""
    tool_sha = cd._file_sha256(cd.__file__)
    done, skipped = [], []
    for src in cfg.get("import_checkpoints") or []:
        src_ckpt, src_ev = _import_source(src)
        copy = os.path.join(src_ev, "compute_distance.py")
        if not os.path.isfile(copy) or cd._file_sha256(copy) != tool_sha:
            raise ValueError(f"{src}: made by a different compute_distance.py; records not imported")
        best, bad = {}, []
        for rec in _read_records(src_ckpt):
            u = (rec.get("comp"), rec.get("gen"))
            if rec.get("kind") != "logical" or rec.get("matrix_hash") != code.matrix_hash or u not in code.units:
                continue
            log = _log_path(src_ev, rec)
            lb, why = check_record(rec, log, code.H(u[0]), code.gen(u), code.Hx, code.Hz)
            if lb is None:
                bad.append((u, src_ckpt, rec["_line"], why))
                continue
            lb = _round_parity(lb, code.parity[u[0]])
            if u not in best or lb > best[u][0]:
                best[u] = (lb, rec, log)
        skipped += [b for b in bad if b[0] not in best]          # units this source cannot help with
        state = evaluate(code, entries, witnesses)
        for u, (lb, rec, log) in sorted(best.items()):
            w = rec.get("weight")
            if lb <= state["lbs"].get(u, 0) and (w is None or (state["D"] is not None and w >= state["D"])):
                continue
            sha = cd._file_sha256(log)
            new = {key: val for key, val in rec.items() if key != "_line"}
            new["code"] = code.cid
            new["imported_from"] = {"checkpoint": src_ckpt, "line": rec["_line"], "solver_log": log,
                                    "solver_log_sha256": sha, "tool_sha256": tool_sha}
            if evidence_dir is None:
                entries.append((new, log))
            else:
                stem, r = f"imported-{sha[:8]}_{os.path.splitext(os.path.basename(log))[0]}", 1
                name = f"{stem}.log"
                dst = os.path.join(evidence_dir, "solver_logs", name)
                while os.path.exists(dst) and cd._file_sha256(dst) != sha:
                    r += 1
                    name = f"{stem}_r{r}.log"
                    dst = os.path.join(evidence_dir, "solver_logs", name)
                if not os.path.exists(dst):
                    shutil.copy2(log, dst)
                new["solver_log"] = f"solver_logs/{name}"
                cd._append_checkpoint(ckpt, new)
                entries.append((new, dst))
            done.append((u, lb, rec.get("status_name"), src_ckpt, rec["_line"]))
    return done, skipped


# ===========================================================================
#  Running units (compute_distance's own worker), verdict and evidence bundle
# ===========================================================================
def run_units(cfg, code, units, specs, evidence_dir, ckpt, out_dir, entries):
    cores = os.cpu_count() or 2
    thr = max(1, int(cfg["threads_per_task"]))
    tasks = []
    for u in units:
        cap, start, start_src, start_fp = specs[u]
        log_file = os.path.join(evidence_dir, "solver_logs", _unique_log_name(evidence_dir, f"{u[0]}_{u[1]:04d}"))
        tasks.append((code.cid, code.matrix_hash, u[0], u[1], code.H(u[0]), code.gen(u),
                      cfg["per_logical_time_limit_s"], thr, "gurobi", cap,
                      cfg.get("gurobi_mip_focus", 3), log_file, None, cfg.get("gurobi_seed", 0),
                      cfg.get("gurobi_soft_mem_limit_gb"), cfg.get("gurobi_nodefile_start_gb"),
                      cfg.get("gurobi_nodefile_dir"), cfg.get("gurobi_solution_limit"),
                      cfg.get("gurobi_heuristics"), start, start_src, start_fp))
    pw = min(len(tasks), int(cfg["pool_workers"]) or max(1, cores // thr))
    cd._log(f"running {len(tasks)} unit(s): {', '.join(_unit_name(u) for u in units)} ; "
            f"workers={pw} x threads={thr} (cores={cores}) ; time limit {cfg['per_logical_time_limit_s']} s", out_dir)
    if pw * thr > cores:
        cd._log(f"warning: workers x threads = {pw * thr} > {cores} cores (oversubscribed)", out_dir)
    with ProcessPoolExecutor(max_workers=pw) as ex:
        futs = {ex.submit(cd._phase1_worker, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001  (same error record as compute_distance)
                t = futs[fut]
                rec = {"kind": "logical", "code": t[0], "matrix_hash": t[1], "comp": t[2], "gen": t[3],
                       "solver": t[8], "upper_bound_cap": t[9], "time_limit_s": t[6],
                       "solver_log": f"solver_logs/{os.path.basename(t[11])}", "model_file": None,
                       "initial_witness_source": t[20], "qdist_support_fingerprint": t[21],
                       "weight": None, "proven": False, "lower_bound": None, "wall_ms": 0,
                       "status": -1, "error": str(e)}
            cd._append_checkpoint(ckpt, rec)
            entries.append((rec, _log_path(evidence_dir, rec)))
            cd._log(f"  [{i}/{len(tasks)}] {rec['comp']}#{rec['gen']} cap={rec.get('upper_bound_cap')} "
                    f"w={rec.get('weight')} lb={rec.get('lower_bound')} "
                    f"{rec.get('status_name') or 'ERROR ' + str(rec.get('error'))} "
                    f"{rec.get('wall_ms', 0) / 3.6e6:.2f} h", out_dir)


def build_verdict(cfg, code, state):
    """(result record, publication witness or None)."""
    best = min(state["witnesses"], key=lambda w: (w["weight"], w["component"], w["source"]), default=None)
    witness = None if best is None else {
        "schema_version": 1, "code": code.cid, "matrix_hash": code.matrix_hash,
        "component": best["component"], "weight": best["weight"], "support": best["support"],
        "verification": best["verification"], "source": best["source"]}
    exact = state["exact"]
    with_records = sorted(state["valid"], key=lambda u: (u[0] != "Z", u[1]))
    verdict = {
        "code": code.cid, "valid": True, "n": code.n, "k": code.k,
        "d_lower": state["d_lower"], "d_upper": state["D"], "exact": exact,
        "proof_level": "gurobi_global_optimality_symmetry_reduced" if exact else "distance_bracket",
        "independently_certified": False, "witness_available": witness is not None,
        "matrix_hash": code.matrix_hash, "solver": "gurobi", "tool": TOOL_NAME,
        "cap_mode": cfg["cap_mode"], "known_upper_bound": cfg.get("known_upper_bound"),
        "target_T": state["T"], "symmetry_order": int(code.Q.shape[0]), "swap": code.swap is not None,
        "parity": code.parity,
        "sides": {name: {"L": L} for name, L in state["L"].items()},
        "unit_lower_bounds": {_unit_name(u): state["lbs"][u] for u in with_records},
        "units_total": 2 * code.k, "evidence_bundle": "evidence"}
    return verdict, witness


def finalize_bundle(cfg, code, evidence_dir, run_meta, verdict, witness, ckpt, res_path, log_path):
    """compute_distance's evidence layout plus the symmetry certificate and this tool."""
    run_meta = dict(run_meta, matrix_hash=code.matrix_hash, finished_at_utc=cd._utc_now(),
                    units_tool_sha256=cd._file_sha256(os.path.abspath(__file__)))
    cd._write_json(os.path.join(evidence_dir, "run_metadata.json"), run_meta)
    cd._write_json(os.path.join(evidence_dir, "result.json"), verdict)
    if witness is not None:
        cd._write_json(os.path.join(evidence_dir, "witness.json"), witness)
    cd._write_json(os.path.join(evidence_dir, "symmetry_certificate.json"), code.cert)
    shutil.copy2(os.path.abspath(__file__), os.path.join(evidence_dir, TOOL_NAME))
    for src, dst in ((ckpt, "checkpoint.jsonl"), (res_path, "distances.jsonl"), (log_path, "run.log")):
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(evidence_dir, dst))
    reproduce = cd._public_config(cfg)
    reproduce.update({"codes_dir": "codes", "out_dir": "reproduced_results", "target": code.cid,
                      "resume": False, "qdist_result_path": None, "import_checkpoints": [],
                      "witness_files": ["witness.json"] if witness is not None else [],
                      "units": ",".join(verdict["unit_lower_bounds"]) or "auto"})
    cd._write_json(os.path.join(evidence_dir, "reproduce_config.json"), reproduce)
    with open(os.path.join(evidence_dir, "REPRODUCE.txt"), "w", encoding="utf-8") as fh:
        fh.write("pip install -r requirements-lock.txt\n")
        fh.write(f"python {TOOL_NAME} {code.cid} --config reproduce_config.json\n")
        fh.write("\nVerify this evidence bundle without Gurobi (symmetry certificate, every solver record\n"
                 "against its log, the spanning argument and the witness):\n")
        fh.write(f"python {TOOL_NAME} --verify-evidence .\n")
        fh.write("\n(compute_distance.py --verify-evidence expects all 2k per-logical records and does not\n"
                 "apply to a symmetry-reduced bundle.)\n")
    manifest = {
        "schema_version": 1, "code": code.cid, "matrix_hash": code.matrix_hash,
        "distance": verdict["d_upper"] if verdict["exact"] else None, "exact": bool(verdict["exact"]),
        "proof_level": verdict["proof_level"], "independently_certified": False, "tool": TOOL_NAME,
        "claim": ("The lower bound is solver-attested by the recorded Gurobi bounds of the selected "
                  "per-logical MILPs and extended to all logical operators by the code symmetries in "
                  "symmetry_certificate.json. The included checker verifies hashes, the certificate, "
                  "every solver record against its own log, the spanning argument and the explicit "
                  "logical witness exactly; it does not replace the solver lower-bound proof with a "
                  "formal certificate."),
        "artifacts_sha256": cd._artifact_hashes(evidence_dir)}
    cd._write_json(os.path.join(evidence_dir, "manifest.json"), manifest)


def verify_units_bundle(evidence_dir):
    """Re-derive a bundle's bounds without a MILP solver.  Returns (ok, checks, errors)."""
    ev = os.path.abspath(evidence_dir)
    errors, checks = [], []
    need = ["manifest.json", "result.json", "run_metadata.json", "checkpoint.jsonl",
            "symmetry_certificate.json", "compute_distance.py", TOOL_NAME]
    missing = [f"missing {name}" for name in need if not os.path.exists(os.path.join(ev, name))]
    if missing:
        return False, checks, missing

    def load(name):
        with open(os.path.join(ev, name), encoding="utf-8") as fh:
            return json.load(fh)
    manifest, result, meta, cert = (load(x) for x in ("manifest.json", "result.json", "run_metadata.json",
                                                      "symmetry_certificate.json"))
    hashed = manifest.get("artifacts_sha256", {})
    bad = [rel for rel, sha in hashed.items()
           if not os.path.exists(os.path.join(ev, *rel.split("/"))) or cd._file_sha256(os.path.join(ev, *rel.split("/"))) != sha]
    errors += [f"SHA-256 mismatch or missing: {rel}" for rel in bad]
    if not bad:
        checks.append(f"artifact SHA-256 hashes ({len(hashed)} files)")
    for name, key in (("compute_distance.py", "tool_sha256"), (TOOL_NAME, "units_tool_sha256")):
        if cd._file_sha256(os.path.join(ev, name)) != meta.get(key):
            errors.append(f"{name} is not the copy recorded in run_metadata.json")

    cid = result.get("code")
    path = os.path.join(ev, "codes", f"{cid}.npz")
    if not os.path.exists(path):
        return False, checks, errors + [f"missing codes/{cid}.npz"]
    with np.load(path, allow_pickle=False) as z:
        Hx, Hz = z["Hx"], z["Hz"]
    try:
        code = _Code(cid, Hx, Hz, cert)
    except (ValueError, RuntimeError) as exc:
        return False, checks, errors + [str(exc)]
    if code.matrix_hash != result.get("matrix_hash") or code.matrix_hash != manifest.get("matrix_hash"):
        errors.append("canonical matrix hash does not match result/manifest")
    if (code.n, code.k) != (result.get("n"), result.get("k")):
        errors.append(f"computed [[{code.n},{code.k}]] does not match result")
    checks.append(f"CSS matrices [[{code.n},{code.k}]]; symmetry certificate: {code.Q.shape[0]} permutations "
                  f"preserving both row spaces, swap {'valid' if code.swap is not None else 'none'}, "
                  f"parity Z={code.parity['Z']} X={code.parity['X']} (all checked exactly)")

    wit = []
    if os.path.exists(os.path.join(ev, "witness.json")):
        w = load("witness.json")
        try:
            wit = [_witness(code.Hx, code.Hz, w.get("component"), w.get("support"), "witness.json")]
            if w.get("weight") != wit[0]["weight"] or w.get("matrix_hash") != code.matrix_hash:
                errors.append("witness.json weight/matrix_hash fields are inconsistent")
        except ValueError as exc:
            errors.append(str(exc))
    entries = own_entries(os.path.join(ev, "checkpoint.jsonl"), ev)
    foreign = [r for r, _ in entries if r.get("matrix_hash") != code.matrix_hash or r.get("code") != cid]
    if foreign:
        errors.append(f"{len(foreign)} checkpoint record(s) belong to another code or matrix")
    for rec, log in entries:
        rel = os.path.relpath(log, ev).replace(os.sep, "/") if log else None
        if rel and not rec.get("error") and rel not in hashed:
            errors.append(f"solver log {rel} is not covered by the manifest")
    try:
        state = evaluate(code, entries, wit)
    except RuntimeError as exc:
        return False, checks, errors + [str(exc)]
    worker_errors = 0
    for u, rec, why in state["rejected"]:
        if rec.get("error"):
            worker_errors += 1
        else:
            errors.append(f"record {_unit_name(u)} (line {rec.get('_line')}): {why}")
    checks.append(f"{sum(len(v) for v in state['valid'].values())} solver record(s) agree with their Gurobi logs"
                  + (f" ({worker_errors} worker-error record(s) ignored)" if worker_errors else ""))
    for name, L in state["L"].items():
        if (result.get("sides") or {}).get(name, {}).get("L") != L:
            errors.append(f"side {name}: recomputed L = {L} differs from result")
    if (state["d_lower"], state["D"], state["exact"]) != (result.get("d_lower"), result.get("d_upper"),
                                                          bool(result.get("exact"))):
        errors.append(f"recomputed d_lower={state['d_lower']}, d_upper={state['D']}, exact={state['exact']} "
                      "do not reproduce result.json")
    else:
        checks.append("spanning argument: " + ", ".join(f"{n_} L={L}" for n_, L in state["L"].items())
                      + f" -> {state['d_lower']} <= d <= {state['D']}" + (" [EXACT]" if state["exact"] else ""))
    if wit and wit[0]["weight"] == state["D"]:
        checks.append(f"explicit weight-{state['D']} logical witness (no record holds a lighter one)")
    elif result.get("d_upper") is not None:
        errors.append("witness.json is missing or not the lightest validated logical")
    if result.get("exact"):
        checks.append("proof level: solver-attested global bounds + exactly checked symmetry reduction "
                      "(not a formal certificate)")
    return not errors, checks, errors


# ===========================================================================
#  CLI
# ===========================================================================
def _parse_cli(argv):
    p = argparse.ArgumentParser(description="Prove d >= D for a CSS code with only the per-logical MILPs "
                                            "(compute_distance's model) that its symmetry and parity require.")
    p.add_argument("target", nargs="?", help="code filename/stem or unique node id in codes_dir")
    p.add_argument("--config", help="JSON config; relative paths in it are resolved beside it")
    p.add_argument("--codes-dir", help="folder of *.npz codes")
    p.add_argument("--out-dir", help="output root (results_units/<code>/ by default)")
    p.add_argument("--qdist", metavar="RESULT", help="QDistEvol result.json (or its dir): validated witnesses")
    p.add_argument("--witness", action="append", metavar="JSON", help="extra witness file (repeatable)")
    p.add_argument("--known-ub", type=int, help="trusted upper bound from an actual witness")
    p.add_argument("--units", help="auto (default: fewest units), all, or a list like Z0,Z20,X3")
    p.add_argument("--side", choices=["auto", "Z", "X"], help="restrict auto selection to one side")
    p.add_argument("--cap-mode", choices=["target", "cd"], help="target (default) or compute_distance's caps")
    p.add_argument("--import-checkpoint", action="append", metavar="DIR",
                   help="compute_distance results/<code> dir (or evidence dir) to reuse records from (repeatable)")
    p.add_argument("--workers", type=int, help="MILPs solved in parallel (0 = cores // threads)")
    p.add_argument("--threads", type=int, help="Gurobi threads per MILP")
    p.add_argument("--time-limit", type=lambda s: int(float(s)) if float(s).is_integer() else float(s),
                   help="seconds per MILP")
    p.add_argument("--soft-mem-gb", type=float, help="Gurobi SoftMemLimit per MILP (GB)")
    p.add_argument("--nodefile-start-gb", type=float, help="Gurobi NodefileStart (GB)")
    p.add_argument("--nodefile-dir", help="Gurobi NodefileDir")
    p.add_argument("--seed", type=int, help="Gurobi Seed")
    p.add_argument("--plan", action="store_true", help="show what would run, then exit (no solver, no writes)")
    p.add_argument("--no-resume", action="store_true", help="refuse to reuse an existing checkpoint")
    p.add_argument("--verify-evidence", metavar="DIR", help="verify a saved evidence bundle (no solver)")
    return p.parse_args(argv)


def _parse_units(spec):
    if spec in ("auto", "all"):
        return spec
    tokens = spec if isinstance(spec, list) else re.split(r"[,\s]+", str(spec).strip())
    out = []
    for tok in tokens:
        if str(tok).strip():
            m = re.fullmatch(r"([XZ])#?(\d+)", str(tok).strip())
            if not m:
                raise ValueError(f"bad unit {tok!r} (use auto, all, or e.g. Z0,Z20,X3)")
            if (m.group(1), int(m.group(2))) not in out:
                out.append((m.group(1), int(m.group(2))))
    if not out:
        raise ValueError("empty unit list")
    return out


def _load_config(args):
    cfg, base = dict(CONFIG), os.getcwd()
    if args.config:
        path = os.path.abspath(args.config)
        with open(path, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError("config JSON must contain an object")
        cfg.update(loaded)
        base = os.path.dirname(path)

    def rel(p):
        return p if not p or os.path.isabs(p) else os.path.join(base, p)
    for key in ("codes_dir", "out_dir", "qdist_result_path"):
        cfg[key] = rel(cfg.get(key))
    for key in ("witness_files", "import_checkpoints"):
        cfg[key] = [rel(p) for p in cfg.get(key) or []]
    for flag, key in (("codes_dir", "codes_dir"), ("out_dir", "out_dir"), ("qdist", "qdist_result_path")):
        if getattr(args, flag):
            cfg[key] = os.path.abspath(getattr(args, flag))
    cfg["witness_files"] += [os.path.abspath(p) for p in args.witness or []]
    cfg["import_checkpoints"] += [os.path.abspath(p) for p in args.import_checkpoint or []]
    for flag, key in (("known_ub", "known_upper_bound"), ("units", "units"), ("side", "side"),
                      ("cap_mode", "cap_mode"), ("workers", "pool_workers"), ("threads", "threads_per_task"),
                      ("time_limit", "per_logical_time_limit_s"), ("soft_mem_gb", "gurobi_soft_mem_limit_gb"),
                      ("nodefile_start_gb", "gurobi_nodefile_start_gb"), ("nodefile_dir", "gurobi_nodefile_dir"),
                      ("seed", "gurobi_seed")):
        if getattr(args, flag) is not None:
            cfg[key] = getattr(args, flag)
    if args.no_resume:
        cfg["resume"] = False
    cfg["solver"] = "gurobi"                    # records are checked against Gurobi logs
    if cfg["cap_mode"] not in ("target", "cd") or cfg["side"] not in ("auto", "Z", "X"):
        raise ValueError("cap_mode must be target|cd and side auto|Z|X")
    if int(cfg["threads_per_task"]) < 1 or int(cfg["pool_workers"]) < 0:
        raise ValueError("threads_per_task must be >= 1 and pool_workers >= 0")
    if cfg.get("known_upper_bound") is not None:
        cfg["known_upper_bound"] = int(cfg["known_upper_bound"])
        if cfg["known_upper_bound"] <= 0:
            raise ValueError("known_upper_bound must be a positive witness weight")
    cfg["_units"] = _parse_units(cfg["units"])
    return cfg


def _print_plan(code, state, run, report, imported, skipped, cfg):
    T = report["T"]
    print(f"\n{code.cid}  [[{code.n},{code.k}]]  symmetries used: {code.Q.shape[0]}  "
          f"swap: {'yes' if code.swap is not None else 'no'}  parity Z/X: {code.parity['Z']}/{code.parity['X']}")
    print(f"witnesses: D = {state['D']}" + (f" ; known_ub = {cfg.get('known_upper_bound')}"
                                            if cfg.get("known_upper_bound") is not None else "")
          + f" ; target T = {T} ; cap mode {cfg['cap_mode']}")
    for u, lb, status, src, line in imported:
        print(f"import {_unit_name(u)} lb={lb} {status}  <- {src}:{line}")
    for u, src, line, why in skipped:
        print(f"not imported {_unit_name(u)} ({src}:{line}): {why}")
    for u, rec, why in state["rejected"]:
        print(f"ignored record {_unit_name(u)} ({rec.get('solver_log')}): {why}")
    print(f"current bound: {state['d_lower']} <= d <= {state['D']}" + ("  [EXACT]" if state["exact"] else ""))
    for name, s in report["sides"].items():
        print(f"side {name}: L = {state['L'][name]} ; settled (lb >= T): "
              f"{', '.join(_unit_name(u) for u in s['have']) or '-'} ; {s['status']}")
    if report["exhausted"]:
        print("exhausted (same cap, full time limit, not settled): "
              + ", ".join(_unit_name(u) for u in sorted(report["exhausted"])))
    for u in run:
        cap, start, _, _ = report["specs"][u]
        print(f"  run {_unit_name(u):6} cap {cap}{' + QDist start' if start is not None else ''}")
    thr = int(cfg["threads_per_task"])
    pw = min(len(run), int(cfg["pool_workers"]) or max(1, (os.cpu_count() or 2) // thr)) if run else 0
    print(f"{len(run)} unit(s) to run ; workers={pw} x threads={thr} ; "
          f"time limit {cfg['per_logical_time_limit_s']} s per unit")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = _parse_cli(argv)
    if args.verify_evidence:
        ok, checks, errors = verify_units_bundle(args.verify_evidence)
        for check in checks:
            print(f"PASS {check}")
        for error in errors:
            print(f"FAIL {error}")
        print("VERIFIED" if ok else "VERIFICATION FAILED")
        return 0 if ok else 2
    try:
        cfg = _load_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"configuration error: {exc}")
        return 2
    target = (args.target or cfg.get("target") or "").strip()
    if not target:
        print(f"No target set. Pass a code on the CLI. Available codes in {cfg['codes_dir']}/:")
        for name in cd.list_codes(cfg["codes_dir"]):
            print("   ", name)
        return 1
    try:
        cid, Hx, Hz = cd.resolve_one_code(cfg["codes_dir"], target)
        code = _Code(cid, Hx, Hz, find_symmetry(Hx, Hz))
        if isinstance(cfg["_units"], list) and any(u[1] >= code.k for u in cfg["_units"]):
            raise ValueError(f"unit index out of range (k={code.k})")
        witnesses, qdist = load_witnesses(cfg, cid, Hx, Hz, code.matrix_hash)
    except (FileNotFoundError, ValueError) as exc:
        print(f"target '{target}': {exc}")
        return 2
    code_path = cd.list_codes(cfg["codes_dir"])[cid]
    out_dir = os.path.join(cfg["out_dir"], cid)
    evidence_dir, ckpt = os.path.join(out_dir, "evidence"), os.path.join(out_dir, "checkpoint.jsonl")
    if (os.path.exists(os.path.join(evidence_dir, "run_metadata.json"))
            and not os.path.exists(os.path.join(evidence_dir, "symmetry_certificate.json"))):
        print(f"{out_dir} holds a compute_distance run (its evidence would be rewritten): use another "
              f"--out-dir and pass that folder to --import-checkpoint instead")
        return 2
    if not cfg["resume"] and os.path.exists(ckpt) and os.path.getsize(ckpt) > 0:
        print(f"resume is off but {ckpt} exists: use another --out-dir (records are never deleted here)")
        return 2
    entries = own_entries(ckpt, evidence_dir) if cfg["resume"] else []
    try:
        if args.plan:                           # dry run: nothing is written
            imported, skipped = import_checkpoints(cfg, code, entries, witnesses)
            state = evaluate(code, entries, witnesses, cfg.get("known_upper_bound"))
            run, report = plan_units(cfg, code, state, qdist)
            _print_plan(code, state, run, report, imported, skipped, cfg)
            return 0
        os.makedirs(out_dir, exist_ok=True)
        evidence_dir, run_meta = cd._prepare_evidence_bundle(out_dir, cid, code_path, cfg, argv)
        cd._write_json(os.path.join(evidence_dir, "symmetry_certificate.json"), code.cert)
        with open(os.path.join(evidence_dir, "invocations.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"started_at_utc": cd._utc_now(), "argv": list(argv),
                                 "config": cd._public_config(cfg)}) + "\n")
        imported, skipped = import_checkpoints(cfg, code, entries, witnesses, evidence_dir, ckpt)
        for u, lb, status, src, line in imported:
            cd._log(f"imported {_unit_name(u)} lb={lb} {status} from {src}:{line}", out_dir)
        for u, src, line, why in skipped:
            cd._log(f"not imported {_unit_name(u)} ({src}:{line}): {why}", out_dir)
        attempted = set()
        while True:
            state = evaluate(code, entries, witnesses, cfg.get("known_upper_bound"))
            run, report = plan_units(cfg, code, state, qdist, attempted)
            cd._log(f"{cid}: {state['d_lower']} <= d <= {state['D']} ; target T={state['T']} ; "
                    + " ; ".join(f"side {n_} L={state['L'][n_]}: {s['status']}" for n_, s in report["sides"].items()),
                    out_dir)
            if not run:
                break
            run_units(cfg, code, run, report["specs"], evidence_dir, ckpt, out_dir, entries)
            attempted.update(run)
    except (ValueError, RuntimeError) as exc:
        print(f"{cid}: {exc}")
        return 2

    verdict, witness = build_verdict(cfg, code, state)
    res_path = os.path.join(out_dir, "distances.jsonl")
    with open(res_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(verdict) + "\n")
    if witness is not None:
        cd._write_json(os.path.join(out_dir, "witness.json"), witness)
    cd._log("freezing reproducibility evidence bundle", out_dir)
    finalize_bundle(cfg, code, evidence_dir, run_meta, verdict, witness, ckpt, res_path,
                    os.path.join(out_dir, "log.txt"))

    print("\n" + "=" * 66)
    print(f"{'code':<28} {'n':>5} {'k':>4}   distance")
    print("-" * 66)
    lo, hi = verdict["d_lower"], verdict["d_upper"]
    print(f"{cid:<28} {code.n:>5} {code.k:>4}   " + (f"d = {hi}   [EXACT]" if verdict["exact"] else f"{lo} <= d <= {hi}"))
    print("=" * 66)
    print(f"results -> {res_path}\ncheckpoint -> {ckpt}\nevidence -> {evidence_dir}\n"
          f"verify -> python {TOOL_NAME} --verify-evidence {evidence_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
