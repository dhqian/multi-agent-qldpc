"""Sandbox subprocess entry point: runs a candidate program and answers meta/family_inspect/inspect/generate requests.

Usage (invoked by sandbox.py, not by hand):

    python -m bp_search._sandbox_runner <job.json>

job.json:
    {
      # single-module mode
      "src": "<module source defining build(t)>",
      # split mode
      "family_src": "<module source defining build_group(t)>",
      "components_src": "<module source defining build_components(t, G)>",
      "requests": [{"op": "meta"} | {"op": "inspect", "t": 5}
                   | {"op": "generate", "t": 5}],
      "out_dir": "<output directory for results/matrices>",
      "mem_mb": 2048,
      "group_order_cap": 2000
    }

Results are written to out_dir/result.json: {"ok": bool, "results": [...], "stderr_tail": str}.
Matrices are saved as npz in out_dir and the results give their paths; the evaluator reads
only the matrices (core invariant of the framework).
"""
from __future__ import annotations

import io
import json
import os
import sys
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _set_limits(mem_mb: int) -> None:
    try:
        import resource
        soft = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
    except Exception:
        pass  # non-POSIX or insufficient permission: rely on the parent's timeout


def _build_result_ok(br) -> str | None:
    """Check the shape of the build(t) return value; return an error message or None."""
    if not isinstance(br, dict):
        return f"build(t) must return a dict, got {type(br).__name__}"
    for key in ("G", "stabilizers", "A", "B"):
        if key not in br:
            return f"build(t) return value is missing {key!r}"
    A, B = br["A"], br["B"]
    for name, M in (("A", A), ("B", B)):
        if (not isinstance(M, list) or not M
                or any(not isinstance(row, list) or not row for row in M)
                or len({len(row) for row in M}) != 1):
            return f"build(t)['{name}'] must be a non-empty m x n nested list"
        for row in M:
            for entry in row:
                if not isinstance(entry, list):
                    return (f"build(t)['{name}'] entries must be lists of "
                            "element indices")
    return None


def _group_result_ok(G, cap: int) -> dict:
    """Cheap deterministic sanity check for a family builder's returned group."""
    required = ("q", "e", "inv", "mul", "elements")
    missing = [name for name in required if not hasattr(G, name)]
    if missing:
        raise TypeError(f"build_group(t) returned an object missing {missing}")
    q = int(G.q)
    if q <= 0:
        raise ValueError(f"group order must be positive, got {q}")
    if q > cap:
        raise ValueError(f"group_order {q} exceeds the cap {cap}")
    if len(G.elements) != q or len(G.inv) != q:
        raise ValueError("group q disagrees with elements/inverse table length")
    e = int(G.e)
    if not 0 <= e < q:
        raise ValueError(f"identity index {e} is outside [0,{q})")

    # Exhaust small groups; sample a stable spread for large groups.
    if q <= 64:
        sample = list(range(q))
    else:
        sample = sorted({0, e, q - 1}
                        | {int(i * (q - 1) / 15) for i in range(16)})
    for a in sample:
        inv = int(G.inv[a])
        if not 0 <= inv < q:
            raise ValueError(f"inverse index for {a} is outside [0,{q})")
        if int(G.mul(e, a)) != a or int(G.mul(a, e)) != a:
            raise ValueError(f"identity law failed at element {a}")
        if int(G.mul(a, inv)) != e or int(G.mul(inv, a)) != e:
            raise ValueError(f"inverse law failed at element {a}")
        for b in sample:
            product = int(G.mul(a, b))
            if not 0 <= product < q:
                raise ValueError(f"group product ({a},{b}) is outside [0,{q})")
    assoc_sample = sample[:10]
    for a in assoc_sample:
        for b in assoc_sample:
            for c in assoc_sample:
                if int(G.mul(G.mul(a, b), c)) != int(G.mul(a, G.mul(b, c))):
                    raise ValueError(
                        f"associativity failed on sampled triple ({a},{b},{c})")
    return {
        "group_order": q,
        "identity": e,
        "abelian": bool(getattr(G, "abelian", False)),
        "checked_elements": len(sample),
        "checked_associativity_triples": len(assoc_sample) ** 3,
    }


def main(job_path: str) -> int:
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)
    out_dir = job["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    _set_limits(int(job.get("mem_mb", 2048)))
    cap = int(job.get("group_order_cap", 2000))

    # Capture the candidate code's stdout/stderr so it cannot corrupt the protocol
    captured = io.StringIO()
    real_stdout = sys.stdout
    sys.stdout = captured
    sys.stderr = captured

    results: list[dict] = []
    ok = True
    module_ns: dict = {"__name__": "candidate_module"}
    family_ns: dict = {"__name__": "family_module"}
    components_ns: dict = {"__name__": "components_module"}
    build_fn = None
    build_matrices_fn = None
    build_group_fn = None
    meta_ns = module_ns
    try:
        import numpy as np  # noqa: F401
        from bp_search.construction import assemble, inspect as bp_inspect, matrix_report

        try:
            split_mode = bool(job.get("family_src") or job.get("components_src"))
            if split_mode:
                family_src = job.get("family_src") or ""
                components_src = job.get("components_src") or ""
                exec(compile(family_src, "<build_group_src>", "exec"),
                     family_ns)  # noqa: S102
                build_group_fn = family_ns.get("build_group")
                if not callable(build_group_fn):
                    raise TypeError(
                        "build_group_src does not define callable build_group(t)")
                meta_ns = family_ns
                if components_src:
                    exec(compile(components_src, "<build_components_src>", "exec"),
                         components_ns)  # noqa: S102
                    build_components_fn = components_ns.get("build_components")
                    if not callable(build_components_fn):
                        raise TypeError(
                            "build_components_src does not define callable "
                            "build_components(t, G)")
                    meta_ns = components_ns

                    def build_fn(t):
                        G = build_group_fn(t)
                        parts = build_components_fn(t, G)
                        if not isinstance(parts, dict):
                            raise TypeError(
                                "build_components(t, G) must return a dict")
                        if "G" in parts:
                            raise ValueError(
                                "build_components(t, G) must not return/override G")
                        return {"G": G, **parts}
            else:
                exec(compile(job.get("src") or "", "<generate_src>", "exec"),
                     module_ns)  # noqa: S102
                build_fn = module_ns.get("build")
                build_matrices_fn = module_ns.get("build_matrices")
                if not callable(build_fn) and not callable(build_matrices_fn):
                    raise TypeError(
                        "generate_src does not define callable build(t) or "
                        "build_matrices(t)")
        except Exception:
            ok = False
            err = traceback.format_exc(limit=6)
            for _ in job["requests"]:
                results.append({"ok": False, "error": f"module_error: {err}"})

        if (build_fn is not None or build_matrices_fn is not None
                or build_group_fn is not None):
            cache: dict[int, dict] = {}
            matrix_cache: dict[int, tuple] = {}
            group_cache: dict[int, object] = {}

            def group_built(t: int):
                if t not in group_cache:
                    if build_group_fn is None:
                        br = built(t)
                        group_cache[t] = br["G"]
                    else:
                        G = build_group_fn(t)
                        _group_result_ok(G, cap)
                        group_cache[t] = G
                return group_cache[t]

            def built(t: int) -> dict:
                if t not in cache:
                    if build_fn is None:
                        raise ValueError(
                            "family-only source cannot answer candidate operations")
                    br = build_fn(t)
                    msg = _build_result_ok(br)
                    if msg:
                        raise ValueError(msg)
                    G = br["G"]
                    if getattr(G, "q", 10 ** 9) > cap:
                        raise ValueError(
                            f"group_order {G.q} exceeds the cap {cap} (t={t})")
                    cache[t] = br
                return cache[t]

            def matrices_built(t: int):
                if not callable(build_matrices_fn):
                    raise ValueError("source is not a fixed-matrix adapter")
                if t not in matrix_cache:
                    pair = build_matrices_fn(t)
                    if (not isinstance(pair, (tuple, list)) or len(pair) != 2):
                        raise TypeError(
                            "build_matrices(t) must return (Hx, Hz)")
                    Hx = np.asarray(pair[0], dtype=np.uint8) & 1
                    Hz = np.asarray(pair[1], dtype=np.uint8) & 1
                    if Hx.ndim != 2 or Hz.ndim != 2 or Hx.shape[1] != Hz.shape[1]:
                        raise ValueError(
                            "build_matrices(t) returned incompatible 2D matrices")
                    matrix_cache[t] = (Hx, Hz)
                return matrix_cache[t]

            for req in job["requests"]:
                op = req.get("op")
                try:
                    if op == "meta":
                        vt = meta_ns.get("VALID_T")
                        if callable(meta_ns.get("valid_ts")):
                            vt = list(meta_ns["valid_ts"]())
                        elif vt is None and meta_ns is not family_ns:
                            vt = family_ns.get("VALID_T")
                            if callable(family_ns.get("valid_ts")):
                                vt = list(family_ns["valid_ts"]())
                        results.append({
                            "ok": True,
                            "valid_t": [int(x) for x in vt] if vt else None,
                        })
                    elif op == "family_inspect":
                        t = int(req["t"])
                        report = _group_result_ok(group_built(t), cap)
                        report.update({"ok": True, "t": t})
                        results.append(report)
                    elif op == "inspect":
                        t = int(req["t"])
                        if callable(build_matrices_fn):
                            Hx, Hz = matrices_built(t)
                            info = matrix_report(Hx, Hz)
                            info.update({
                                "matrix_mode": True,
                                "subgroup_ok": {}, "normal_flags": {},
                                "degenerate_LP": False, "abelian": False,
                                "local_terms_invalid": False,
                                "local_terms_changed": False,
                                "local_terms_canonical": {"A": [[[]]], "B": [[[]]]},
                            })
                        else:
                            br = built(t)
                            info = bp_inspect(br["G"], br["stabilizers"],
                                              br["A"], br["B"])
                        info["ok"] = True
                        info["t"] = t
                        results.append(info)
                    elif op == "generate":
                        t = int(req["t"])
                        if callable(build_matrices_fn):
                            Hx, Hz = matrices_built(t)
                        else:
                            br = built(t)
                            Hx, Hz = assemble(br["G"], br["stabilizers"],
                                              br["A"], br["B"])
                        rep = matrix_report(Hx, Hz)
                        path = os.path.join(out_dir, f"code_t{t}.npz")
                        np.savez_compressed(path, Hx=Hx, Hz=Hz)
                        rep.update({"ok": True, "t": t, "npz": path})
                        results.append(rep)
                    else:
                        results.append({"ok": False, "error": f"unknown op: {op!r}"})
                except MemoryError:
                    results.append({"ok": False,
                                    "error": "memory_limit: sandbox memory limit exceeded"})
                except Exception:
                    results.append({"ok": False,
                                    "error": traceback.format_exc(limit=6)})
    finally:
        sys.stdout = real_stdout
        sys.stderr = sys.__stderr__

    tail = captured.getvalue()[-2000:]
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"ok": ok, "results": results, "stderr_tail": tail}, f,
                  ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
