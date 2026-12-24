"""Repair: the code-only "reviewer" of worker deliverables.

Checks, from cheapest to most expensive:

  1. Sigma_BP schema validation (spec.py).
  2. Static check of the split sources: build_group(t) / build_components(t, G)
     must be defined and no dangerous imports are allowed (the legacy
     generate_src/build(t) form is still accepted for compatibility).
  3. Sandbox inspect probes at several t:
       - subgroup closure (every K must be a subgroup);
       - shape consistency. There is no cap on the number of terms or on the
         stabilizer-subgroup sizes: such caps were self-reported by candidates
         and therefore unenforceable; sparsity is controlled solely by the
         global overall-weight cap;
       - normal_flags are recomputed by code and written back into the spec
         (the worker fills them in, Repair verifies them);
       - degeneracy guard: require_beyond_LP with all K normal (or H abelian)
         => reject. require_beyond_LP is a single global switch (set from the
         search config via spec.set_require_beyond_lp; per-spec values are
         ignored); the default false disables the guard and allows LP/abelian
         constructions;
       - coupling repair: local terms are re-projected onto the current
         double-coset space with F_2 deduplication. The cancellation is
         already built into assemble's parity_support; here the result is
         recorded and recipes whose terms cancel to zero entirely are rejected.
  4. Smoke generation: one real assemble run at the smallest successful probe
     t, checking that the CSS condition holds and that
     overall = max(max row weight, total column weight across Hx/Hz) does not
     exceed the global cap.

On rejection a failure_reason is set (repair_reject / degenerate_LP /
generate_error / css_fail / ldpc_violation) so that the Evaluator does not
spend compute on the candidate.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

from bp_search.family_registry import GroupFamily
from bp_search.sandbox import Sandbox
from bp_search.spec import get_constraints, validate_spec

_FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "shutil", "urllib", "requests",
    "http", "pathlib", "ctypes", "multiprocessing", "importlib",
}
_ALLOWED_PREFIXES = ("bp_search", "families", "qec_score", "numpy", "math",
                     "itertools", "functools", "collections", "random", "json")


@dataclass
class RepairResult:
    passed: bool
    failure_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    probes: list[dict] = field(default_factory=list)     # successful inspect results
    valid_t_hint: list[int] | None = None
    spec: dict = field(default_factory=dict)             # spec, possibly with written-back fields


@dataclass
class FamilyValidationResult:
    passed: bool
    notes: list[str] = field(default_factory=list)
    probes: list[dict] = field(default_factory=list)


def _static_check(src: str, entrypoint: str = "build",
                  source_label: str = "generate_src") -> list[str]:
    errs = []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    has_build = any(isinstance(n, ast.FunctionDef) and n.name == entrypoint
                    for n in tree.body)
    if not has_build:
        errs.append(
            f"{source_label} must define {entrypoint} at module top level")
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        for m in mods:
            root = m.split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                errs.append(f"forbidden import {root!r}")
            elif root and not any(m.startswith(p) for p in _ALLOWED_PREFIXES):
                errs.append(f"import {m!r} not in the allowlist {_ALLOWED_PREFIXES}")
    return errs


class Repair:
    def __init__(self, sandbox: Sandbox, t_min: int = 2, t_max: int = 64,
                 max_probe_attempts: int = 8):
        self.sandbox = sandbox
        self.t_min = t_min
        self.t_max = t_max
        self.max_probe_attempts = max_probe_attempts

    # ------------------------------------------------------------------ #
    def validate_family(self, family: GroupFamily) -> FamilyValidationResult:
        """Validate a new H(t) independently of any K/shape/local terms."""
        result = FamilyValidationResult(passed=False)
        errors = _static_check(
            family.build_group_src, entrypoint="build_group",
            source_label="build_group_src")
        if errors:
            result.notes.extend(f"static: {error}" for error in errors)
            return result
        probes = self.sandbox.inspect_family(
            family.build_group_src, family.probe_ts)
        good = [probe for probe in probes if probe.get("ok")]
        result.probes = good
        if not good:
            first_error = next(
                (str(probe.get("error") or "") for probe in probes
                 if not probe.get("ok")), "")
            result.notes.append(
                f"all family probe ts {family.probe_ts} failed: "
                f"{first_error[:500]}")
            return result
        failed = [
            (t, probe) for t, probe in zip(family.probe_ts, probes)
            if not probe.get("ok")
        ]
        if failed:
            result.notes.append(
                f"family probes succeeded on {len(good)}/{len(probes)} legal "
                "samples; failed samples were ignored")
        result.passed = True
        return result

    def check(self, spec: dict, generate_src: str = "", *,
              family_src: str | None = None,
              components_src: str | None = None,
              allow_fixed_matrix: bool = False) -> RepairResult:
        res = RepairResult(passed=False, spec=dict(spec))
        fixed_matrix = spec.get("construction_adapter") == "fixed_public_matrix"
        if fixed_matrix and not allow_fixed_matrix:
            res.failure_reason = "repair_reject"
            res.notes.append(
                "fixed_public_matrix is reserved for the frozen initial seed catalog")
            return res
        split_mode = family_src is not None or components_src is not None
        sandbox_kwargs = ({
            "family_src": family_src or "",
            "components_src": components_src or "",
        } if split_mode else {})

        # 1. schema
        errs = validate_spec(spec)
        if errs:
            res.failure_reason = "repair_reject"
            res.notes += [f"schema: {e}" for e in errs]
            return res

        # 2. static check
        if split_mode:
            errs = _static_check(
                family_src or "", entrypoint="build_group",
                source_label="build_group_src")
            errs += _static_check(
                components_src or "", entrypoint="build_components",
                source_label="build_components_src")
        else:
            errs = _static_check(
                generate_src,
                entrypoint=("build_matrices" if fixed_matrix else "build"))
        if errs:
            res.failure_reason = "repair_reject"
            res.notes += [f"static: {e}" for e in errs]
            return res

        cons = get_constraints(spec)

        # 3. probes
        meta = self.sandbox.meta(generate_src or None, **sandbox_kwargs)
        if meta.get("ok"):
            res.valid_t_hint = meta.get("valid_t")
        probe_ts = self._probe_ts(res.valid_t_hint)
        inspects = self.sandbox.inspect(
            generate_src or None, probe_ts, **sandbox_kwargs)

        good, errors = [], []
        for t, info in zip(probe_ts, inspects):
            (good if info.get("ok") else errors).append((t, info))
            if len(good) >= 2:
                break
        if not good:
            res.failure_reason = "generate_error"
            first_err = errors[0][1].get("error", "") if errors else ""
            res.notes.append(f"all probe ts {probe_ts} failed: {first_err[:500]}")
            return res
        res.probes = [info for _, info in good]

        for t, info in good:
            if info.get("matrix_mode"):
                continue
            # subgroup closure
            bad_sub = [name for name, ok in info["subgroup_ok"].items() if not ok]
            if bad_sub:
                res.failure_reason = "repair_reject"
                res.notes.append(f"t={t}: stabilizers are not subgroups: {bad_sub}")
                return res
            # shape consistency
            if info["shape"] != {"A": list(spec["shape"]["A"]),
                                 "B": list(spec["shape"]["B"])}:
                res.failure_reason = "repair_reject"
                res.notes.append(
                    f"t={t}: build(t) shape {info['shape']} disagrees with spec.shape")
                return res
            # degeneracy guard: an intrinsic criterion on the (H, K) pair, checked
            # before the local terms
            if cons["require_beyond_LP"] and info["degenerate_LP"]:
                res.failure_reason = "degenerate_LP"
                why = ("H is abelian" if info["abelian"]
                       else "all K are normal")
                res.notes.append(
                    f"t={t}: {why} => degenerates to LP while require_beyond_LP=true")
                return res
            # local terms
            if info["local_terms_invalid"]:
                res.failure_reason = "repair_reject"
                res.notes.append(f"t={t}: local terms contain out-of-range group elements")
                return res
            if info["local_terms_changed"]:
                # coupling repair: repeated representatives of the same double
                # coset are cancelled over F_2 / normalized
                res.notes.append(
                    f"t={t}: local terms re-projected onto the current double-coset space "
                    "with F_2 dedup (L3/L4 coupling repair)")
            canon = info["local_terms_canonical"]
            for name in ("A", "B"):
                if all(not e for row in canon[name] for e in row):
                    res.failure_reason = "repair_reject"
                    res.notes.append(
                        f"t={t}: all local terms of matrix {name} cancel to zero "
                        "(degenerate recipe)")
                    return res

        # write normal_flags back: the code-level check takes precedence
        computed = res.probes[0].get("normal_flags", {})
        declared = (spec.get("stabilizers") or {}).get("normal_flags") or {}
        if declared and any(
                declared.get(k) is not None and bool(declared[k]) != bool(v)
                for k, v in computed.items() if k in declared):
            res.notes.append(
                f"normal_flags disagree with the code-level check; "
                f"overwritten to {computed}")
        res.spec.setdefault("stabilizers", {})["normal_flags"] = computed

        # 4. smoke generation (smallest successful probe t)
        t0 = good[0][0]
        g0 = self.sandbox.run(
            generate_src or None, [{"op": "generate", "t": t0}],
            **sandbox_kwargs)[0]
        if not g0.get("ok"):
            res.failure_reason = "generate_error"
            res.notes.append(
                f"smoke generation at t={t0} failed: {g0.get('error', '')[:500]}")
            return res
        if not g0.get("css_ok"):
            res.failure_reason = "css_fail"
            res.notes.append(f"smoke generation at t={t0}: Hx Hz^T != 0")
            return res
        # Global overall-weight cap (config.toml max_overall_weight). This is the
        # only hard sparsity rule, so it is enforced here; otherwise a bad
        # candidate would reach the Evaluator and only be discarded after
        # failing at every t. Column weight is the total degree of a qubit
        # across Hx and Hz. Only the smoke t is checked here; violations at
        # other t of the family are caught by the Evaluator's per-t validity
        # filter.
        row_w, col_w = g0.get("row_wt_max"), g0.get("col_wt_max")
        overall_w = g0.get("overall_weight")
        if overall_w is None and row_w is not None and col_w is not None:
            overall_w = max(row_w, col_w)
        if (overall_w is not None
                and overall_w > cons["max_overall_weight"]):
            res.failure_reason = "ldpc_violation"
            res.notes.append(
                f"smoke generation at t={t0}: row/total-col/overall weight "
                f"{row_w}/{col_w}/{overall_w} over the global cap "
                f"{cons['max_overall_weight']}")
            return res

        res.passed = True
        return res

    # ------------------------------------------------------------------ #
    def _probe_ts(self, valid_t_hint: list[int] | None) -> list[int]:
        if valid_t_hint:
            ts = sorted(t for t in valid_t_hint if self.t_min <= t <= self.t_max)
            if ts:
                return ts[: self.max_probe_attempts]
        return list(range(self.t_min,
                          min(self.t_min + self.max_probe_attempts, self.t_max + 1)))
