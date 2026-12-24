"""Measurement skills for the Researcher / Curator / Worker agents: pure Python logic layer (no SDK import).

**Design constraint:** these tools are only generic **measurement / verification**: they
answer "what does **this** group / code look like", never "what **should** you try". The
module therefore deliberately does **only** two things:

  1. run the split family/components sources (or a single-module build(t)) in a **sandbox
     subprocess** and produce a trustworthy report (bp_search.construction's inspect /
     matrix_report, via bp_search.sandbox): whether the group / subgroups are valid and
     normal, the double-coset count D, whether the code degenerates to an LP,
     n / k / CSS / maximum row weight / total column weight across X and Z / overall weight;
  2. trim the results into small JSON-able dicts.

Distance is **not** among them: QDistEvol runs only at three fixed budget levels (evaluation
10^4, automatic escalation 10^5, Curator-only 10^6 verification), and there is no distance
measurement entry point on the agent side (``candidate_distance`` is kept only as an
explicitly refusing protocol stub).

**No new mathematics**: everything delegates to the fixed construction layer, so it can
never disagree with the downstream Evaluator. **Isolation is preserved**: LLM-written
source runs only in the sandbox subprocess (group_order_cap + timeout + memory limit) and
is never exec'd in the main / agent process.

**Deliberately omitted**: subgroup lattices, candidate-subgroup enumeration, digest
pre-injection. Such "menu" tools would decide for the researcher which K to try, which is
exactly the kind of exploration steering this layer must avoid.

Layering: the functions here take data by (sandbox, program, t), are pure logic, and can be
unit-tested in a plain venv; resolving node_id -> family/components and the SDK @tool
wrappers live in bp_search/agent_tools.py. Heavy dependencies (numpy / qec_score /
construction) are always **imported lazily**, so importing this module alone does not pull
them in.
"""
from __future__ import annotations

import shutil
import tempfile

from bp_search.sandbox import Sandbox, load_matrices
from bp_search.spec import get_constraints


class SkillError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Resolver: build_src -> report / matrices (always via the sandbox subprocess,  #
# never exec'd in-process)                                                      #
# --------------------------------------------------------------------------- #
def inspect_src(sandbox: Sandbox, build_src: str | None, t: int, *,
                family_src: str | None = None,
                components_src: str | None = None) -> dict:
    """Run construction.inspect (group-theoretic check-up) on a build(t) source at t.
    Returns the raw dict of the sandbox inspect op (ok / error / group_order / normal_flags / ...)."""
    return sandbox.inspect(
        build_src, [int(t)], family_src=family_src,
        components_src=components_src)[0]


def matrices_src(sandbox: Sandbox, build_src: str | None, t: int, *,
                 family_src: str | None = None,
                 components_src: str | None = None):
    """Generate (Hx, Hz) in the sandbox, using a temporary directory for the npz (deleted after reading).
    Returns (Hx, Hz, report); raises SkillError if generation fails."""
    keep = tempfile.mkdtemp(prefix="bp_skill_")
    try:
        rep = sandbox.generate(
            build_src, [int(t)], keep_dir=keep,
            family_src=family_src, components_src=components_src)[0]
        if not rep.get("ok"):
            raise SkillError(str(rep.get("error", "generate failed"))[:300])
        Hx, Hz = load_matrices(rep["npz"])
        return Hx, Hz, rep
    finally:
        shutil.rmtree(keep, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Report shaping (JSON-able, trimmed fields)                                    #
# --------------------------------------------------------------------------- #
# Fields of construction.inspect that are useful to experts / workers and JSON-serialisable
_GROUP_FIELDS = (
    "group_order", "abelian", "shape", "subgroup_ok", "normal_flags",
    "stab_sizes", "all_K_trivial", "degenerate_LP", "n", "n_x_checks",
    "n_z_checks", "coset_count_D", "term_counts", "max_terms_per_block",
    "local_terms_changed", "local_terms_invalid",
)


def group_report(inspect_dict: dict) -> dict:
    """Trim the raw sandbox inspect dict into a group-theoretic report."""
    if not inspect_dict.get("ok"):
        return {"error": str(inspect_dict.get("error", "inspect failed"))[:300]}
    out = {"t": inspect_dict.get("t")}
    out.update({k: inspect_dict[k] for k in _GROUP_FIELDS if k in inspect_dict})
    return out


def code_report(Hx, Hz, spec: dict | None = None) -> dict:
    """Code check-up: delegate to ``matrix_report`` and judge LDPC against the uniform overall-weight cap.

    overall weight = max(maximum row weight, total column weight of one qubit across Hx/Hz).
    """
    from bp_search.construction import matrix_report
    rep = matrix_report(Hx, Hz)
    cons = get_constraints(spec or {})
    rep["ldpc_ok"] = bool(
        rep["overall_weight"] <= cons["max_overall_weight"])
    rep["overall_weight_cap"] = cons["max_overall_weight"]
    return rep


# --------------------------------------------------------------------------- #
# Equivalence: are two codes **the same code** (exact Tanner-graph isomorphism,   #
# BLISS)                                                                          #
# --------------------------------------------------------------------------- #
def codes_isomorphic(Hx_a, Hz_a, Hx_b, Hz_b) -> dict:
    """Two CSS codes are **exactly the same** iff their Tanner graphs are isomorphic as
    3-coloured graphs (qubit / X-check / Z-check), i.e. a qubit permutation plus permutations
    of the two check types map one (Hx, Hz) onto the other. Delegates to
    qec_score.dedup.are_isomorphic (BLISS, same as run_dedup.py; stricter than the γ fingerprint).

    Semantics (as in the dedup module): this is Tanner-graph isomorphism **at the generator
    level** (it compares the given check rows, not the full stabilizer group); for a search
    over fixed constructors this is the standard deduplication criterion. Requires
    python-igraph; returns {"error": ...} if it is missing."""
    try:
        from qec_score.dedup import are_isomorphic
    except Exception as e:                       # noqa: BLE001
        return {"error": f"python-igraph (BLISS) unavailable: {e}"}
    try:
        same = bool(are_isomorphic((Hx_a, Hz_a), (Hx_b, Hz_b)))
    except Exception as e:                       # noqa: BLE001
        return {"error": str(e)[:300]}
    return {"equivalent": same,
            "method": ("BLISS Tanner-graph isomorphism (generator level, invariant under "
                       "qubit/check relabeling)")}


# --------------------------------------------------------------------------- #
# Composite high-level functions (called by agent_tools after resolving        #
# node_id -> build_src)                                                         #
# --------------------------------------------------------------------------- #
def candidate_group_report(sandbox: Sandbox, build_src: str | None, t: int, *,
                           family_src: str | None = None,
                           components_src: str | None = None) -> dict:
    """Group-theoretic check-up (inspect_src -> group_report)."""
    return group_report(inspect_src(
        sandbox, build_src, int(t), family_src=family_src,
        components_src=components_src))


def candidate_code_report(sandbox: Sandbox, build_src: str | None, t: int,
                          spec: dict | None = None, *,
                          family_src: str | None = None,
                          components_src: str | None = None) -> dict:
    """Code check-up (generate matrices -> code_report). Returns {"error": ...} if generation fails."""
    try:
        Hx, Hz, _ = matrices_src(
            sandbox, build_src, int(t), family_src=family_src,
            components_src=components_src)
    except SkillError as e:
        return {"error": str(e)}
    return code_report(Hx, Hz, spec)


def candidate_distance(*_args, **_kwargs) -> dict:
    """Protocol stub: distance measurement is not part of the agent tool surface.

    During a search QDistEvol runs only at three fixed budget levels: evaluation 10^4
    (qec_score.scoring), automatic escalation 10^5 (bp_search.distance_escalation) and the
    Curator-only 10^6 verification (bp_search.qdist_verification); exact/MILP distance is not
    used inside the search. The stub writes this protocol into code: any caller gets an
    explicit refusal instead of a silently computed distance."""
    return {"error": (
        "distance measurement is not an agent tool; QDistEvol runs only inside "
        "the evaluator (1e4), the automatic escalation (1e5), and curator "
        "qdist_verification (1e6); exact/MILP is retired")}


def candidate_codes_equivalent(
        sandbox: Sandbox, build_src_a: str | None, t_a: int,
        build_src_b: str | None, t_b: int, *,
        family_src_a: str | None = None,
        components_src_a: str | None = None,
        family_src_b: str | None = None,
        components_src_b: str | None = None) -> dict:
    """Generate the matrices of two candidates and decide whether they are **the same code** (exact Tanner-graph isomorphism).
    Also reports both codes' (n, k) for readability (different n means different codes). Returns {"error": ...} if generation fails."""
    try:
        Hxa, Hza, ra = matrices_src(
            sandbox, build_src_a, int(t_a), family_src=family_src_a,
            components_src=components_src_a)
    except SkillError as e:
        return {"error": f"A(t={t_a}): {e}"}
    try:
        Hxb, Hzb, rb = matrices_src(
            sandbox, build_src_b, int(t_b), family_src=family_src_b,
            components_src=components_src_b)
    except SkillError as e:
        return {"error": f"B(t={t_b}): {e}"}
    out = codes_isomorphic(Hxa, Hza, Hxb, Hzb)
    out["A"] = {"t": int(t_a), "n": int(ra["n"]), "k": int(ra["k"])}
    out["B"] = {"t": int(t_b), "n": int(rb["n"]), "k": int(rb["k"])}
    return out


def candidate_check_build(sandbox: Sandbox, build_src: str | None, t: int,
                          spec: dict | None = None, *,
                          family_src: str | None = None,
                          components_src: str | None = None) -> dict:
    """Worker pre-submission self-check: group check-up + code check-up in one call, no distance search.
    Invalid codes (k=0 / CSS failure / overweight / degenerate LP) are exposed immediately so the worker can fix them before submitting."""
    out = {"t": int(t), "group": candidate_group_report(
        sandbox, build_src, int(t), family_src=family_src,
        components_src=components_src)}
    try:
        Hx, Hz, _ = matrices_src(
            sandbox, build_src, int(t), family_src=family_src,
            components_src=components_src)
    except SkillError as e:
        out["code"] = {"error": str(e)}
        return out
    out["code"] = code_report(Hx, Hz, spec)
    return out
