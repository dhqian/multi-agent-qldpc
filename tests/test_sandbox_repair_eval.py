"""Behaviour tests for sandboxed execution, the Repair guards and the Evaluator (cheap backend).

All recipes are free-form build(t) code (the only supported form): the group is built with
families.toolkit and elements are selected via G.index.
"""
import numpy as np
import pytest

from bp_search.evaluator import EvalSettings, Evaluator, make_archive
from bp_search.models import Evaluation, Node
from bp_search.repair import Repair
from bp_search.sandbox import Sandbox, load_matrices

# Dihedral reflection BP code (K=<f> non-normal, 2x3 blocks, two-term local terms) as build(t) code
DIHEDRAL_SRC = '''\
from bp_search.group import LazyGroup
from families.toolkit import dihedral_group, subgroup


def build(t):
    G = dihedral_group(t, cls=LazyGroup)
    def el(rot, flip):
        return G.index[(rot % t, flip % 2)]
    K = subgroup(G, [el(0, 1)])                  # <f> = {e, f}
    A = [[[el(0, 0), el(1, 0)], [el(0, 0), el(2, 0)], [el(0, 0), el(3, 0)]],
         [[el(0, 0), el(3, 0)], [el(0, 0), el(2, 0)], [el(0, 0), el(2, 0)]]]
    B = [[[el(2, 0), el(3, 0)], [el(1, 0), el(2, 0)], [el(1, 0), el(3, 0)]],
         [[el(1, 0), el(2, 0)], [el(2, 0), el(3, 0)], [el(1, 0), el(3, 0)]]]
    return {"G": G, "stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}


def valid_ts():
    return range(4, 200)
'''


def dihedral_bp_spec(require_beyond=True, n_window=(30, 200)):
    return {
        "construction": "coset_orbit_balanced_product",
        "group_family": "D_m (dihedral)",
        "valid_t": "t >= 4",
        "stabilizers": {"mode": "single_K", "K": "K = <f> = {e, f}",
                        "normal_flags": {"K": False}},
        "shape": {"A": [2, 3], "B": [2, 3]},
        "local_terms": {
            "A": [[["e", "r"], ["e", "r^2"], ["e", "r^3"]],
                  [["e", "r^3"], ["e", "r^2"], ["e", "r^2"]]],
            "B": [[["r^2", "r^3"], ["r", "r^2"], ["r", "r^3"]],
                  [["r", "r^2"], ["r^2", "r^3"], ["r", "r^3"]]],
        },
        "scaling_rule": {"group_order": "|D_t| = 2t",
                         "coset_count_D": "D(t) = |K\\H/K|",
                         "block_length": "n = 13 * D(t)",
                         "n_window": list(n_window)},
        "constraints": {"max_local_terms_per_block": 4,
                        "max_stabilizer_size": 8,
                        "max_overall_weight": 14,
                        "require_beyond_LP": require_beyond},
    }


@pytest.fixture(scope="module")
def sandbox():
    return Sandbox(timeout_s=90, mem_mb=2048, group_order_cap=800)


@pytest.fixture(scope="module")
def dihedral_src():
    return DIHEDRAL_SRC


# --------------------------------------------------------------------------- #
# sandbox                                                                      #
# --------------------------------------------------------------------------- #
def test_unified_overall_weight_counts_x_and_z_degree_on_same_qubit(
        monkeypatch):
    """The column weight must add the X and Z sectors on each qubit before taking the maximum."""
    from bp_search import spec as spec_mod
    from bp_search.construction import matrix_report, structural_report
    from bp_search.skills import code_report

    # Every check has row weight 2; each of the first two qubits touches 2 X checks and 2 Z
    # checks, so the overall column weight is 4. Looking at Hx and Hz separately would give 2.
    Hx = np.array([[1, 1, 0], [1, 1, 0]], dtype=np.uint8)
    Hz = np.array([[1, 1, 0], [1, 1, 0]], dtype=np.uint8)
    report = matrix_report(Hx, Hz)
    assert report["css_ok"]
    assert report["row_wt_max"] == 2
    assert report["col_wt_max"] == 4
    assert report["overall_weight"] == 4
    assert "stab_weight" not in report
    structural = structural_report(Hx, Hz)
    assert structural["col_deg"] == [0, 4]
    assert structural["overall_weight"] == 4

    monkeypatch.setattr(spec_mod, "_OVERALL_WEIGHT_CAP", 3)
    checked = code_report(Hx, Hz)
    assert checked["overall_weight_cap"] == 3
    assert checked["ldpc_ok"] is False


def test_evaluator_filters_by_overall_weight_not_sectorwise_column_max():
    settings = EvalSettings(
        n_window=(1, 100), t_min=1, t_max=1, K_rate=1,
        scoring_backend="cheap")
    evaluator = Evaluator(settings, sandbox=None)
    report = {
        "ok": True, "css_ok": True, "n": 3, "k": 1,
        "row_wt_max": 2, "col_wt_max": 4,
        "overall_weight": 4,
    }
    result = evaluator._filter_and_score(
        Node(), [(1, {"degenerate_LP": False})], [report],
        {
            "max_overall_weight": 3,
            "require_beyond_LP": False,
        },
        Evaluation())
    assert result.failure_reason == "ldpc_violation"
    assert result.attempts[0]["overall_weight"] == 4
    assert result.attempts[0]["total_col_wt"] == 4


def test_sandbox_inspect_and_generate(sandbox, dihedral_src, tmp_path):
    infos = sandbox.inspect(dihedral_src, [5, 6])
    assert all(i["ok"] for i in infos)
    assert infos[0]["group_order"] == 10
    assert not infos[0]["degenerate_LP"]

    gen = sandbox.generate(dihedral_src, [6], keep_dir=str(tmp_path))
    assert gen[0]["ok"] and gen[0]["css_ok"]
    Hx, Hz = load_matrices(gen[0]["npz"])
    assert ((Hx @ Hz.T) % 2 == 0).all()
    assert Hx.shape[1] == gen[0]["n"] == infos[1]["n"]


def test_sandbox_module_error_and_timeout(sandbox):
    res = sandbox.run("this is not python", [{"op": "inspect", "t": 3}])
    assert not res[0]["ok"] and "module_error" in res[0]["error"]

    slow = Sandbox(timeout_s=2, mem_mb=512, group_order_cap=800)
    res = slow.run(
        "def build(t):\n    while True:\n        pass\n",
        [{"op": "inspect", "t": 3}])
    assert not res[0]["ok"] and "timeout" in res[0]["error"]


def test_sandbox_group_order_cap(sandbox):
    # Group order 5000 > cap 800: the sandbox rejects the group once build() returns it
    src = ("from bp_search.group import LazyGroup\n"
           "from families.toolkit import cyclic_group, subgroup\n"
           "def build(t):\n"
           "    G = cyclic_group(t, cls=LazyGroup)\n"
           "    K = subgroup(G, [])\n"
           "    A = [[[G.index[0]]]]\n"
           "    B = [[[G.index[0], G.index[1 % t]]]]\n"
           "    return {'G': G, 'stabilizers': {'mode': 'single_K', 'K': K},"
           " 'A': A, 'B': B}\n")
    res = sandbox.run(src, [{"op": "inspect", "t": 5000}])
    assert not res[0]["ok"] and "group_order" in res[0]["error"]


# --------------------------------------------------------------------------- #
# repair                                                                       #
# --------------------------------------------------------------------------- #
def test_repair_passes_valid_bp(sandbox, dihedral_src):
    rep = Repair(sandbox, t_min=4, t_max=16)
    res = rep.check(dihedral_bp_spec(), dihedral_src)
    assert res.passed, res.notes
    assert res.spec["stabilizers"]["normal_flags"] == {"K": False}


def test_repair_degeneration_guard(sandbox):
    """K = <r> (rotation subgroup, index 2, hence normal) must be rejected when the global
    require_beyond_LP switch is on. A per-spec require_beyond_LP is ignored; the only switch is
    spec.set_require_beyond_lp (set from the search configuration), which this test flips
    directly. Local terms are single elements (distinct double cosets) so that F_2
    cancellation does not fire before the guard."""
    src = '''\
from bp_search.group import LazyGroup
from families.toolkit import dihedral_group, subgroup


def build(t):
    G = dihedral_group(t, cls=LazyGroup)
    def el(rot, flip):
        return G.index[(rot % t, flip % 2)]
    K = subgroup(G, [el(1, 0)])                  # <r> rotation subgroup (index 2 -> normal)
    A = [[[el(0, 0)], [el(0, 1)], [el(0, 0)]],
         [[el(0, 1)], [el(0, 0)], [el(0, 1)]]]
    B = [[[el(0, 0)], [el(0, 1)], [el(0, 1)]],
         [[el(0, 1)], [el(0, 0)], [el(0, 0)]]]
    return {"G": G, "stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}


def valid_ts():
    return range(4, 200)
'''
    from bp_search import spec as spec_mod
    try:
        # Switch on: rejected even though the spec says require_beyond_LP=false (per-spec ignored)
        spec_mod.set_require_beyond_lp(True)
        spec = dihedral_bp_spec(require_beyond=False)
        res = Repair(sandbox, t_min=4, t_max=16).check(spec, src)
        assert not res.passed and res.failure_reason == "degenerate_LP"

        # Switch off (default): accepted even though the spec says true
        spec_mod.set_require_beyond_lp(False)
        spec2 = dihedral_bp_spec(require_beyond=True)
        res2 = Repair(sandbox, t_min=4, t_max=16).check(spec2, src)
        assert res2.passed, res2.notes
    finally:
        spec_mod.set_require_beyond_lp(False)      # restore the default for other tests


def test_get_constraints_ignores_per_spec_caps():
    """The caps on local terms per block and stabilizer size are retired: whatever a spec
    declares never enters the effective constraints, so a proposal cannot set its own passing
    bar. The constraints field is optional."""
    from bp_search.spec import get_constraints, validate_spec
    cons = get_constraints({"constraints": {"max_local_terms_per_block": 99,
                                            "max_stabilizer_size": 999}})
    assert "max_local_terms_per_block" not in cons
    assert "max_stabilizer_size" not in cons
    assert set(cons) == {"max_overall_weight", "require_beyond_LP"}
    # Omitting constraints is valid; only a non-dict value is an error
    spec = dihedral_bp_spec()
    spec.pop("constraints", None)
    assert not [e for e in validate_spec(spec) if "constraints" in e]
    spec["constraints"] = "not-a-dict"
    assert any("constraints" in e for e in validate_spec(spec))


def test_get_constraints_global_beyond_lp_overrides_spec():
    """get_constraints always takes require_beyond_LP from the global switch; per-spec values
    are ignored."""
    from bp_search import spec as spec_mod
    from bp_search.spec import get_constraints
    try:
        spec_mod.set_require_beyond_lp(False)
        assert get_constraints({"constraints": {"require_beyond_LP": True}})[
            "require_beyond_LP"] is False
        spec_mod.set_require_beyond_lp(True)
        assert get_constraints({"constraints": {"require_beyond_LP": False}})[
            "require_beyond_LP"] is True
        assert get_constraints({})["require_beyond_LP"] is True
    finally:
        spec_mod.set_require_beyond_lp(False)


def test_repair_rejects_bad_schema_and_bad_src(sandbox, dihedral_src):
    rep = Repair(sandbox, t_min=4, t_max=16)
    bad_spec = dihedral_bp_spec()
    del bad_spec["shape"]
    assert not rep.check(bad_spec, dihedral_src).passed

    res = rep.check(dihedral_bp_spec(),
                    "import os\n\ndef build(t):\n    return None\n")
    assert not res.passed
    assert any("forbidden import" in n for n in res.notes)


def test_repair_rejects_non_subgroup(sandbox):
    src = '''\
from bp_search.group import LazyGroup
from families.toolkit import dihedral_group, subgroup


def build(t):
    G = dihedral_group(t, cls=LazyGroup)
    def el(rot, flip):
        return G.index[(rot % t, flip % 2)]
    A = [[[el(0, 0), el(1, 0)], [el(0, 0), el(2, 0)], [el(0, 0), el(3, 0)]],
         [[el(0, 0), el(3, 0)], [el(0, 0), el(2, 0)], [el(0, 0), el(2, 0)]]]
    B = [[[el(2, 0), el(3, 0)], [el(1, 0), el(2, 0)], [el(1, 0), el(3, 0)]],
         [[el(1, 0), el(2, 0)], [el(2, 0), el(3, 0)], [el(1, 0), el(3, 0)]]]
    K = [int(G.e), 1, 2]                          # set not closed under multiplication (not a subgroup)
    return {"G": G, "stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}


def valid_ts():
    return range(5, 200)
'''
    res = Repair(sandbox, t_min=5, t_max=16).check(dihedral_bp_spec(), src)
    assert not res.passed
    assert any("not subgroups" in n for n in res.notes) or res.failure_reason


# --------------------------------------------------------------------------- #
# evaluator (cheap backend)                                                    #
# --------------------------------------------------------------------------- #
def test_representatives_cover_max_k_max_rate_and_next_max_k():
    def item(t, n, k):
        return {"t": t, "report": {"n": n, "k": k}, "inspect": {}}

    valid = [
        item(1, 400, 30),   # max k
        item(2, 100, 20),   # max rate
        item(3, 300, 25),
        item(4, 200, 25),   # third slot: same k as t3, smaller n wins
    ]
    chosen = Evaluator._choose_representatives(valid, 3)
    assert [row["t"] for row in chosen] == [1, 2, 4]


def test_must_score_ts_forces_a_seat_for_seed_evidence(sandbox, dihedral_src,
                                                       tmp_path):
    """A t with historical distance evidence from a seed must be scored; otherwise the
    write-back finds no scored row and the evidence is silently lost."""
    settings = EvalSettings(n_window=(30, 120), t_min=4, t_max=20, K_rate=1,
                            scoring_backend="cheap")
    ev = Evaluator(settings, sandbox, archive=None,
                   matrices_dir=str(tmp_path))
    node = Node(spec=dihedral_bp_spec(), generate_src=dihedral_src)
    baseline = ev.run(node)
    scored_ts = [p["t"] for p in baseline.per_t if p.get("scored")]
    assert len(scored_ts) == 1
    anchor_t = next(p["t"] for p in baseline.per_t
                    if not p.get("scored") and p["t"] != scored_ts[0])

    node2 = Node(spec=dihedral_bp_spec(), generate_src=dihedral_src)
    forced = ev.run(node2, must_score_ts=[anchor_t])
    forced_scored = {p["t"] for p in forced.per_t if p.get("scored")}
    assert anchor_t in forced_scored           # the anchor gets an extra slot
    assert scored_ts[0] in forced_scored       # the regular representative is not displaced


def test_evaluator_cheap_backend(sandbox, dihedral_src, tmp_path):
    settings = EvalSettings(n_window=(30, 120), t_min=4, t_max=20, K_rate=2,
                            scoring_backend="cheap")
    archive = make_archive(settings=settings)
    ev = Evaluator(settings, sandbox, archive=archive,
                   matrices_dir=str(tmp_path))
    node = Node(spec=dihedral_bp_spec(), generate_src=dihedral_src)
    result = ev.run(node)
    assert result.failure_reason is None
    assert result.F_family > 0
    assert result.champion_t is not None
    scored = [p for p in result.per_t if p.get("scored")]
    assert 1 <= len(scored) <= 2
    assert all(p["css_ok"] for p in scored)
    assert scored[0]["tanner_fingerprint"] is None
    assert scored[0]["tanner_canonical_hash"]
    # K/LP information must be stored per t, not only for Repair's first probe; GraphManager
    # looks it up by champion_t.
    assert all(p.get("inspect_summary", {}).get("t") == p["t"]
               for p in result.per_t)
    champion = next(p for p in result.per_t if p["t"] == result.champion_t)
    assert champion["inspect_summary"]["normal_flags"]
    assert (champion["inspect_summary"]["degenerate_LP"]
            == champion["degenerated_to_LP"])
    assert len(archive) == len(scored)

    # Evaluating the same recipe again: γ should push the duplicate's score to about 0
    node2 = Node(spec=dihedral_bp_spec(), generate_src=dihedral_src)
    result2 = ev.run(node2)
    assert result2.F_family < 0.05 * max(result.F_family, 1e-9) or \
        result2.F_family < result.F_family


def test_evaluator_no_valid_t(sandbox, dihedral_src, tmp_path):
    settings = EvalSettings(n_window=(10 ** 6, 2 * 10 ** 6), t_min=4, t_max=8,
                            scoring_backend="cheap")
    ev = Evaluator(settings, sandbox, matrices_dir=str(tmp_path))
    node = Node(spec=dihedral_bp_spec(), generate_src=dihedral_src)
    result = ev.run(node)
    assert result.failure_reason == "no_valid_t"
    assert result.F_family == 0.0
