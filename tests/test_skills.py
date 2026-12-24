"""Unit tests for the read-only candidate analysis and measurement skills.

Covered: sandbox round trips (inspect/generate -> report), report fields, the distance
protocol stub, error fallbacks (tools never raise), node resolution in agent_tools._impl, and
TOOL_GROUPS being plain strings that import without the SDK.

No claude-agent-sdk or LLM credentials are needed (the server-schema test injects a minimal
fake SDK); tests whose optional dependencies are missing are skipped.
"""
import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest

from bp_search import skills
from bp_search.agent_tools import (
    QEC_SERVER_NAME, TOOL_GROUPS, check_build_impl, code_report_impl,
    codes_equivalent_impl, get_candidate_context_impl, get_family_impl,
    inspect_candidate_impl,
)
from bp_search.family_registry import FamilyRegistry, family_from_draft
from bp_search.sandbox import Sandbox

# A small beyond-LP candidate on D_t with non-normal K=<f> (after the families/toolkit
# self-check and the prompt examples).
BUILD_SRC = '''\
from bp_search.group import LazyGroup
from families.toolkit import dihedral_group, subgroup

def build(t):
    G = dihedral_group(t, cls=LazyGroup)
    def el(rot, flip):
        return G.index[(rot % t, flip % 2)]
    K = subgroup(G, [el(0, 1)])              # <f> = {e, f}, non-normal for t >= 3
    A = [[[el(0, 0)], [el(1, 0)]], [[el(2, 0)], [el(0, 0)]]]
    B = [[[el(0, 0)], [el(3, 0)]], [[el(1, 0)], [el(0, 0)]]]
    return {"G": G, "stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}
'''

BROKEN_SRC = "def build(t):\n    raise ValueError('boom')\n"

T = 6                                        # |D_6| = 12


@pytest.fixture(scope="module")
def sandbox():
    return Sandbox(timeout_s=90, mem_mb=2048, group_order_cap=2000)


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


# --------------------------------------------------------------------------- #
# Group and code reports (delegating to construction.inspect / matrix_report)  #
# --------------------------------------------------------------------------- #
def test_group_report(sandbox):
    rep = skills.candidate_group_report(sandbox, BUILD_SRC, T)
    assert "error" not in rep, rep
    assert rep["group_order"] == 2 * T          # |D_t| = 2t
    assert rep["subgroup_ok"]["K"] is True      # K is a valid subgroup
    assert rep["normal_flags"]["K"] is False    # K=<f> is not normal
    assert rep["degenerate_LP"] is False        # non-abelian D_t + non-normal K => beyond-LP
    assert isinstance(rep["coset_count_D"], int) and rep["coset_count_D"] >= 1
    assert rep["n"] > 0


def test_code_report(sandbox):
    rep = skills.candidate_code_report(sandbox, BUILD_SRC, T)
    assert "error" not in rep, rep
    assert rep["css_ok"] is True                # the construction guarantees Hx Hz^T = 0
    assert rep["n"] > 0 and isinstance(rep["k"], int)
    assert isinstance(rep["ldpc_ok"], bool)
    assert rep["row_wt_max"] >= 1 and rep["col_wt_max"] >= 1
    assert rep["overall_weight"] == max(
        rep["row_wt_max"], rep["col_wt_max"])


def test_generate_and_inspect_errors_are_caught(sandbox):
    # Tools never raise: a crashing build(t) -> fallback {"error": ...}
    assert "error" in skills.candidate_code_report(sandbox, BROKEN_SRC, T)
    assert "error" in skills.candidate_group_report(sandbox, BROKEN_SRC, T)


# --------------------------------------------------------------------------- #
# Distance: on the agent side only a stub that explicitly refuses remains       #
# --------------------------------------------------------------------------- #
def test_candidate_distance_is_a_retired_protocol_stub(sandbox):
    for kwargs in ({"method": "fast"}, {"method": "exact"}, {}):
        d = skills.candidate_distance(sandbox, BUILD_SRC, T, **kwargs)
        assert "error" in d
        assert "not an agent tool" in d["error"]
        assert "exact/MILP is retired" in d["error"]
    assert not hasattr(skills, "distance_fast")   # the fast path has been removed entirely


# --------------------------------------------------------------------------- #
# Equivalence: whether two codes are the same code (exact Tanner-graph          #
# isomorphism, needs python-igraph)                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not _has("igraph"), reason="requires python-igraph (BLISS)")
def test_codes_equivalent(sandbox):
    same = skills.candidate_codes_equivalent(sandbox, BUILD_SRC, T, BUILD_SRC, T)
    assert same.get("equivalent") is True, same          # same source, same t -> same code
    # Two codes at different t: here (n, k) happen to coincide (n=32), yet the Tanner-graph
    # isomorphism test still tells them apart, which is why it is stricter than the
    # (n, k)/γ fingerprint.
    diff = skills.candidate_codes_equivalent(sandbox, BUILD_SRC, T, BUILD_SRC, T + 1)
    assert diff.get("equivalent") is False, diff
    assert "A" in diff and "B" in diff


@pytest.mark.skipif(not _has("igraph"), reason="requires python-igraph (BLISS)")
def test_codes_equivalent_impl(sandbox):
    node = SimpleNamespace(generate_src=BUILD_SRC, spec={})
    gm = SimpleNamespace(nodes={"a": node, "b": node})
    assert codes_equivalent_impl(gm, sandbox, "a", T, "b", T)["equivalent"] is True
    assert codes_equivalent_impl(gm, sandbox, "a", T, "b", None)["equivalent"] is True  # t_b defaults to t_a
    assert "error" in codes_equivalent_impl(gm, sandbox, "a", T, "missing", T)  # unknown id does not raise


# --------------------------------------------------------------------------- #
# agent_tools._impl: node_id resolution and fallbacks (pure logic, no SDK)      #
# --------------------------------------------------------------------------- #
def test_impls_resolve_node(sandbox):
    node = SimpleNamespace(generate_src=BUILD_SRC, spec={})
    gm = SimpleNamespace(nodes={"n1": node})
    grp = inspect_candidate_impl(gm, sandbox, "n1", T)
    assert grp["group_order"] == 2 * T
    assert code_report_impl(gm, sandbox, "n1", T)["css_ok"] is True
    assert "error" in inspect_candidate_impl(gm, sandbox, "missing", T)  # unknown id does not raise


def test_check_build_impl(sandbox):
    out = check_build_impl(sandbox, BUILD_SRC, T)
    assert out["group"]["degenerate_LP"] is False
    assert out["code"]["css_ok"] is True
    assert out["code"]["overall_weight"] == max(
        out["code"]["row_wt_max"], out["code"]["col_wt_max"])
    assert "distance" not in out
    assert "error" in check_build_impl(sandbox, "", T)     # empty source -> error


def test_self_checks_reject_what_repair_would_reject():
    from bp_search.agent_tools import probe_score_impl

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("static rejection must not reach the sandbox/evaluator")

    src = "import scipy.sparse\ndef build(t):\n    return None\n"
    out = check_build_impl(Boom(), src, 3)
    assert "Repair would reject" in out["error"] and "scipy.sparse" in out["error"]
    out = probe_score_impl(Boom(), None, family_src="import networkx\ndef build_group(t): ...",
                           build_components_src="def build_components(t, group): ...")
    assert "Repair would reject" in out["error"] and "networkx" in out["error"]
    assert "must define build_components" in check_build_impl(
        Boom(), None, 3, family_src="def build_group(t): ...",
        build_components_src="def other(): ...")["error"]


def test_get_family_impl_returns_complete_executable_record():
    family_src = """\
def build_group(t):
    return ("host", t)
"""
    registry = FamilyRegistry()
    family, _ = registry.register(family_from_draft({
        "canonical_name": "test_host",
        "host_definition": "H(t) = test host",
        "parameter_domain": "t >= 1",
        "probe_ts": [1],
        "build_group_src": family_src,
    }))
    gm = SimpleNamespace(family_registry=registry)

    record = get_family_impl(gm, family.family_id)
    assert record["family_id"] == family.family_id
    assert record["build_group_src"] == family.build_group_src
    assert record["parameter_domain"] == "t >= 1"
    assert "not found" in get_family_impl(gm, "family-missing")["error"]
    assert "non-empty" in get_family_impl(gm, "")["error"]


def test_get_candidate_context_is_targeted_complete_and_read_only():
    def row(t, k, d):
        return {"t": t, "n": 100, "k": k, "k_over_n": k / 100,
                "d_probe": d, "d_source": "qdistevol_upper", "scored": True,
                "S_raw": (k / 100) * d * d,
                "gamma_novelty": 1.0, "overall_weight": 7}

    parent = SimpleNamespace(
        id="parent", family_id="family-a", parent_ids=[],
        spec={"shape": {"A": [1, 1], "B": [1, 1]}},
        build_components_src="def build_components(t, G): return {}",
        generate_src="", worker_notes="parent note", repair_notes=[],
        evaluation=SimpleNamespace(per_t=[row(4, 4, 5)], failure_reason=None))
    child = SimpleNamespace(
        id="child", family_id="family-a", parent_ids=["parent"],
        spec={"shape": {"A": [1, 2], "B": [1, 1]}},
        build_components_src="def build_components(t, G): return {'changed': True}",
        generate_src="", worker_notes="mechanism lead", repair_notes=[],
        evaluation=SimpleNamespace(per_t=[row(4, 8, 6)], failure_reason=None))
    gm = SimpleNamespace(nodes={"parent": parent, "child": child},
                         credible_ratio=1.3, family_registry=None)

    out = get_candidate_context_impl(gm, "child")
    assert out["node_id"] == "child"
    assert out["spec"] == child.spec
    assert out["program"]["build_components_src"] == child.build_components_src
    assert out["evaluation"]["score_metric"] == "credible_F"
    assert out["worker_note"] == "mechanism lead"
    assert len(out["parent_edges"]) == 1
    edge = out["parent_edges"][0]
    assert edge["parent_id"] == "parent"
    assert edge["parent_program"]["build_components_src"] == \
        parent.build_components_src
    assert edge["changed_axes"]
    assert edge["delta_credible_F"] > 0
    assert "error" in get_candidate_context_impl(gm, "missing")
    assert "error" in get_candidate_context_impl(gm, "")


# --------------------------------------------------------------------------- #
# TOOL_GROUPS: plain string constants, importable anywhere (no SDK needed)     #
# --------------------------------------------------------------------------- #
def test_tool_groups_are_plain_strings():
    assert set(TOOL_GROUPS) == {"researcher", "curator", "worker"}
    for names in TOOL_GROUPS.values():
        assert all(isinstance(n, str) and n.startswith(f"mcp__{QEC_SERVER_NAME}__")
                   for n in names)
    # researcher and curator share the same targeted-context tool and have no distance
    # recomputation tool; the worker must not read that context. probe_score runs the real
    # evaluation (main_loop removes it from the allow-list when worker_probe_enabled=false).
    assert TOOL_GROUPS["researcher"] == TOOL_GROUPS["curator"]
    assert f"mcp__{QEC_SERVER_NAME}__get_candidate_context" in TOOL_GROUPS["researcher"]
    assert f"mcp__{QEC_SERVER_NAME}__get_candidate_context" not in TOOL_GROUPS["worker"]
    assert f"mcp__{QEC_SERVER_NAME}__code_distance" not in TOOL_GROUPS["researcher"]
    assert TOOL_GROUPS["worker"] == [f"mcp__{QEC_SERVER_NAME}__get_family",
                                     f"mcp__{QEC_SERVER_NAME}__check_build",
                                     f"mcp__{QEC_SERVER_NAME}__check_duplicate",
                                     f"mcp__{QEC_SERVER_NAME}__probe_score"]


def test_build_qec_server_exposes_only_the_requested_role_tools(monkeypatch):
    """Tools are filtered at the MCP schema level, not only rejected afterwards via
    allowed_tools."""
    fake_sdk = types.ModuleType("claude_agent_sdk")

    def fake_tool(name, _description, _schema):
        def decorate(fn):
            fn._qec_tool_name = name
            return fn
        return decorate

    def fake_create_sdk_mcp_server(*, name, version, tools):
        return {"name": name, "version": version, "tools": list(tools)}

    fake_sdk.tool = fake_tool
    fake_sdk.create_sdk_mcp_server = fake_create_sdk_mcp_server
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake_sdk)

    from bp_search.agent_tools import build_qec_server

    server = build_qec_server(
        None, None, enabled_tools=TOOL_GROUPS["worker"])
    visible = {f"mcp__{server['name']}__{tool._qec_tool_name}"
               for tool in server["tools"]}
    assert visible == set(TOOL_GROUPS["worker"])
    assert not (visible & set(TOOL_GROUPS["curator"]))

    analysis_server = build_qec_server(
        None, None, enabled_tools=TOOL_GROUPS["curator"])
    analysis_visible = {
        f"mcp__{analysis_server['name']}__{tool._qec_tool_name}"
        for tool in analysis_server["tools"]}
    assert analysis_visible == set(TOOL_GROUPS["curator"])
    assert not (analysis_visible & set(TOOL_GROUPS["worker"]))

    with pytest.raises(ValueError, match="unknown qec MCP tools"):
        build_qec_server(None, None,
                         enabled_tools=["mcp__qec__not_a_real_tool"])


# --------------------------------------------------------------------------- #
# archive_scan: predicate queries over the archive (the self-falsification     #
# tool curator/researcher use before writing a lesson)                         #
# --------------------------------------------------------------------------- #
def _scan_gm():
    """Minimal graph-manager stub with three evaluated nodes; the fields cover numeric,
    categorical, structural-fingerprint and tag-derived values."""
    def node(nid, *, n, k, d, w, fam, tags, t=4, extra_rows=()):
        row = {"t": t, "n": n, "k": k, "k_over_n": k / n, "d_probe": d,
               "G_gain": 1.0, "gamma_novelty": 1.0, "scored": True,
               "S_raw": (k / n) * (d or 0) ** 2, "S_score": (k / n) * (d or 0) ** 2,
               "d_source": "qdistevol_upper", "overall_weight": w,
               "coset_count_D": 8,
               "structural": {"girth_hx": 6, "girth_hz": 6, "n4_x": 0, "n4_z": 0,
                              "decomposable": False}}
        ev = SimpleNamespace(per_t=[row, *extra_rows], champion_t=t)
        return SimpleNamespace(id=nid, status="evaluated", evaluation=ev,
                               family_id=fam, tags=tags, task_kind="auto_refine")
    gamma0_row = {"t": 9, "n": 100, "k": 5, "scored": True, "gamma_novelty": 0.0,
                  "d_probe": None, "d_source": "skipped_gamma0", "S_score": 0.0,
                  "overall_weight": 8, "structural": {}}
    nodes = {
        "node-a": node("node-a", n=336, k=22, d=24, w=8, fam="family-x",
                       tags=["normal_K", "degenerate_LP"]),
        "node-b": node("node-b", n=288, k=28, d=16, w=8, fam="family-y",
                       tags=["non_normal_K", "beyond_LP"], extra_rows=(gamma0_row,)),
        "node-c": node("node-c", n=120, k=6, d=8, w=6, fam="family-x",
                       tags=["K:trivial", "degenerate_LP"]),
    }
    return SimpleNamespace(nodes=nodes, credible_ratio=1.3)


def test_archive_scan_counts_and_counterexamples():
    from bp_search.agent_tools import archive_scan_impl
    gm = _scan_gm()
    # No filter: champion mode = one row per node
    out = archive_scan_impl(gm)
    assert out["scanned"] == 3 and out["matched"] == 3
    # Prototype falsification query: weight 8, rate >= 0.09 and d >= 13; node-b is the
    # counterexample
    out = archive_scan_impl(gm, where={
        "overall_weight": 8, "rate": {"gte": 0.09}, "d_probe": {"gte": 13}})
    assert out["matched"] == 1
    assert out["examples"][0]["node_id"] == "node-b"
    # Zero matches = the claim holds on the archive
    out = archive_scan_impl(gm, where={"overall_weight": 6, "d_probe": {"gte": 13}})
    assert out["matched"] == 0 and out["examples"] == []
    # Categorical field + "in" operator + family
    out = archive_scan_impl(gm, where={"k_tag": {"in": ["K:trivial"]}})
    assert out["matched"] == 1 and out["examples"][0]["family"] == "family-x"
    # scored mode also counts γ=0 rows in the population
    out = archive_scan_impl(gm, rows="scored")
    assert out["scanned"] == 4
    out = archive_scan_impl(gm, rows="scored", where={"gamma_novelty": 0.0})
    assert out["matched"] == 1 and out["examples"][0]["d_probe"] is None


def test_archive_scan_never_raises_and_validates_input():
    from bp_search.agent_tools import archive_scan_impl
    gm = _scan_gm()
    assert "error" in archive_scan_impl(gm, where={"no_such_field": 1})
    assert "allowed" in archive_scan_impl(gm, where={"n": {"weird_op": 1}})["error"]
    assert "error" in archive_scan_impl(gm, rows="everything")
    assert "error" in archive_scan_impl(gm, sort_by="no_such_field")
    assert "error" in archive_scan_impl(None)
    # Sorting and truncation: limit is clamped to [1, 10]
    out = archive_scan_impl(gm, sort_by="credible_S", limit=2)
    assert [e["node_id"] for e in out["examples"]][:1] == ["node-a"]  # 1.69*22 is the largest
    assert len(out["examples"]) == 2 and "note" in out
