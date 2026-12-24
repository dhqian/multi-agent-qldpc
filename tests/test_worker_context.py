"""Worker context: cross-niche exemplars [EXEMPLARS] and the lineage trail [LINEAGE].

Without these blocks the worker sees only its parent: it cannot see champion
codes from other niches (no implicit crossover channel), nor along which axes
F climbed in its own lineage (only the failure list [AVOID]). Fully offline.
"""
import json
import random

from bp_search.graph_manager import GraphManager
from bp_search.llm.prompts import (WORKER_SELFCHECK_TOOL_DOC, WORKER_SYSTEM,
                                   worker_user_prompt)
from bp_search.llm.worker import Worker
from bp_search.models import Evaluation, Node, TaskUnit


def test_worker_selfcheck_does_not_reject_lp_when_global_guard_is_off():
    assert "When require_beyond_LP is OFF" in WORKER_SELFCHECK_TOOL_DOC
    assert "degenerate while require_beyond_LP is ON" in WORKER_SELFCHECK_TOOL_DOC
    assert "overweight / degenerate), fix" not in WORKER_SELFCHECK_TOOL_DOC


def make_spec(family="D_m (dihedral)", shape=(2, 3), terms_seed=0,
              K="K = {e, f}"):
    m, n = shape
    return {
        "construction": "coset_orbit_balanced_product",
        "group_family": family,
        "valid_t": "t >= 4",
        "stabilizers": {"mode": "single_K", "K": K,
                        "normal_flags": {"K": False}},
        "shape": {"A": [m, n], "B": [m, n]},
        "local_terms": {
            "A": [[[f"s{terms_seed + i + j}"] for j in range(n)] for i in range(m)],
            "B": [[[f"u{terms_seed + i + j}"] for j in range(n)] for i in range(m)],
        },
        "scaling_rule": {"n_window": [40, 400]},
        "constraints": {"require_beyond_LP": True},
    }


def make_node(F, *, parents=(), level="L1", spec=None, task_kind="idea",
              t=6, n=260, k=20):
    ev = Evaluation(
        per_t=[{"t": t, "n": n, "k": k, "k_over_n": k / n, "d_probe": 6,
                "G_gain": 1.1, "gamma_novelty": 0.9, "S_score": F, "S_raw": F,
                "row_wt_max": 8, "col_wt_max": 6,
                "overall_weight": 8,
                "coset_count_D": 20, "css_ok": True, "ldpc_ok": True,
                "degenerated_to_LP": False, "scored": True,
                "tanner_fingerprint": None, "d_source": "qdistevol_upper"}],
        F_family=F, champion_t=t, failure_reason=None)
    return Node(parent_ids=list(parents), mutation_level=level,
                task_kind=task_kind, spec=spec or make_spec(), evaluation=ev)


def seed_elites(gm, entries):
    """Populate gm.elites and gm.nodes directly from entries=[(family_tag, cf), ...].

    Each entry gets its own niche (increasing rate_bin avoids collisions).
    Returns [(node, family, cf)]."""
    out = []
    for i, (family, cf) in enumerate(entries):
        node = make_node(cf, spec=make_spec(family=family, terms_seed=i))
        node.status = "evaluated"
        node.tags = [family, "K:trivial"]
        gm.nodes[node.id] = node
        gm.elites[(family, "K:trivial", round(0.05 * (i % 4), 2), 8)] = (node.id, cf)
        out.append((node, family, cf))
    return out


# --------------------------------------------------------------------------- #
# sample_exemplars                                                             #
# --------------------------------------------------------------------------- #
def test_exemplars_excludes_parent_and_leads_with_best():
    gm = GraphManager()
    ents = seed_elites(gm, [("family:A", 9.0), ("family:A", 50.0),
                            ("family:B", 7.0), ("family:C", 3.0)])
    parent = ents[1][0]                       # the global top score is the parent itself
    got = gm.sample_exemplars(random.Random(0), k=3,
                              exclude_ids={parent.id},
                              parent_family="family:A")
    ids = [e["id"] for e in got]
    assert parent.id not in ids               # the parent is excluded
    assert len(ids) == 3 and len(set(ids)) == 3
    # First slot = global credible_F best after excluding the parent
    # (the 9.0 in family:A; any family qualifies).
    assert got[0]["id"] == ents[0][0].id
    # Remaining slots come from the cross-family pool (B/C suffice, no same-family backfill).
    assert {e["family"] for e in got[1:]} <= {"family:B", "family:C"}
    # Exemplars carry only spec + champion, no executable source.
    assert "spec" in got[0] and "champion" in got[0]
    assert "generate_src" not in got[0]
    assert got[0]["champion"]["n"] == 260     # the champion row is passed through


def test_exemplars_same_family_backfill_and_k0():
    gm = GraphManager()
    ents = seed_elites(gm, [("family:A", 9.0), ("family:A", 5.0),
                            ("family:A", 2.0)])
    # All in the parent's family: the cross-family pool is empty -> backfill from
    # the same family and still return k exemplars.
    got = gm.sample_exemplars(random.Random(1), k=3, exclude_ids=(),
                              parent_family="family:A")
    assert len(got) == 3
    assert {e["id"] for e in got} == {n.id for (n, _f, _c) in ents}
    # k=0 or an empty archive -> [] (no noise when disabled or on a cold start)
    assert gm.sample_exemplars(random.Random(0), k=0) == []
    assert GraphManager().sample_exemplars(random.Random(0), k=3) == []


def test_exemplars_deterministic_under_seed():
    gm = GraphManager()
    seed_elites(gm, [("family:A", 9.0), ("family:B", 5.0),
                     ("family:C", 2.0), ("family:D", 1.0)])
    a = gm.sample_exemplars(random.Random(42), k=3, parent_family="family:A")
    b = gm.sample_exemplars(random.Random(42), k=3, parent_family="family:A")
    assert [e["id"] for e in a] == [e["id"] for e in b]


# --------------------------------------------------------------------------- #
# lineage_trail                                                                #
# --------------------------------------------------------------------------- #
def _chain(gm, Fs):
    """Build a primary-parent chain a->b->c... (differing only on the local_terms axis)
    in gm. Returns the nodes from oldest to newest."""
    nodes = []
    for i, F in enumerate(Fs):
        parents = [nodes[-1].id] if nodes else []
        node = make_node(F, parents=parents, level="L1" if nodes else "L4",
                         spec=make_spec(terms_seed=i),
                         task_kind="auto_refine" if nodes else "seed")
        node.status = "evaluated"
        gm.nodes[node.id] = node
        nodes.append(node)
    return nodes


def test_lineage_trail_axes_and_delta():
    gm = GraphManager()
    a, b, c = _chain(gm, [0.2, 0.5, 0.9])
    trail = gm.lineage_trail(c, depth=4)
    assert [it["id"] for it in trail] == [a.id, b.id, c.id]   # oldest -> newest
    assert trail[0]["changed_axes"] is None and trail[0]["delta_F"] is None
    assert trail[1]["changed_axes"] == ["L1"]                 # only the local-terms axis changed
    assert abs(trail[1]["delta_F"] - 0.3) < 1e-9
    assert abs(trail[2]["delta_F"] - 0.4) < 1e-9
    assert trail[2]["level"] == "L1"


def test_lineage_trail_depth_cap_and_seed_empty():
    gm = GraphManager()
    nodes = _chain(gm, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    trail = gm.lineage_trail(nodes[-1], depth=2)              # walks back only 2 edges
    assert [it["id"] for it in trail] == [n.id for n in nodes[-3:]]
    assert gm.lineage_trail(nodes[0]) == []                   # a seed has no edges to report
    assert gm.lineage_trail(nodes[-1], depth=0) == []


# --------------------------------------------------------------------------- #
# Prompt rendering and pass-through by Worker                                  #
# --------------------------------------------------------------------------- #
def _exemplar(node, family="family:B", cf=5.0):
    return {"id": node.id, "family": family, "credible_F": cf,
            "level": node.mutation_level, "spec": node.spec,
            "champion": {"t": 6, "n": 260, "k": 20}}


def test_worker_prompt_renders_exemplars_and_lineage():
    parent = make_node(0.5)
    ex_node = make_node(0.8, spec=make_spec(family="S_N (symmetric)",
                                            terms_seed=7))
    lineage = [{"id": "n-old", "credible_F": 0.2, "level": None,
                "changed_axes": None, "delta_F": None},
               {"id": parent.id, "credible_F": 0.5, "level": "L1",
                "changed_axes": ["L1"], "delta_F": 0.3}]
    task = TaskUnit(kind="auto_refine", level="L1", parents=[parent])
    prompt = worker_user_prompt(task, [], exemplars=[_exemplar(ex_node)],
                                lineage=lineage)
    assert "[EXEMPLARS]" in prompt and ex_node.id in prompt
    assert "S_N (symmetric)" in prompt                       # the exemplar spec reaches the prompt
    assert "[LINEAGE]" in prompt and "Δaxes=L1" in prompt
    assert "ΔF=+0.3" in prompt and "(= parent)" in prompt
    assert "PARENT_GENERATE_SRC" in prompt                   # the parent block is unaffected
    # Without the new arguments neither block appears (default behaviour, ablation setting).
    plain = worker_user_prompt(task, [])
    assert "[EXEMPLARS]" not in plain and "[LINEAGE]" not in plain


def test_worker_prompt_greenfield_exemplars_no_lineage():
    from bp_search.models import Idea
    idea = Idea(title="A_4 host", level="L4", proposal="H=A_4", greenfield=True,
                tags=["family:alternating", "non_normal_K", "new_direction"])
    task = TaskUnit(kind="idea", level="L4", parents=[], idea=idea)
    ex_node = make_node(0.8)
    prompt = worker_user_prompt(task, [], exemplars=[_exemplar(ex_node)],
                                lineage=[])
    assert "[GREENFIELD]" in prompt
    assert "[EXEMPLARS]" in prompt                           # greenfield families also get references
    assert "[LINEAGE]" not in prompt
    assert "[IDEA_TAGS]" in prompt and "family:alternating" in prompt
    assert "exploration directions, not final facts" in WORKER_SYSTEM
    assert '"<stable_family_name>: <detailed description>"' in WORKER_SYSTEM


class _CaptureClient:
    """Record the user prompt passed to run_role and return a canned worker reply."""

    def __init__(self):
        self.user = None
        src = ("from bp_search.group import LazyGroup\n"
               "from families.toolkit import dihedral_group, subgroup\n"
               "def build(t):\n"
               "    G = dihedral_group(t, cls=LazyGroup)\n"
               "    return {'G': G, 'stabilizers': {'mode': 'single_K',"
               " 'K': subgroup(G, [])}, 'A': [[[G.index[(0, 0)]]]],"
               " 'B': [[[G.index[(1, 0)]]]]}\n")
        self.canned = json.dumps({"spec": {"construction": "x"},
                                  "generate_src": src, "notes": ""})

    def run_role(self, *, system, user, model, role="generic",
                 allowed_tools=None, max_turns=6, max_budget_usd=None,
                 effort=None, **_kw):
        self.user = user
        return self.canned


def test_worker_generate_passes_context_through():
    client = _CaptureClient()
    parent = make_node(0.5)
    task = TaskUnit(kind="auto_refine", level="L1", parents=[parent])
    lineage = [{"id": "n-old", "credible_F": 0.2, "level": None,
                "changed_axes": None, "delta_F": None},
               {"id": parent.id, "credible_F": 0.5, "level": "L1",
                "changed_axes": ["L1"], "delta_F": 0.3}]
    Worker(client, model="stub").generate(
        task, [], exemplars=[_exemplar(make_node(0.9))], lineage=lineage)
    assert "[EXEMPLARS]" in client.user and "[LINEAGE]" in client.user


# --------------------------------------------------------------------------- #
# In-session exploration: [EXPLORE] line, ancestor notes, wall-clock pass-through #
# --------------------------------------------------------------------------- #
class _KwCaptureClient(_CaptureClient):
    def __init__(self):
        super().__init__()
        self.kw = None

    def run_role(self, *, system, user, model, role="generic",
                 allowed_tools=None, max_turns=6, max_budget_usd=None,
                 effort=None, **_kw):
        self.user, self.kw = user, _kw
        return self.canned


def test_worker_explore_prompt_and_wall_timeout():
    client = _KwCaptureClient()
    parent = make_node(0.5)
    task = TaskUnit(kind="auto_refine", level="L1", parents=[parent])
    Worker(client, model="stub", probe_enabled=True, max_turns=24,
           wall_timeout_s=1800.0).generate(task, [])
    assert "[EXPLORE]" in client.user
    assert "wall clock ~30 min" in client.user and "turn limit 24" in client.user
    assert "no probe quota" in client.user        # bounded by time, not by a call count
    assert client.kw.get("wall_timeout_s") == 1800.0


def test_worker_without_probe_no_explore_line():
    client = _KwCaptureClient()
    task = TaskUnit(kind="auto_refine", level="L1", parents=[make_node(0.5)])
    Worker(client, model="stub").generate(task, [])   # probe_enabled defaults to False
    assert "[EXPLORE]" not in client.user
    assert client.kw.get("wall_timeout_s") is None


def test_lineage_block_renders_ancestor_notes():
    from bp_search.llm.prompts import _lineage_block
    lineage = [{"id": "n-old", "credible_F": 0.2, "level": None,
                "changed_axes": None, "delta_F": None,
                "note": "tried two-term enrichment, girth collapsed, reverted to single terms"},
               {"id": "n-par", "credible_F": 0.5, "level": "L1",
                "changed_axes": ["L1"], "delta_F": 0.3, "note": None}]
    block = _lineage_block(lineage)
    assert "note: tried two-term enrichment" in block
    assert "n-par F=0.5 (= parent)" in block      # the parent marker is on the node line


def test_probe_score_impl_payload_and_errors():
    from bp_search.agent_tools import probe_score_impl
    from bp_search.models import Evaluation

    class _FakeEvaluator:
        def __init__(self):
            self.calls = 0

        def run(self, node):
            self.calls += 1
            return Evaluation(
                per_t=[{"t": 4, "n": 91, "k": 8, "k_over_n": 8 / 91,
                        "d_probe": 4, "d_source": "qdistevol_upper",
                        "G_gain": 1.2, "S_score": 1.5, "row_wt_max": 8,
                        "col_wt_max": 6, "overall_weight": 8,
                        "structural": {"girth_hx": 8, "girth_hz": 10},
                        "scored": True,
                        "tanner_fingerprint": "internal field must not leak"}],
                F_family=1.5, champion_t=4)

    ev = _FakeEvaluator()
    out = probe_score_impl(ev, "def build(t): ...",
                           spec_json='{"group_family": "S_N"}')
    assert out["score_metric"] == "credible_F"
    assert out["credible_F"] == 1.5 and out["champion_t"] == 4
    assert out["per_t"][0]["credible_S"] == 1.5
    assert out["per_t"][0]["overall_weight"] == 8
    assert out["per_t"][0]["capped"] is False
    assert "F_family" not in out and "S_score" not in out["per_t"][0]
    assert "tanner_fingerprint" not in out["per_t"][0]    # rows are trimmed
    assert "G_gain" not in out["per_t"][0]                # the retired decoding gain is not shown to the worker
    assert "stab_weight" not in out["per_t"][0]            # the retired weight definition is not shown to agents
    # No call quota: repeated calls all succeed (limits are wall clock, turns and budget).
    for _ in range(6):
        assert "error" not in probe_score_impl(ev, "def build(t): ...")
    assert ev.calls == 7
    assert probe_score_impl(None, "x")["error"].startswith("probe_score is not enabled")
    assert "non-empty" in probe_score_impl(ev, "  ")["error"]


def test_worker_scoring_docs_use_g_free_contract():
    from bp_search.llm.prompts import RESEARCHER_SYSTEMS, WORKER_PROBE_TOOL_DOC

    assert "credible_S = (k/n)·min(d_probe, credible_ratio·√n)²" in \
        WORKER_PROBE_TOOL_DOC
    assert "un-capped" not in WORKER_PROBE_TOOL_DOC
    assert "d_probe alone has zero value" in WORKER_PROBE_TOOL_DOC
    assert "d²·G" not in WORKER_SYSTEM
    assert "BP+OSD" not in WORKER_SYSTEM
    decoding_prompt = RESEARCHER_SYSTEMS["researcher_decoding"]
    assert "credible_S = (k/n)·min(d_probe, credible_ratio·sqrt(n))²" in decoding_prompt
    assert "BP+OSD" not in decoding_prompt


def test_mechanism_analysis_prompt_contract_is_role_consistent():
    from bp_search.llm import prompts

    for system_prompt in prompts.RESEARCHER_SYSTEMS.values():
        assert "[MECHANISM EVIDENCE]" in system_prompt
        assert "[TARGETED CANDIDATE CONTEXT]" in system_prompt
        assert "This is a capability, not a per-expert quota" in system_prompt
        assert "unrestricted graph access" in system_prompt
    assert "For every mechanism-derived proposal" in prompts.CRITIQUE_INSTRUCTION

    for system_prompt in (prompts.CURATOR_SUMMARIZE_SYSTEM,
                          prompts.CURATOR_SYNTHESIZE_SYSTEM):
        assert "[MECHANISM EVIDENCE]" in system_prompt
        assert "[TARGETED CANDIDATE CONTEXT]" in system_prompt
        assert "Evidence source is not automatically execution parent" in system_prompt

    assert "Staying close to a top candidate is not by itself low novelty" in \
        prompts.PRIORITY_RUBRIC_DOC
    assert "[MECHANISM EVIDENCE]" not in prompts.WORKER_SYSTEM


def test_every_agent_system_has_the_same_unambiguous_weight_definition():
    from bp_search.llm.prompts import (
        CURATOR_SETTLE_SYSTEM,
        CURATOR_SUMMARIZE_SYSTEM,
        CURATOR_SYNTHESIZE_SYSTEM,
        RESEARCHER_SYSTEMS,
    )

    systems = {
        "worker": WORKER_SYSTEM,
        "curator_summarize": CURATOR_SUMMARIZE_SYSTEM,
        "curator_synthesize": CURATOR_SYNTHESIZE_SYSTEM,
        "curator_settle": CURATOR_SETTLE_SYSTEM,
        **RESEARCHER_SYSTEMS,
    }
    required = (
        "col_wt_max = max_j[colsum(H_X)_j + colsum(H_Z)_j]",
        "overall_weight = max(row_wt_max, col_wt_max)",
        "max_overall_weight caps overall_weight",
        "MAP-Elites weight bins also use",
        "retired",
        "stab_weight",
    )
    for role, system in systems.items():
        for phrase in required:
            assert phrase in system, (role, phrase)
        assert "max_check_weight" not in system, role


def test_agent_summary_recovers_legacy_weight_only_from_structural_truth():
    from bp_search.score_policy import credible_row_summary

    legacy = {
        "t": 4, "n": 100, "k": 10, "k_over_n": 0.1,
        "d_probe": 4, "d_source": "qdistevol_upper",
        "S_score": 1.6, "S_raw": 1.6, "scored": True,
        "row_wt_max": 6, "col_wt_max": 3, "stab_weight": 6,
        "structural": {
            "row_wt": [6, 6],
            "col_deg": [8, 9],
        },
    }
    summary = credible_row_summary(legacy, 1.3)
    assert summary["row_wt_max"] == 6
    assert summary["col_wt_max"] == 9
    assert summary["overall_weight"] == 9
    assert "stab_weight" not in summary


def test_probe_and_parent_choose_current_credible_champion():
    """A raw-d^2 champion must not override the higher-k credible champion under the 1.3 cap."""
    from bp_search.agent_tools import probe_score_impl

    raw_high_d = {
        "t": 6, "n": 384, "k": 16, "k_over_n": 16 / 384,
        "d_probe": 38, "d_source": "qdistevol_upper_escalated",
        "S_raw": 16 / 384 * 38 * 38, "S_score": 16 / 384 * 38 * 38,
        "row_wt_max": 8, "col_wt_max": 8,
        "overall_weight": 8,
        "coset_count_D": 192, "structural": {}, "scored": True,
    }
    credible_high_k = {
        "t": 5, "n": 384, "k": 20, "k_over_n": 20 / 384,
        "d_probe": 26, "d_source": "qdistevol_upper_escalated",
        "S_raw": 20 / 384 * 26 * 26, "S_score": 20 / 384 * 26 * 26,
        "row_wt_max": 8, "col_wt_max": 8,
        "overall_weight": 8,
        "coset_count_D": 192, "structural": {}, "scored": True,
    }

    class _RawChampionEvaluator:
        class _Settings:
            credible_ratio = 1.3
        s = _Settings()

        def run(self, _node):
            return Evaluation(
                per_t=[raw_high_d, credible_high_k],
                F_family=raw_high_d["S_raw"], champion_t=6)

    probe = probe_score_impl(
        _RawChampionEvaluator(), "def build(t): ...")
    assert probe["champion_t"] == 5
    assert probe["credible_F"] == 33.8
    assert probe["per_t"][0]["credible_S"] == 27.04
    assert probe["per_t"][1]["credible_S"] == 33.8
    assert probe["per_t"][0]["capped"] is True
    assert probe["per_t"][1]["capped"] is True

    parent = make_node(0.0)
    parent.evaluation = Evaluation(
        per_t=[raw_high_d, credible_high_k],
        F_family=raw_high_d["S_raw"], champion_t=6)
    extra = make_node(0.0)
    extra.evaluation = Evaluation(
        per_t=[raw_high_d, credible_high_k],
        F_family=raw_high_d["S_raw"], champion_t=6)
    task = TaskUnit(kind="auto_refine", level="L1",
                    parents=[parent, extra])
    prompt = worker_user_prompt(task, [], credible_ratio=1.3)
    assert f"[PARENT_NODE_ID] {parent.id} (champion t=6)" in prompt
    assert prompt.count('"credible_F": 33.8') == 2
    assert prompt.count('"champion_t": 5') == 2
    assert "<EXTRA_PARENT_RESULT>" in prompt
    assert f"F={raw_high_d['S_raw']:.4f}" not in prompt


def test_worker_prompt_uses_configured_credible_ratio():
    parent = make_node(10.0, n=100, k=10)
    row = parent.evaluation.per_t[0]
    row.update(d_probe=20, S_raw=40.0, S_score=40.0)
    prompt = worker_user_prompt(
        TaskUnit(kind="auto_refine", level="L1", parents=[parent]),
        [], credible_ratio=1.2)
    assert "credible_ratio=1.2" in prompt
    assert '"credible_ratio": 1.2' in prompt
    assert '"d_score_cap": 12.0' in prompt
    assert '"credible_F": 14.4' in prompt


def test_check_duplicate_impl_paths(monkeypatch):
    from bp_search import agent_tools, skills
    from bp_search.graph_manager import GraphManager

    gm = GraphManager()
    node = make_node(0.5)
    node.generate_src = "def build(t): ..."
    gm.nodes[node.id] = node

    seen = {}

    def fake_equiv(sandbox, src_a, t_a, src_b, t_b):
        seen.update(src_a=src_a, t_a=t_a, src_b=src_b, t_b=t_b)
        return {"equivalent": True, "n_a": 91, "k_a": 8}

    monkeypatch.setattr(skills, "candidate_codes_equivalent", fake_equiv)
    out = agent_tools.check_duplicate_impl(gm, None, "def build(t): pass",
                                           4, node.id)
    assert out["equivalent"] is True
    assert seen["t_b"] == 6                       # t_node omitted -> the node's champion t, not the draft's t
    assert seen["src_b"] == node.generate_src     # the other source is taken from the graph
    agent_tools.check_duplicate_impl(gm, None, "def build(t): pass", 4, node.id, 9)
    assert seen["t_b"] == 9
    # Error paths: empty source / node not in the graph (message says where to find
    # the real id) / neither node_id nor an archive.
    assert "non-empty" in agent_tools.check_duplicate_impl(gm, None, " ", 4, node.id)["error"]
    err = agent_tools.check_duplicate_impl(gm, None, "x", 4, "PARENT")["error"]
    assert "not found" in err and "[PARENT_NODE_ID]" in err
    assert "required" in agent_tools.check_duplicate_impl(gm, None, "x", 4)["error"]


def test_check_duplicate_scans_whole_archive(monkeypatch):
    """Without node_id, check against the same BLISS archive the evaluator uses;
    with node_id, report both."""
    import threading

    import numpy as np

    from bp_search import agent_tools, skills
    from bp_search.graph_manager import GraphManager
    from qec_score.dedup import DedupSet

    def code(shift):                               # two small non-isomorphic CSS codes
        Hx = np.zeros((1, 4), dtype=np.uint8)
        Hx[0, :2 + shift] = 1
        return Hx, Hx.copy()

    archive = DedupSet()
    archive.add(*code(0), name="node-other_t5")
    drafts = {1: code(0), 2: code(1)}              # t=1 is in the archive, t=2 is a new code
    monkeypatch.setattr(skills, "matrices_src", lambda sandbox, src, t, **kw: (
        *drafts[t], {"n": 4, "k": 1}))
    lock = threading.Lock()

    out = agent_tools.check_duplicate_impl(None, None, "def build(t): pass", 1,
                                           archive=archive, archive_lock=lock)
    assert out["equivalent"] is True and out["archive_duplicate_of"] == "node-other_t5"
    assert out["archive_size"] == 1 and out["A"] == {"t": 1, "n": 4, "k": 1}
    out = agent_tools.check_duplicate_impl(None, None, "def build(t): pass", 2,
                                           archive=archive, archive_lock=lock)
    assert out["equivalent"] is False and out["archive_duplicate_of"] is None
    assert len(archive) == 1                       # read-only: drafts are not added

    gm = GraphManager()
    node = make_node(0.5)
    node.generate_src = "def build(t): ..."
    gm.nodes[node.id] = node
    monkeypatch.setattr(skills, "candidate_codes_equivalent",
                        lambda *a, **kw: {"equivalent": False})
    out = agent_tools.check_duplicate_impl(gm, None, "def build(t): pass", 1, node.id,
                                           archive=archive)
    assert out["equivalent"] is False              # differs from the named node...
    assert out["archive_duplicate_of"] == "node-other_t5"   # ...but duplicates another lineage
