"""weight_class_objective: records, scheduler credit, exemplars and prompts per
overall_weight class.

Without a weight term the objective lets children drift to the weight cap: the
prompt says "compare only by credible_F", the first exemplar is the global
champion, and credit is compared across weight classes. With the flag on, every
one of these compares against the record of the node's own weight class, and the
prompt additionally prefers d_probe < 20 (small enough for a later exact
distance check). With the flag off the behaviour is unchanged. Fully offline.
"""
import json
import random
from types import SimpleNamespace

import pytest

from bp_search.agent_tools import probe_score_impl
from bp_search.graph_manager import GraphManager, _idea_row
from bp_search.llm import prompts
from bp_search.llm.client import LLMError
from bp_search.llm.council import ResearcherCouncil
from bp_search.llm.curator import Curator
from bp_search.llm.worker import Worker
from bp_search.models import Evaluation, Idea, Node, TaskUnit
from bp_search.scheduler import Scheduler

INFO = {"normal_flags": {"K": False}, "degenerate_LP": False}


def make_spec(terms_seed=0):
    return {
        "construction": "coset_orbit_balanced_product",
        "group_family": "D_m (dihedral)",
        "valid_t": "t >= 4",
        "stabilizers": {"mode": "single_K", "K": "K = {e, f}",
                        "normal_flags": {"K": False}},
        "shape": {"A": [2, 3], "B": [2, 3]},
        "local_terms": {
            "A": [[[f"s{terms_seed + i + j}"] for j in range(3)] for i in range(2)],
            "B": [[[f"u{terms_seed + i + j}"] for j in range(3)] for i in range(2)],
        },
        "scaling_rule": {"n_window": [40, 400]},
        "constraints": {"require_beyond_LP": True},
    }


def row(t, F, w, d=6, n=650, k=20):
    # n=650 -> cap 1.3·√650≈33 > d, so credible_S always equals S_raw.
    return {"t": t, "n": n, "k": k, "k_over_n": k / n, "d_probe": d,
            "d_source": "qdistevol_upper", "S_score": F, "S_raw": F,
            "row_wt_max": w, "col_wt_max": w, "overall_weight": w,
            "coset_count_D": 20, "css_ok": True, "ldpc_ok": True,
            "degenerated_to_LP": False, "scored": True, "tanner_fingerprint": None}


def wnode(F, w, *, parents=(), d=6, seed=0, idea_id=None, extra_rows=()):
    ev = Evaluation(per_t=[row(6, F, w, d)] + list(extra_rows), F_family=F,
                    champion_t=6, failure_reason=None)
    return Node(parent_ids=list(parents), mutation_level="L1", task_kind="idea",
                idea_id=idea_id, spec=make_spec(seed), evaluation=ev)


def add(gm, *nodes):
    for node in nodes:
        gm.write_evaluated(node, inspect_info=INFO)
    return nodes


# --------------------------------------------------------------------------- #
# Record table                                                                 #
# --------------------------------------------------------------------------- #
def test_weight_records_are_row_level_with_verifiable_track():
    gm = GraphManager()
    heavy, heavy_v, mixed, dup = add(
        gm,
        wnode(30.0, 10, d=24, seed=1),
        wnode(20.0, 10, d=16, seed=2),
        wnode(12.0, 8, d=18, seed=3, extra_rows=[row(8, 15.0, 9, d=22)]),
        wnode(0.0, 8, seed=4))                     # γ=0 duplicate: credible_S=0, not recorded
    rec = gm.weight_records()
    assert list(rec) == [4, 5, 6, 7, 8, 9, 10]
    assert rec[10]["best"]["node_id"] == heavy.id
    assert rec[10]["best_verifiable"]["node_id"] == heavy_v.id      # d_probe<20
    assert rec[8]["best"]["node_id"] == rec[8]["best_verifiable"]["node_id"] == mixed.id
    assert rec[9]["best"]["node_id"] == mixed.id and rec[9]["best"]["t"] == 8   # non-champion rows count too
    assert rec[9]["best_verifiable"] is None
    assert rec[4] == {"best": None, "best_verifiable": None}
    assert gm.weight_records(exclude_ids={heavy.id})[10]["best"]["node_id"] == heavy_v.id
    assert dup.id not in json.dumps(rec)

    table = gm.weight_record_table(since_count=gm.evaluated_count - 2)
    by_w = {r["overall_weight"]: r for r in table["rows"]}
    assert by_w[8]["record_new_since_last"] is True               # mixed is one of the last two
    assert by_w[10]["record_new_since_last"] is False
    assert by_w[10]["record_d_lt_20"]["d_probe"] == 16
    assert "WITHIN a class" in table["note"]


def test_digest_carries_weight_records_only_when_asked():
    gm = GraphManager()
    add(gm, wnode(10.0, 8))
    assert "weight_records" not in gm.build_digest()
    assert gm.build_digest(weight_records=True)["weight_records"]["rows"]


# --------------------------------------------------------------------------- #
# Exemplars / parent filter                                                    #
# --------------------------------------------------------------------------- #
def _elites(gm, specs):
    out = []
    for i, (F, w) in enumerate(specs):
        node = wnode(F, w, seed=10 * i)
        node.status = "evaluated"
        gm.nodes[node.id] = node
        gm.elites[(f"family:F{i}", "K:trivial", 0.1, w)] = (node.id, F)
        out.append(node)
    return out


def test_exemplars_capped_at_parent_weight_with_heavier_backfill():
    gm = GraphManager()
    heavy, mid, light = _elites(gm, [(40.0, 10), (20.0, 8), (10.0, 6)])
    got = [e["id"] for e in gm.sample_exemplars(random.Random(0), k=2, max_weight=8)]
    assert got[0] == mid.id and set(got) == {mid.id, light.id}
    got3 = [e["id"] for e in gm.sample_exemplars(random.Random(0), k=3, max_weight=8)]
    assert got3[2] == heavy.id                     # heavier classes only fill up a shortfall
    assert gm.sample_exemplars(random.Random(0), k=1)[0]["id"] == heavy.id   # None = no weight cap


def test_parent_filter_overall_weight_key():
    gm = GraphManager()
    w10, w8 = add(gm, wnode(30.0, 10, seed=1), wnode(10.0, 8, seed=2))
    assert {n.id for n in gm.match_parents({"overall_weight": 8}, k=5)} == {w8.id}
    assert {n.id for n in gm.match_parents({"overall_weight": "8,10"}, k=5)} == {
        w8.id, w10.id}
    assert gm.match_parents({"overall_weight": [9]}, k=5) == []
    assert "overall_weight in [9]" in gm.filter_diagnosis({"overall_weight": [9]})
    sch = Scheduler(gm, rng_seed=0)
    idea = Idea(title="w8 record", level="L1",
                target_parent_filter={"overall_weight": [8]})
    sch.enqueue([idea])
    assert idea.status != "dropped"


# --------------------------------------------------------------------------- #
# Scheduler credit + idea outcome                                              #
# --------------------------------------------------------------------------- #
def _credit_setup(flag):
    gm = GraphManager()
    root, heavy = add(gm, wnode(10.0, 8, seed=0), wnode(30.0, 10, seed=1))
    sch = Scheduler(gm, rng_seed=7, weight_class_objective=flag)
    sch.backprop(root)
    sch.backprop(heavy)
    sch.lineage[root.id] = {"N": 3, "best_desc_F": 10.0, "barren": 5}
    return gm, sch, root


def test_heavier_child_only_counts_if_it_beats_the_heavier_record():
    for flag, barren in ((True, 6), (False, 0)):
        gm, sch, root = _credit_setup(flag)
        idea = Idea(title="add terms", level="L1",
                    target_parent_filter={"node_id": root.id})
        sch.enqueue([idea])
        child = wnode(20.0, 10, parents=[root.id], seed=5, idea_id=idea.id)
        add(gm, child)                        # beats parent but not the w10 record 30; no elite slot
        sch.backprop(child)
        assert sch.lineage[root.id]["barren"] == barren, flag
        if flag:
            o = idea.outcome
            assert (o["overall_weight"], o["parent_overall_weight"]) == (10, 8)
            assert o["weight_record_before"] == 30.0 and o["beat_weight_record"] is False
            assert "[w8→w10] beat parent; below w10 record 30.0" in _idea_row(idea)["result"]
        else:
            assert "overall_weight" not in idea.outcome


def test_same_weight_gain_and_lighter_record_are_productive():
    gm, sch, root = _credit_setup(True)
    same = wnode(12.0, 8, parents=[root.id], seed=6)
    add(gm, same)
    sch.backprop(same)
    assert sch.lineage[root.id]["barren"] == 0

    sch.lineage[root.id]["barren"] = 5
    idea = Idea(title="go lighter", level="L1",
                target_parent_filter={"node_id": root.id})
    sch.enqueue([idea])
    lighter = wnode(5.0, 6, parents=[root.id], seed=7, idea_id=idea.id)
    add(gm, lighter)                           # below parent, but sets the w6 record
    sch.backprop(lighter)
    assert sch.lineage[root.id]["barren"] == 0
    assert idea.outcome["beat_weight_record"] is True
    assert "[w8→w6] new w6 record" in _idea_row(idea)["result"]

    lighter2 = wnode(4.0, 6, parents=[root.id], seed=8)
    add(gm, lighter2)                          # below the w6 record and the parent; not elite
    sch.backprop(lighter2)
    assert sch.lineage[root.id]["barren"] == 1


# --------------------------------------------------------------------------- #
# prompt                                                                       #
# --------------------------------------------------------------------------- #
VIEW = {
    "rows": [
        {"overall_weight": 4, "record": None, "record_d_lt_20": None},
        {"overall_weight": 8,
         "record": {"node_id": "n8", "t": 6, "n": 336, "k": 16, "d_probe": 18,
                    "credible_F": 12.5},
         "record_d_lt_20": {"node_id": "n8", "t": 6, "n": 336, "k": 16,
                            "d_probe": 18, "credible_F": 12.5}},
        {"overall_weight": 10,
         "record": {"node_id": "n10", "t": 4, "n": 384, "k": 16, "d_probe": 26,
                    "credible_F": 30.0},
         "record_d_lt_20": None},
    ],
    "parent_weight": 8, "parent_credible_F": 10.0,
}
LINEAGE = [{"id": "n-old", "credible_F": 8.0, "level": None, "changed_axes": None,
            "delta_F": None, "overall_weight": 8}]


def test_worker_prompt_weight_blocks_only_with_view():
    task = TaskUnit(kind="auto_refine", level="L1", parents=[wnode(10.0, 8)])
    p = prompts.worker_user_prompt(task, [], lineage=LINEAGE, probe_enabled=True,
                                   weight_view=VIEW)
    assert "[WEIGHT_RECORDS]" in p and "- w4: record none yet" in p
    assert "[[336,16,d_probe=18]] n8 t=6" in p
    assert "0.800 × the w8 record" in p and "(w10: 30)" in p
    assert "WITHIN the same overall_weight class" in p
    assert "The weight cap is a limit, not a target." in p
    assert "best standing against its own weight class's record" in p
    assert "beat the record of the parent's overall_weight class" in p
    assert "n-old F=8 w=8 (= parent)" in p

    plain = prompts.worker_user_prompt(task, [], lineage=LINEAGE, probe_enabled=True)
    for marker in ("[WEIGHT_RECORDS]", "overall_weight class", "limit, not a target",
                   " w=8", "best standing"):
        assert marker not in plain, marker
    assert "Compare parents and drafts only by credible_F/credible_S." in plain
    assert "submit the single best" in plain

    greenfield = prompts.worker_user_prompt(
        TaskUnit(kind="idea", level="L4", parents=[],
                 idea=Idea(title="new host", level="L4", greenfield=True)),
        [], weight_view={"rows": VIEW["rows"]})
    assert "[WEIGHT_RECORDS]" in greenfield and "Parent:" not in greenfield


def test_parent_holding_record_is_named():
    view = dict(VIEW, parent_credible_F=12.5)
    block = prompts._weight_records_block(view)
    assert "it holds the w8 record" in block


def test_system_prompt_variants():
    assert prompts.worker_system(False) is prompts.WORKER_SYSTEM
    ws = prompts.worker_system(True)
    assert "Submit only the highest-credible_F one" not in ws
    assert "best standing against its own weight class's record" in ws
    assert "d_probe < 20" in ws
    assert ws.index("[Weight-class objective]") < ws.index("Output format:")
    pairs = [(prompts.curator_summarize_system, prompts.CURATOR_SUMMARIZE_SYSTEM),
             (prompts.curator_synthesize_system, prompts.CURATOR_SYNTHESIZE_SYSTEM)]
    pairs += [((lambda flag, e=e: prompts.researcher_system(e, flag)), text)
              for e, text in prompts.RESEARCHER_SYSTEMS.items()]
    for fn, base in pairs:
        assert fn(False) is base
        on = fn(True)
        assert on.startswith(base.split("[Weight-class objective]")[0][:200])
        assert "digest.weight_records" in on
        assert '{"overall_weight": [8, 9]}' in on
        assert "overall_weight = max(row_wt_max, col_wt_max)" in on
        assert on.rstrip().endswith(base.rstrip()[-80:])            # output format stays last


def test_critique_digest_subset_includes_weight_records_when_present():
    digest = {"best_F": 1.0, "weight_records": {"rows": [{"overall_weight": 8}]}}
    assert "weight_records" in prompts.researcher_critique_user(digest, [])
    assert "weight_records" not in prompts.researcher_critique_user({"best_F": 1.0}, [])


class _Capture:
    def __init__(self, reply):
        self.reply = reply
        self.systems, self.users = [], []

    def run_role(self, *, system, user, **_kw):
        self.systems.append(system)
        self.users.append(user)
        return self.reply


WORKER_REPLY = json.dumps({
    "spec": {"construction": "x"}, "notes": "",
    "generate_src": "def build(t):\n    return {}\n"})


def test_worker_uses_variant_only_when_flag_on():
    task = TaskUnit(kind="auto_refine", level="L1", parents=[wnode(10.0, 8)])
    on = _Capture(WORKER_REPLY)
    Worker(on, model="stub", weight_class_objective=True).generate(
        task, [], weight_view=VIEW)
    assert "[Weight-class objective]" in on.systems[0]
    assert "[WEIGHT_RECORDS]" in on.users[0]
    off = _Capture(WORKER_REPLY)
    Worker(off, model="stub").generate(task, [], weight_view=VIEW)
    assert off.systems[0] is prompts.WORKER_SYSTEM
    assert "[WEIGHT_RECORDS]" not in off.users[0]


def test_curator_and_council_use_variant_when_flag_on():
    cur = _Capture('```json\n{"ideas": [], "lessons": []}\n```')
    Curator(cur, model="stub", weight_class_objective=True).synthesize({}, {}, {})
    assert "[Weight-class objective]" in cur.systems[0]
    council = _Capture('```json\n{"proposals": []}\n```')
    ResearcherCouncil(council, model="stub", parallel=False,
                      weight_class_objective=True).run({})
    assert council.systems and all("[Weight-class objective]" in s
                                   for s in council.systems)


# --------------------------------------------------------------------------- #
# probe_score / main loop                                                      #
# --------------------------------------------------------------------------- #
def test_probe_score_reports_weight_standing():
    gm = GraphManager()
    add(gm, wnode(30.0, 10, d=24, seed=1), wnode(15.0, 10, d=16, seed=2))

    class _Eval:
        s = SimpleNamespace(credible_ratio=1.3)

        def run(self, node):
            return Evaluation(per_t=[row(4, 20.0, 10, d=18), row(6, 9.0, 8, d=24)],
                              F_family=20.0, champion_t=4)

    out = probe_score_impl(_Eval(), "def build(t): ...", gm=gm, weight_objective=True)
    ws = {x["overall_weight"]: x for x in out["weight_standing"]}
    assert ws[10]["ratio_to_record"] == round(20.0 / 30.0, 4)
    assert ws[10]["beats_record"] is False
    assert ws[10]["beats_record_d_lt_20"] is True                 # 20 > d<20 record 15
    assert ws[10]["draft_best_d_lt_20"]["t"] == 4
    assert ws[8]["record"] is None and ws[8]["beats_record"] is True
    assert "draft_best_d_lt_20" not in ws[8]
    assert "weight_standing" not in probe_score_impl(_Eval(), "def build(t): ...", gm=gm)


def test_search_run_weight_view_exemplars_and_job_passthrough():
    from bp_search.main_loop import SearchRun
    gm = GraphManager()
    parent, heavy, other = add(gm, wnode(10.0, 8, seed=0), wnode(30.0, 10, seed=1),
                               wnode(6.0, 6, seed=2))
    run = SearchRun.__new__(SearchRun)
    run.gm = gm
    run.family_registry = None
    run.scheduler = SimpleNamespace(rng=random.Random(0))
    run.worker = SimpleNamespace(allowed_tools=[])
    run.cfg = SimpleNamespace(worker_exemplars_k=1, worker_lineage_depth=0,
                              weight_class_objective=True)
    task = TaskUnit(kind="auto_refine", level="L1", parents=[parent])
    assert [e["id"] for e in run._worker_feedback(task)[3]] == [other.id]
    view = run._weight_view(task)
    assert view["parent_weight"] == 8 and view["parent_credible_F"] == 10.0
    assert {r["overall_weight"]: r["record"]["node_id"]
            for r in view["rows"] if r["record"]}[10] == heavy.id

    seen = {}

    def _generate(*_a, **kw):
        seen.update(kw)
        raise LLMError("stop")

    run.worker = SimpleNamespace(allowed_tools=[], generate=_generate)
    run.llm = SimpleNamespace(last_call_id=None)
    assert "stop" in run._job(task, [], [], [], [], [], [], weight_view=view).error
    assert seen["weight_view"] is view
    seen.clear()
    run._job(task, [], [], [], [], [], [])
    assert "weight_view" not in seen

    run.cfg.weight_class_objective = False
    assert run._weight_view(task) is None
    assert [e["id"] for e in run._worker_feedback(task)[3]] == [heavy.id]


@pytest.mark.parametrize("flag", [True, False])
def test_scheduler_flag_defaults_off(flag):
    sch = Scheduler(GraphManager(), rng_seed=0, weight_class_objective=flag)
    assert sch.weight_class_objective is flag
    assert Scheduler(GraphManager(), rng_seed=0).weight_class_objective is False
