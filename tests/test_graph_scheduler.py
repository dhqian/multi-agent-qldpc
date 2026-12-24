"""Behaviour tests for GraphManager (graph, archive, digest, contrastive pairs)
and Scheduler (selection, backpropagation)."""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from bp_search.config import SearchConfig, load_eval_config
from bp_search.graph_manager import GraphManager
from bp_search.llm import prompts
from bp_search.llm.curator import _parse_lessons
from bp_search.models import (CONF_CONFIRMED, CONF_LEANING,
                              LESSON_STATEMENT_MAX_CHARS, PRIOR_SEED_HELD,
                              Evaluation, Idea, Lesson, Node, TaskUnit,
                              positive_tier)
from bp_search.scheduler import Scheduler
from bp_search.spec import canon_family_tag, keep_semantic_tags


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
        "scaling_rule": {"n_window": [600, 1500]},
        "constraints": {"require_beyond_LP": True},
    }


def make_node(F, *, parents=(), level="L1", spec=None, task_kind="idea",
              idea_id=None, t=6, n=650, k=20):
    ev = Evaluation(
        per_t=[{"t": t, "n": n, "k": k, "k_over_n": k / n, "d_probe": 6,
                "G_gain": 1.1, "gamma_novelty": 0.9, "S_score": F,
                "row_wt_max": 8, "col_wt_max": 6,
                "overall_weight": 8,
                "coset_count_D": 20, "css_ok": True, "ldpc_ok": True,
                "degenerated_to_LP": False, "scored": True,
                "tanner_fingerprint": None}],
        F_family=F, champion_t=t, failure_reason=None)
    return Node(parent_ids=list(parents), mutation_level=level,
                task_kind=task_kind, idea_id=idea_id,
                spec=spec or make_spec(), evaluation=ev)


# --------------------------------------------------------------------------- #
# GraphManager                                                                 #
# --------------------------------------------------------------------------- #
def test_family_tag_comes_from_stable_final_spec_name():
    assert canon_family_tag("frobenius: C_7 rtimes C_3") == "family:frobenius"
    assert canon_family_tag("symmetric: S_5") == "family:S_n"
    assert canon_family_tag("PGL(2, q)") == "family:pgl"
    # The legacy format stays supported; a concrete A_4 must not be misfiled as
    # cyclic because Z_t appears later in the name.
    assert canon_family_tag("D_m (dihedral)") == "family:dihedral"
    assert canon_family_tag("A_4 x Z_t (non-abelian)") == "family:alternating"
    assert canon_family_tag("custom non-abelian host") != "family:abelian"


def test_idea_structure_tags_are_not_copied_into_node_facts():
    tags = ["family:dicyclic", "K:trivial", "beyond_LP",
            "shape:A3x4_B3x4", "stab:single_K", "greenfield", "folding"]
    assert keep_semantic_tags(tags) == ["greenfield", "folding"]


def test_champion_inspect_overrides_idea_and_repair_probe_tags(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path))
    node = make_node(0.4, spec=make_spec(family="abelian: Z_12 x Z_t"))
    node.tags = ["family:dicyclic", "non_normal_K", "beyond_LP",
                 "shape:A9x9_B9x9", "folding"]
    node.evaluation.per_t[0]["inspect_summary"] = {
        "t": node.evaluation.champion_t,
        "abelian": True,
        "normal_flags": {"K": True},
        "stab_sizes": {"K": 2},
        "all_K_trivial": False,
        "degenerate_LP": True,
    }

    # Repair passes the opposite result from a different probe t; the champion_t
    # row must take precedence.
    gm.write_evaluated(node, inspect_info={
        "normal_flags": {"K": False},
        "all_K_trivial": False,
        "degenerate_LP": False,
    })

    assert "family:abelian" in node.tags
    assert "normal_K" in node.tags and "degenerate_LP" in node.tags
    assert "folding" in node.tags
    assert not ({"family:dicyclic", "non_normal_K", "beyond_LP",
                 "shape:A9x9_B9x9"} & set(node.tags))


def test_write_and_elites_and_dedup(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path))
    a = make_node(0.30, spec=make_spec(terms_seed=1))
    gm.write_evaluated(a, inspect_info={"normal_flags": {"K": False},
                                        "degenerate_LP": False,
                                        "all_K_trivial": False})
    assert "non_normal_K" in a.tags and "beyond_LP" in a.tags
    assert gm.best_F == pytest.approx(0.30)
    assert len(gm.elites) == 1
    assert gm.has_duplicate_spec(a.spec) == a.id
    assert gm.has_duplicate_spec(make_spec(terms_seed=99)) is None

    # A better candidate in the same niche replaces the elite
    b = make_node(0.5, spec=make_spec(terms_seed=2))
    gm.write_evaluated(b, inspect_info={"normal_flags": {"K": False},
                                        "degenerate_LP": False})
    assert len(gm.elites) == 1
    (nid, F), = gm.elites.values()
    assert nid == b.id and F == pytest.approx(0.5)

    # resume
    gm2 = GraphManager(run_dir=str(tmp_path))
    assert gm2.load() == 2
    assert gm2.best_F == pytest.approx(0.5)
    assert len(gm2.elites) == 1


def test_niche_key_weight_bins():
    """The 4th niche dimension is weight_bin (<6/6/7/8/9/10, 99 for >10, 0 if
    missing). n is not part of the niche: the champion always sits at the top of
    the n window, so an n bin would not separate anything."""
    gm = GraphManager()

    def key_for(w, n=650, k=20):
        node = make_node(0.3, n=n, k=k)
        node.evaluation.per_t[0]["row_wt_max"] = w
        node.evaluation.per_t[0]["col_wt_max"] = w
        node.evaluation.per_t[0]["overall_weight"] = w
        node.tags = ["family:test", "K:trivial"]
        return gm.niche_key(node)

    assert key_for(5)[3] == 5
    assert key_for(6)[3] == 6
    assert key_for(7)[3] == 7
    assert key_for(8)[3] == 8
    assert key_for(9)[3] == 9
    assert key_for(10)[3] == 10
    assert key_for(12)[3] == 99
    assert key_for(None)[3] == 0
    # Same weight, same rate bin, different n -> same niche (n is not in the key)
    assert key_for(8, n=250, k=6) == key_for(8, n=950, k=22)

    # Legacy rows recover the weight only from their structural data, never
    # from the incorrect legacy fields.
    legacy = make_node(0.3)
    legacy.evaluation.per_t[0].pop("overall_weight")
    legacy.evaluation.per_t[0]["stab_weight"] = 6
    legacy.evaluation.per_t[0]["col_wt_max"] = 3
    legacy.evaluation.per_t[0]["structural"] = {
        "row_wt": [6, 6], "col_deg": [8, 9]}
    legacy.tags = ["family:test", "K:trivial"]
    assert gm.niche_key(legacy)[3] == 9


def test_rejected_and_digest(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path))
    good = make_node(0.4)
    gm.write_evaluated(good, inspect_info={"normal_flags": {"K": False},
                                           "degenerate_LP": False})
    bad = Node(spec=make_spec(family="Z_t (cyclic)"))
    gm.write_rejected(bad, "degenerate_LP", notes=["H is abelian"])
    assert gm.evaluated_count == 2

    lesson = Lesson(statement="non-normal K is better", status="hypothesis",
                    tags=["non_normal_K"])
    gm.write_lessons([lesson])

    digest = gm.build_digest(light=True, tag_stats={}, queue=[])
    assert "map_archive" not in digest
    assert digest["evaluated_count"] == 2
    assert digest["top_candidates"][0]["id"] == good.id
    assert "degenerate_LP" in digest["recent_failures"]
    assert digest["lessons"]["hypothesis"][0]["statement"] == "non-normal K is better"
    full = gm.build_digest(light=False)
    assert "map_elites" not in full
    assert len(full["map_archive"]["representatives"]) == 1
    assert full["map_archive"]["summary"]["total_niches"] == 1


def test_map_prompt_view_is_bounded_but_summary_covers_full_archive():
    gm = GraphManager()
    for index in range(90):
        weight = 4 + index % 7
        node = make_node(1.0 + index / 100, n=200 + index, k=10 + index % 25,
                         spec=make_spec(shape=(1 + index % 5, 1 + index % 5),
                                        terms_seed=index))
        row = node.evaluation.per_t[0]
        row["overall_weight"] = weight
        row["row_wt_max"] = weight
        row["col_wt_max"] = weight
        node.family_id = f"family-{index:03d}"
        node.tags = [f"family:{node.family_id}",
                     "K:trivial" if index % 2 else "non_normal_K",
                     f"shape:A{1 + index % 5}x1_B1x{1 + index % 5}"]
        gm.nodes[node.id] = node
        gm.eval_order.append(node.id)
        gm.evaluated_count += 1
        gm.elites[gm.niche_key(node) + (index,)] = (node.id, gm.credible_F(node))

    view = gm.build_map_prompt_view(since_count=85, cap=80)
    reps = view["representatives"]
    summary = view["summary"]
    assert len(reps) == 80
    assert summary["total_niches"] == 90
    assert summary["unique_families"] == 90
    assert len(view["family_frontier"]["rows"]) == 90
    assert {row["overall_weight"] for row in reps} == set(range(4, 11))
    assert set(gm.eval_order[85:]) <= {row["node_id"] for row in reps}

    delayed = gm.build_map_prompt_view(since_count=0, cap=20)
    assert len(delayed["representatives"]) == 90
    assert delayed["summary"]["new_elites_shown"] == 90


def test_parse_lessons_rejects_overlong_new_claim_without_truncation():
    too_long = "x" * (LESSON_STATEMENT_MAX_CHARS + 1)
    assert _parse_lessons([{"id": "new:long", "statement": too_long}], {}) == []

    frozen = Lesson(id="lesson-frozen", statement="canonical",
                    evidence=["node-a"])
    updates = _parse_lessons([{
        "id": frozen.id, "statement": too_long,
        "counter_evidence": ["node-b"],
    }], {frozen.id: frozen})
    assert updates == [frozen]
    assert frozen.statement == "canonical"
    assert frozen.counter_evidence == ["node-b"]


def test_contrastive_pairs_single_axis_ranks_first():
    gm = GraphManager()
    p = make_node(0.20, spec=make_spec(terms_seed=0))
    gm.write_evaluated(p)
    # Single-axis mutation (local_terms only) with a large score change -> most informative
    c1 = make_node(0.60, parents=[p.id], level="L1",
                   spec=make_spec(terms_seed=5))
    gm.write_evaluated(c1)
    # Two-axis mutation (shape + local terms), same change -> half as informative
    c2 = make_node(0.60, parents=[p.id], level="L2",
                   spec=make_spec(shape=(3, 3), terms_seed=9))
    gm.write_evaluated(c2)
    pairs = gm.top_contrastive_pairs(M=5)
    assert pairs[0]["child"]["id"] == c1.id
    assert pairs[0]["changed_axes"] == ["L1"]
    assert abs(pairs[0]["delta_F"] - 0.4) < 1e-9


def test_match_parents_filters():
    gm = GraphManager()
    a = make_node(0.4, spec=make_spec(family="D_m (dihedral)"))
    b = make_node(0.2, spec=make_spec(family="S_N (symmetric)"))
    gm.write_evaluated(a, inspect_info={"normal_flags": {"K": False},
                                        "degenerate_LP": False})
    gm.write_evaluated(b, inspect_info={"normal_flags": {"K": False},
                                        "degenerate_LP": False})
    got = gm.match_parents({"group_family": "dihedral"}, k=2)
    assert [n.id for n in got] == [a.id]
    got = gm.match_parents({"score_range": ">0.3"}, k=5)
    assert [n.id for n in got] == [a.id]
    got = gm.match_parents({"tags": ["family:S_n"]}, k=5)
    assert [n.id for n in got] == [b.id]


# --------------------------------------------------------------------------- #
# Scheduler                                                                    #
# --------------------------------------------------------------------------- #
def seeded(tmp_path=None):
    gm = GraphManager(run_dir=str(tmp_path) if tmp_path else None)
    root = make_node(0.3, task_kind="seed", level="L4")
    gm.write_evaluated(root, inspect_info={"normal_flags": {"K": False},
                                           "degenerate_LP": False})
    sch = Scheduler(gm, rng_seed=7,
                    run_dir=str(tmp_path) if tmp_path else None)
    sch.backprop(root)
    return gm, sch, root


def test_select_auto_refine_and_counts():
    gm, sch, root = seeded()
    task = sch.select()
    assert task is not None and task.kind == "auto_refine"
    assert task.level in ("L1", "L2", "L3", "L4")     # auto_refine draws all 4 levels by annealed proportions
    assert task.parents[0].id == root.id
    assert sch.lineage[root.id]["N"] == 1        # selection increments N


def test_select_prefers_high_priority_idea():
    gm, sch, root = seeded()
    idea = Idea(title="try a non-normal K", level="L3", priority=5.0,
                target_parent_filter={"group_family": "dihedral"})
    sch.enqueue([idea])
    task = sch.select()
    assert task.kind == "idea" and task.idea.id == idea.id
    assert idea.status == "running"


def test_multi_parent_idea_requires_n_such():
    gm, sch, root = seeded()
    idea = Idea(title="merge two branches", level="L3", priority=5.0,
                target_parent_filter={"n_such": 2})
    sch.enqueue([idea])
    task = sch.select()                          # only one parent available
    assert task.kind == "auto_refine"
    assert idea.match_misses == 1

    other = make_node(0.25, spec=make_spec(terms_seed=3))
    gm.write_evaluated(other, inspect_info={"normal_flags": {"K": False},
                                            "degenerate_LP": False})
    task2 = sch.select()
    assert task2.kind == "idea" and len(task2.parents) == 2


def test_backprop_updates_four_dimensions():
    gm, sch, root = seeded()
    idea = Idea(title="v", level="L3", priority=1.0, lesson_id="lesson-x")
    gm.write_lessons([Lesson(id="lesson-x", statement="s",
                             status="hypothesis")])
    sch.enqueue([idea])
    child = make_node(0.7, parents=[root.id], level="L3",
                      spec=make_spec(terms_seed=8), idea_id=idea.id)
    gm.write_evaluated(child, inspect_info={"normal_flags": {"K": False},
                                            "degenerate_LP": False})
    sch.backprop(child)
    assert sch.lineage[root.id]["best_desc_F"] == pytest.approx(0.7)
    assert sch.level_stats["L3"]["n"] == 1
    assert sch.level_stats["L3"]["best_F"] == pytest.approx(0.7)
    assert idea.status == "done"
    # Lesson evidence is NOT appended mechanically (whether an outcome supports
    # a lesson is a semantic judgement settled by the Curator), so credibility is
    # not raised silently in the background.
    assert gm.lessons["lesson-x"].evidence == []
    assert gm.lessons["lesson-x"].confidence == pytest.approx(0.5)
    assert sch.tag_stats["non_normal_K"]["best_F"] == pytest.approx(0.7)


def test_validation_settlement_is_three_state_and_moves_evidence_atomically():
    gm, sch, root = seeded()
    lesson = Lesson(id="lesson-v", statement="this axis matters")
    gm.write_lessons([lesson])
    idea = Idea(id="idea-v", title="ablation", level="L1", lesson_id=lesson.id,
                status="done")
    child = make_node(0.1, parents=[root.id], level="L1",
                      spec=make_spec(terms_seed=91), idea_id=idea.id)
    gm.write_evaluated(child, inspect_info={"normal_flags": {"K": False},
                                            "degenerate_LP": False})
    idea.outcome = {"node_id": child.id, "credible_F": 0.1, "seq": 1}
    sch.ideas[idea.id] = idea

    assert [p["idea_id"] for p in sch.pending_validations()] == [idea.id]
    assert sch.record_settlement({"idea_id": idea.id, "lesson_id": lesson.id,
                                  "verdict": "support", "reason": "ablation made it worse"})
    assert child.id in lesson.evidence and child.id not in lesson.counter_evidence
    assert sch.pending_validations() == []
    assert not sch.record_settlement({"idea_id": idea.id, "lesson_id": lesson.id,
                                      "verdict": "counter"})  # idempotent: a settled idea is not rewritten

    # When an outcome is re-judged, the single entry point moves the evidence
    # instead of keeping it on both sides.
    idea.settlement = None
    assert sch.record_settlement({"idea_id": idea.id, "lesson_id": lesson.id,
                                  "verdict": "counter", "reason": "second look"})
    assert child.id not in lesson.evidence and child.id in lesson.counter_evidence


def test_exact_rebuild_refreshes_lineage_level_and_idea_outcome():
    gm, sch, root = seeded()
    idea = Idea(title="refresh after exact", level="L3")
    sch.ideas[idea.id] = idea
    child = make_node(0.7, parents=[root.id], level="L3",
                      spec=make_spec(terms_seed=18), idea_id=idea.id)
    gm.write_evaluated(child, inspect_info={"normal_flags": {"K": False},
                                            "degenerate_LP": False})
    sch.backprop(child)
    assert idea.outcome["beat_parent"] is True
    assert sch.lineage[root.id]["best_desc_F"] == pytest.approx(0.7)

    # The exact distance tightens the d=6 upper bound to 1; the child drops from
    # 0.7 to about 0.034, below root=0.3.
    assert gm.apply_verified_distance(child.id, child.evaluation.champion_t, 1)
    sch.rebuild_score_stats(persist=False)
    child_cf = gm.credible_F(child)
    assert idea.outcome["credible_F"] == pytest.approx(round(child_cf, 6))
    assert idea.outcome["raw_F"] == pytest.approx(round(child.F, 6))
    assert idea.outcome["beat_parent"] is False
    assert sch.lineage[root.id]["best_desc_F"] == pytest.approx(gm.credible_F(root))
    assert sch.level_stats["L3"]["best_F"] == pytest.approx(child_cf)


def test_validation_budget_guard():
    gm, sch, root = seeded()
    gm.write_lessons([Lesson(id="lesson-z", statement="to be validated")])
    sch.validation_budget = 0.10
    sch.dispatched_total = 100
    sch.dispatched_validation = 10               # already at 10%
    v = Idea(title="validate", level="L1", priority=9.9, lesson_id="lesson-z")
    sch.enqueue([v])
    task = sch.select()
    assert task.kind == "auto_refine"            # the validation idea is held back by the budget guard
    assert v.status == "queued"


def test_scheduler_rejects_invalid_validation_foreign_key():
    _gm, sch, _root = seeded()
    bad = Idea(title="bad reference", lesson_id="lesson-does-not-exist")
    rejected = sch.enqueue([bad])
    assert rejected == [bad]
    assert bad.id not in sch.ideas and bad not in sch.queue


def test_enqueue_requeues_known_idea_after_worker_failure():
    """Failure path of _collect: an idea reset to queued and enqueued again must
    really return to the queue; otherwise a single worker rate limit or crash
    would lose the idea for the rest of the run."""
    _gm, sch, _root = seeded()
    idea = Idea(title="retry", level="L1", priority=0.9)
    sch.enqueue([idea])
    task = sch.select()
    assert task is not None and task.idea is idea
    assert idea.status == "running" and idea not in sch.queue

    idea.status = "queued"                  # failure path of main_loop._collect
    idea.match_misses += 1
    sch.enqueue([idea])
    assert idea in sch.queue                # a known id can be re-queued
    task2 = sch.select()
    assert task2 is not None and task2.idea is idea

    # Ideas that are done or dropped must not be queued again
    idea.status = "done"
    sch.enqueue([idea])
    assert idea not in sch.queue


def test_scheduler_persist_and_load(tmp_path):
    gm, sch, root = seeded(tmp_path)
    idea = Idea(title="x", level="L2", priority=2.0)
    sch.enqueue([idea])
    task = sch.select()
    assert task is not None

    gm2 = GraphManager(run_dir=str(tmp_path))
    gm2.load()
    sch2 = Scheduler(gm2, rng_seed=7, run_dir=str(tmp_path))
    assert sch2.load()
    assert sch2.N_total == sch.N_total
    # a running idea is restored as queued
    if task.idea:
        assert sch2.ideas[task.idea.id].status == "queued"


# --------------------------------------------------------------------------- #
# Distance escalation, scheduler normalisation and credible capping            #
# (keeps one inflated score from monopolising compute)                         #
# --------------------------------------------------------------------------- #
def _incredible_node(F, d, n, k=45, G=202.8):
    """Build a fully scored evaluation row whose d/sqrt(n) is not credible (S_score=F, d_probe=d)."""
    ev = Evaluation(
        per_t=[{"t": 5, "n": n, "k": k, "k_over_n": k / n, "d_probe": d,
                "G_gain": G, "gamma_novelty": 1.0, "S_score": F, "S_raw": F,
                "row_wt_max": 9, "col_wt_max": 5,
                "overall_weight": 9,
                "coset_count_D": 20, "css_ok": True, "ldpc_ok": True,
                "degenerated_to_LP": True, "scored": True,
                "d_source": "qdistevol_upper"}],
        F_family=F, champion_t=5, failure_reason=None)
    return Node(spec=make_spec(), evaluation=ev)


def test_credible_F_caps_incredible_distance(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path), credible_ratio=1.3)
    # d=130, n=820 -> d/sqrt(n)~4.5, far above 1.3, not credible: d^2 -> cap^2 caps it hard
    bad = _incredible_node(188101.0, 130, 820)
    gm.write_evaluated(bad, inspect_info={})
    assert gm.credible_F(bad) < 0.2 * bad.F          # pushed below 1/5 at least
    # d=16, n=820 -> d/sqrt(n)~0.56, credible: credible_F == raw F
    ok = _incredible_node(2849.0, 16, 820)
    gm.write_evaluated(ok, inspect_info={})
    assert gm.credible_F(ok) == pytest.approx(ok.F)


def test_all_qdist_sources_use_the_same_credible_ratio(tmp_path):
    """A larger budget only tightens the upper bound; no provenance earns a wider credible cap."""
    gm = GraphManager(run_dir=str(tmp_path), credible_ratio=1.3)
    for source in ("qdistevol_upper", "qdistevol_upper_escalated",
                   "qdistevol_upper_1m_partial", "qdistevol_upper_1m"):
        node = _incredible_node((45 / 390) * 44 * 44, 44, 390, k=45)
        node.evaluation.per_t[0]["d_source"] = source
        gm.write_evaluated(node, inspect_info={})
        assert gm.credible_F(node) == pytest.approx(1.69 * 45)


def test_credible_champion_drives_family_score_and_niche():
    """An inflated large-d row with the top raw score must not decide the champion or the rate/weight niche."""
    gm = GraphManager(credible_ratio=1.3)
    raw_high = {
        "t": 10, "n": 400, "k": 30, "k_over_n": 0.075,
        "d_probe": 40, "G_gain": 1.0, "S_raw": 120.0, "S_score": 120.0,
        "d_source": "qdistevol_upper", "row_wt_max": 8, "col_wt_max": 8,
        "overall_weight": 8, "scored": True,
    }
    credible_high = {
        "t": 4, "n": 200, "k": 24, "k_over_n": 0.12,
        "d_probe": 18, "G_gain": 2.0, "S_raw": 77.76, "S_score": 77.76,
        "d_source": "qdistevol_upper", "row_wt_max": 7, "col_wt_max": 7,
        "overall_weight": 7, "scored": True,
    }
    node = Node(
        spec=make_spec(),
        evaluation=Evaluation(per_t=[raw_high, credible_high],
                              F_family=120.0, champion_t=10),
    )
    gm.write_evaluated(node, inspect_info={})

    assert node.evaluation.champion_t == 4
    assert node.F == pytest.approx(77.76)
    assert gm.credible_F(node) == pytest.approx(77.76)
    niche = gm.niche_key(node)
    assert niche[2] == pytest.approx(0.10) and niche[3] == 7


def test_match_parents_node_id_and_filter_validation(tmp_path):
    """node_id selects a parent by name; unknown filter keys are rejected at
    enqueue; dropped ideas carry a diagnosis of why they were dropped."""
    gm = GraphManager(run_dir=str(tmp_path))
    a = make_node(0.5, spec=make_spec(terms_seed=1))
    b = make_node(0.9, spec=make_spec(terms_seed=2))
    gm.write_evaluated(a, inspect_info={})
    gm.write_evaluated(b, inspect_info={})
    # node_id is an exact match
    hit = gm.match_parents({"node_id": a.id}, k=1)
    assert [n.id for n in hit] == [a.id]
    # Unknown key: enqueue rejects it immediately and sets drop_reason
    sch = Scheduler(gm, rng_seed=1, run_dir=str(tmp_path))
    bad = Idea(title="bad", target_parent_filter={"nodeid": a.id})
    rejected = sch.enqueue([bad])
    assert rejected == [bad] and "unsupported filter keys" in bad.drop_reason
    assert bad.id not in sch.ideas
    # A filter that never matches is dropped after the patience runs out, with a
    # per-condition diagnosis that also reaches the ideas_history row
    lost = Idea(title="lost", target_parent_filter={
        "tags": ["no_such_tag"], "score_range": ">0.1"})
    sch2 = Scheduler(gm, rng_seed=1, idea_match_patience=1,
                     run_dir=str(tmp_path))
    sch2.enqueue([lost])
    for _ in range(4):
        task = sch2.select()            # one miss per round; auto_refine once past the patience
        if task:                        # dispatch bookkeeping prevents re-selection
            pass
    assert lost.status == "dropped"
    assert "no_such_tag" in lost.drop_reason and "-> 0" in lost.drop_reason
    from bp_search.graph_manager import _idea_row
    row = _idea_row(lost)
    assert "no_such_tag" in row["result"]


def test_scheduler_normalize_tames_incredible(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path), credible_ratio=1.3)
    big = _incredible_node(188101.0, 130, 820)       # inflated champion
    gm.write_evaluated(big, inspect_info={})
    small = make_node(100.0)                          # honest low-score candidate (d=6, n=650 is credible)
    gm.write_evaluated(small, inspect_info={})

    sch = Scheduler(gm, sched_normalize_F=True, rng_seed=0, run_dir=str(tmp_path))
    sch.backprop(big)
    sch.backprop(small)
    # The normalisation scale uses the credible capped value, not 188101
    assert sch._sched_max < 0.2 * 188101.0
    e_big = sch._norm(sch._node_F(big))
    e_small = sch._norm(sch._node_F(small))
    assert 0 < e_small <= e_big <= 1.0 + 1e-9
    # After normalisation the inflated score no longer dwarfs the small one linearly (raw ratio >100x)
    assert e_big / max(e_small, 1e-9) < 3.0

    # Passing false (legacy configurations) no longer switches back to raw F;
    # the quality source and the log1p transform stay the same.
    sch_legacy = Scheduler(gm, sched_normalize_F=False, rng_seed=0)
    sch_legacy.backprop(big)
    sch_legacy.backprop(small)
    assert sch_legacy._node_F(big) == pytest.approx(gm.credible_F(big))
    assert sch_legacy._node_F(big) < 0.2 * big.F
    r = (sch_legacy._norm(sch_legacy._node_F(big)) /
         max(sch_legacy._norm(sch_legacy._node_F(small)), 1e-9))
    assert r < 3.0


def test_sched_max_persists(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path), credible_ratio=1.3)
    node = make_node(500.0)
    gm.write_evaluated(node, inspect_info={})
    sch = Scheduler(gm, sched_normalize_F=True, rng_seed=0, run_dir=str(tmp_path))
    sch.backprop(node)
    assert sch._sched_max == pytest.approx(500.0)
    sch2 = Scheduler(gm, sched_normalize_F=True, rng_seed=0, run_dir=str(tmp_path))
    assert sch2.load()
    assert sch2._sched_max == pytest.approx(500.0)


def test_contrastive_pairs_use_credible_not_raw_delta():
    gm = GraphManager(credible_ratio=1.3)
    parent = make_node(100.0, spec=make_spec(terms_seed=1))
    gm.write_evaluated(parent, inspect_info={})
    # Raw 100 -> 1000 looks like a big gain; after credible capping child < 100,
    # so the pair must count as a decrease.
    child = _incredible_node(1000.0, d=130, n=820)
    child.parent_ids = [parent.id]
    child.mutation_level = "L1"
    child.spec = make_spec(terms_seed=9)
    gm.write_evaluated(child, inspect_info={})

    pair = gm.top_contrastive_pairs(M=1)[0]
    expected = gm.credible_F(child) - gm.credible_F(parent)
    assert pair["delta_F"] == pytest.approx(expected)
    assert pair["delta_credible_F"] == pytest.approx(expected)
    assert pair["delta_F"] < 0 < pair["raw_delta_F"]


def test_idea_outcome_legacy_F_is_credible_and_raw_is_explicit():
    gm = GraphManager(credible_ratio=1.3)
    idea = Idea(title="credible-score ledger", level="L1")
    sch = Scheduler(gm, rng_seed=0)
    sch.ideas[idea.id] = idea
    node = _incredible_node(1000.0, d=130, n=820)
    node.idea_id = idea.id
    gm.write_evaluated(node, inspect_info={})
    sch.backprop(node)

    credible = round(gm.credible_F(node), 6)
    assert credible < round(node.F, 6)
    assert idea.outcome["F"] == pytest.approx(credible)
    assert idea.outcome["credible_F"] == pytest.approx(credible)
    assert idea.outcome["raw_F"] == pytest.approx(round(node.F, 6))


def test_auto_level_cold_endpoint_is_50_30_8_12():
    gm = GraphManager()
    sch = Scheduler(gm, anneal=True, anneal_horizon=100, rng_seed=0)
    gm.evaluated_count = 100
    weights = [sch._geom(h, c)
               for h, c in zip(sch.auto_level_hot, sch.auto_level_cold)]
    total = sum(weights)
    probs = tuple(w / total for w in weights)
    assert probs == pytest.approx((0.50, 0.30, 0.08, 0.12))


def test_checked_in_config_and_lesson_prompts_use_new_quality_policy():
    cfg = SearchConfig.from_toml(
        str(Path(__file__).resolve().parents[1] / "configs" / "discovery.toml"))
    assert cfg.auto_level_cold == pytest.approx((0.50, 0.30, 0.08, 0.12))
    assert cfg.auto_parent_weights == (6, 7, 8, 9, 10)
    assert cfg.auto_weight_floor_eps == pytest.approx(0.3)
    assert cfg.escalation_qdistevol_iters == 100_000
    eval_cfg = load_eval_config(
        str(Path(__file__).resolve().parents[1] / "config.toml"))
    assert eval_cfg.cd_qdistevol_iters == 10_000
    for system_prompt in (prompts.CURATOR_SUMMARIZE_SYSTEM,
                          prompts.CURATOR_SYNTHESIZE_SYSTEM):
        assert "Quality judgments use credible_F exclusively" in system_prompt
        # Two hard rules for lessons, injected into both summarize and synthesize:
        # probe numbers are not archive facts, and no unverified universal claims
        # (self-falsification query via archive_scan).
        assert "[EVIDENCE DISCIPLINE" in system_prompt
        assert "archive_scan" in system_prompt
        assert "raw_F / raw_delta_F exist only to audit" in system_prompt
        assert "not the complete internal eligible pool" in system_prompt
        assert f"{LESSON_STATEMENT_MAX_CHARS}" in system_prompt
    assert "[Bounded MAP prompt view]" not in prompts.CURATOR_SUMMARIZE_SYSTEM
    assert "[Bounded MAP prompt view]" in prompts.CURATOR_SYNTHESIZE_SYSTEM
    for system_prompt in prompts.RESEARCHER_SYSTEMS.values():
        assert "[Bounded MAP prompt view]" in system_prompt
        assert "not the complete internal eligible pool" in system_prompt


# --------------------------------------------------------------------------- #
# Greenfield: open a new group family (dispatch without a parent, breaking the #
# chicken-and-egg deadlock)                                                    #
# --------------------------------------------------------------------------- #
def test_greenfield_idea_dispatches_without_parent():
    gm, sch, root = seeded()   # the graph only has the dihedral root
    # A group family absent from the graph: without greenfield, match_parents
    # finds nothing and the idea would be skipped.
    idea = Idea(title="open an A_4 host", level="L4", priority=5.0, greenfield=True,
                target_parent_filter={"group_family": "alternating"},
                tags=["family:alternating", "beyond_LP"])
    sch.enqueue([idea])
    task = sch.select()
    assert task.kind == "idea" and task.idea.id == idea.id
    assert task.parents == []                    # dispatched without a parent
    assert idea.status == "running"
    assert idea.match_misses == 0                # never went through matching, so no misses


def test_nongreenfield_unmatched_idea_is_skipped():
    """Control: the same unmatched idea without greenfield falls back to
    auto_refine, showing that greenfield is what unlocks dispatch."""
    gm, sch, root = seeded()
    idea = Idea(title="A_4 without greenfield", level="L4", priority=5.0,
                greenfield=False, target_parent_filter={"group_family": "alternating"})
    sch.enqueue([idea])
    task = sch.select()
    assert task.kind == "auto_refine"            # no match -> fall back to auto_refine
    assert idea.match_misses == 1


def test_idea_greenfield_roundtrip():
    idea = Idea(title="gf", level="L4", greenfield=True)
    assert Idea.from_dict(idea.to_dict()).greenfield is True
    # parsed from the raw LLM dict; defaults to False
    assert Idea.from_dict({"title": "x", "greenfield": True}).greenfield is True
    assert Idea.from_dict({"title": "x"}).greenfield is False


# --------------------------------------------------------------------------- #
# Coverage-weighted parent sampling across niches; mechanical exploration floor #
# --------------------------------------------------------------------------- #
def _seed_elites(gm, entries):
    """Populate gm.elites and gm.nodes directly from entries=[(family, cf), ...].

    Each entry becomes a real node in gm.nodes plus its own niche in gm.elites
    (entries of one family share niche[0]; increasing rate_bin avoids
    collisions) mapping to (node_id, cf). Returns [(node, family, cf), ...]."""
    gm.elites = {}
    out = []
    for i, (family, cf) in enumerate(entries):
        node = make_node(cf, spec=make_spec(family=family, terms_seed=i))
        node.status = "evaluated"
        gm.nodes[node.id] = node
        niche = (family, "K:trivial", round(0.10 + 0.001 * i, 4), 8)
        gm.elites[niche] = (node.id, cf)
        out.append((node, family, cf))
    return out


def test_auto_parents_every_elite_nonzero_weight():
    gm = GraphManager()
    ents = _seed_elites(gm, [("D_m", 10.0), ("D_m", 1.0), ("D_m", 0.001)])
    sch = Scheduler(gm, rng_seed=1)
    # Recompute the _sample_auto_parents weights (one family, sparsity=0): all
    # are >0, so low scores are not starved.
    temp = sch._cur_tau()
    norms = [sch._norm(cf) for (_n, _f, cf) in ents]
    m = max(norms)
    w = [math.exp((x - m) / temp) for x in norms]
    assert min(w) > 0.0
    # With k = number of elites, sampling without replacement returns all 3
    got = sch._sample_auto_parents(3)
    assert {n.id for n in got} == {n.id for (n, _f, _c) in ents}


def test_auto_parents_sparsity_upweights_singleton_family():
    gm = GraphManager()
    # Three in family A, one in family B, all cf=5.0 (isolates the sparsity
    # effect); the sparse family B should be up-weighted.
    ents = _seed_elites(gm, [("A", 5.0), ("A", 5.0), ("A", 5.0), ("B", 5.0)])
    b_id = ents[3][0].id
    sch = Scheduler(gm, rng_seed=3)          # cov_bonus defaults to 0.5
    picks = [sch._sample_auto_parents(1)[0].id for _ in range(1200)]
    b_share = picks.count(b_id) / len(picks)
    # Family and rate sparsity are averaged; no rate is rare here, but the share
    # should still exceed the uniform 0.25.
    assert b_share > 0.26


def test_auto_parents_rate_sparsity_is_used_within_weight():
    gm = GraphManager()
    ents = _seed_elites(gm, [("A", 5.0), ("B", 5.0),
                             ("C", 5.0), ("D", 5.0)])
    gm.elites = {}
    for i, (node, family, cf) in enumerate(ents):
        rate_bin = 0.10 if i < 3 else 0.20
        gm.elites[(family, "K:trivial", rate_bin, 8)] = (node.id, cf)
    rare_id = ents[-1][0].id
    sch = Scheduler(gm, rng_seed=13)
    picks = [sch._sample_auto_parents(1)[0].id for _ in range(1200)]
    assert picks.count(rare_id) / len(picks) > 0.26


def test_auto_parents_round_robin_weights_and_excludes_below_six():
    gm = GraphManager()
    node_weight = {}
    for i, weight in enumerate((5, 6, 7, 8)):
        node = make_node(5.0, spec=make_spec(terms_seed=100 + i))
        node.status = "evaluated"
        node.evaluation.per_t[0]["overall_weight"] = weight
        gm.nodes[node.id] = node
        gm.elites[(f"F{weight}", "K:trivial", 0.10, weight)] = (node.id, 5.0)
        node_weight[node.id] = weight

    sch = Scheduler(gm, rng_seed=2, auto_parent_weights=(6, 7, 8))
    picked_weights = [
        node_weight[sch._sample_auto_parents(1)[0].id] for _ in range(4)
    ]
    assert picked_weights == [6, 7, 8, 6]
    assert 5 not in picked_weights


def test_auto_parents_randomize_tied_leaders_within_niche():
    """The archive keeps one node per niche, but every node tied for the niche's top score can become a parent."""
    gm = GraphManager()
    first = make_node(5.0, spec=make_spec(terms_seed=201))
    second = make_node(5.0, spec=make_spec(terms_seed=202))
    gm.write_evaluated(first, inspect_info=_INFO)
    gm.write_evaluated(second, inspect_info=_INFO)
    assert len(gm.elites) == 1
    assert next(iter(gm.elites.values()))[0] == first.id  # the archive still keeps the first arrival

    sch = Scheduler(gm, rng_seed=17)
    picks = {sch._sample_auto_parents(1)[0].id for _ in range(200)}
    assert picks == {first.id, second.id}


def test_tied_parent_choice_uses_freshness():
    gm = GraphManager()
    stale = make_node(5.0, spec=make_spec(terms_seed=203))
    fresh = make_node(5.0, spec=make_spec(terms_seed=204))
    gm.write_evaluated(stale, inspect_info=_INFO)
    gm.write_evaluated(fresh, inspect_info=_INFO)
    sch = Scheduler(gm, rng_seed=19)
    sch.lineage[stale.id] = {"N": 24, "best_desc_F": 5.0, "barren": 0}

    picks = [sch._sample_auto_parents(1)[0].id for _ in range(600)]
    assert picks.count(fresh.id) > 3 * picks.count(stale.id)


def test_many_ties_do_not_multiply_niche_probability():
    """Ten tied nodes still count as one niche slot and must not outweigh a niche
    of equal quality that has a single node."""
    gm = GraphManager()
    family_a_ids = set()
    for i in range(10):
        node = make_node(
            5.0, spec=make_spec(family="D_m (dihedral)",
                                terms_seed=220 + i))
        gm.write_evaluated(node, inspect_info=_INFO)
        family_a_ids.add(node.id)
    family_b = make_node(
        5.0, spec=make_spec(family="S_N (symmetric)", terms_seed=240))
    gm.write_evaluated(family_b, inspect_info=_INFO)
    assert len(gm.elites) == 2

    sch = Scheduler(gm, rng_seed=23, auto_parent_cov_bonus=0.0)
    picks = [sch._sample_auto_parents(1)[0].id for _ in range(2000)]
    family_a_share = sum(node_id in family_a_ids for node_id in picks) / len(picks)
    assert 0.44 < family_a_share < 0.56


def test_auto_parents_hot_flatter_than_cold():
    gm = GraphManager()
    ents = _seed_elites(gm, [("A", 2.0), ("A", 1.0)])   # same family, isolates the temperature
    sch = Scheduler(gm, rng_seed=1, anneal=True,
                    softmax_tau_start=0.6, softmax_tau=0.3, anneal_horizon=100)

    def dom_ratio():
        temp = sch._cur_tau()
        norms = [sch._norm(cf) for (_n, _f, cf) in ents]
        m = max(norms)
        w = [math.exp((x - m) / temp) for x in norms]
        return max(w) / min(w)

    gm.evaluated_count = 0        # progress 0 -> hot (tau~0.6)
    r_hot = dom_ratio()
    gm.evaluated_count = 100      # progress 1 -> cold (tau~0.3)
    r_cold = dom_ratio()
    assert r_hot < r_cold          # hotter is flatter (smaller dominance ratio)


def test_auto_parents_deterministic_under_seed():
    gm = GraphManager()
    _seed_elites(gm, [("A", 5.0), ("B", 3.0), ("C", 1.0), ("A", 2.0)])
    a = Scheduler(gm, rng_seed=42)
    b = Scheduler(gm, rng_seed=42)                   # same gm + same seed -> same sequence
    assert [n.id for n in a._sample_auto_parents(3)] == \
           [n.id for n in b._sample_auto_parents(3)]


def test_auto_parents_k_exceeds_elites():
    gm = GraphManager()
    _seed_elites(gm, [("A", 5.0), ("B", 3.0)])
    sch = Scheduler(gm, rng_seed=1)
    got = sch._sample_auto_parents(5)                # k > elites -> all of them, no repeats, no error
    assert len(got) == 2 and len({n.id for n in got}) == 2


# --------------------------------------------------------------------------- #
# Simplified dispatch: ideas pre-empt the queue; freshness                      #
# --------------------------------------------------------------------------- #
def test_idea_preempts_without_weight():
    gm, sch, root = seeded()          # dihedral root: an elite and a valid auto_refine parent
    low = Idea(title="low", level="L1", priority=1.0,
               target_parent_filter={"group_family": "dihedral"})
    high = Idea(title="high", level="L3", priority=9.0,
                target_parent_filter={"group_family": "dihedral"})
    sch.enqueue([low, high])
    task = sch.select()               # a matchable idea pre-empts (does not compete with auto_refine)
    assert task.kind == "idea" and task.idea.id == high.id   # highest priority first
    assert high.status == "running"
    task2 = sch.select()
    assert task2.kind == "idea" and task2.idea.id == low.id  # then the next one
    task3 = sch.select()
    assert task3.kind == "auto_refine"                       # empty queue -> fall back to auto_refine


def test_freshness_downweights_repeatedly_dispatched():
    gm = GraphManager()
    ents = _seed_elites(gm, [("A", 5.0), ("A", 5.0)])   # equal cf, same family: isolates freshness
    fresh_id, stale_id = ents[0][0].id, ents[1][0].id
    sch = Scheduler(gm, rng_seed=1)
    sch.lineage[stale_id] = {"N": 15, "best_desc_F": 0.0}   # dispatched many times
    assert sch._freshness(fresh_id) == 1.0                  # N=0 -> 1
    assert abs(sch._freshness(stale_id) - 1.0 / 4.0) < 1e-9  # 1/sqrt(16)
    # Equal quality and coverage -> weight ratio = freshness ratio = 4:1, so the
    # fresh node is picked much more often.
    picks = [sch._sample_auto_parents(1)[0].id for _ in range(400)]
    assert picks.count(fresh_id) > picks.count(stale_id)


# --------------------------------------------------------------------------- #
# Reward-sensitive freshness: barren counter (failures/duplicates penalised     #
# heavily, mediocre children lightly, reset when a child becomes an elite)      #
# --------------------------------------------------------------------------- #
def test_barren_hard_soft_and_reset():
    gm, sch, root = seeded()                     # root F=0.3, the elite of its niche
    info = {"normal_flags": {"K": False}, "degenerate_LP": False}

    # hard: the child is rejected -> +2
    bad = Node(parent_ids=[root.id], mutation_level="L1",
               spec=make_spec(terms_seed=11))
    gm.write_rejected(bad, "repair_reject")
    sch.backprop(bad)
    assert sch.lineage[root.id]["barren"] == 2

    # soft: valid child with F below the parent in the same niche (not archived) -> +1
    meh = make_node(0.1, parents=[root.id], spec=make_spec(terms_seed=12))
    gm.write_evaluated(meh, inspect_info=info)
    assert meh.id not in {nid for nid, _ in gm.elites.values()}
    sch.backprop(meh)
    assert sch.lineage[root.id]["barren"] == 3

    # productive: child F beats the parent (and replaces the elite) -> reset to 0
    good = make_node(0.9, parents=[root.id], spec=make_spec(terms_seed=13))
    gm.write_evaluated(good, inspect_info=info)
    sch.backprop(good)
    assert sch.lineage[root.id]["barren"] == 0


def test_barren_reset_on_new_niche_even_if_below_parent():
    """A child below its parent's F that fills a NEW niche (different weight_bin)
    also counts as productive and resets the counter: in MAP-Elites, being
    productive means contributing diversity, not only beating the parent."""
    gm, sch, root = seeded()
    info = {"normal_flags": {"K": False}, "degenerate_LP": False}
    sch.lineage[root.id] = {"N": 5, "best_desc_F": 0.3, "barren": 7}
    child = make_node(0.05, parents=[root.id], spec=make_spec(terms_seed=21))
    child.evaluation.per_t[0].update(
        row_wt_max=10, col_wt_max=10, overall_weight=10)  # weight_bin 10 != root's 8
    gm.write_evaluated(child, inspect_info=info)
    assert child.id in {nid for nid, _ in gm.elites.values()}
    sch.backprop(child)
    assert sch.lineage[root.id]["barren"] == 0


def test_freshness_uses_barren_and_tolerates_old_state():
    gm = GraphManager()
    ents = _seed_elites(gm, [("A", 5.0), ("A", 5.0)])
    clean_id, barren_id = ents[0][0].id, ents[1][0].id
    sch = Scheduler(gm, rng_seed=2)
    sch.lineage[barren_id] = {"N": 3, "best_desc_F": 0.0, "barren": 12}
    assert abs(sch._freshness(barren_id) - 1.0 / 4.0) < 1e-9   # 1/sqrt(1+3+12)
    # Older scheduler_state without a barren key (resume compatibility) -> treated as 0, no crash
    sch.lineage[clean_id] = {"N": 3, "best_desc_F": 0.0}
    assert abs(sch._freshness(clean_id) - 0.5) < 1e-9          # 1/sqrt(4)
    # With equal cf and N, the barren node is picked much less (weight ratio = freshness ratio = 2:1)
    picks = [sch._sample_auto_parents(1)[0].id for _ in range(400)]
    assert picks.count(clean_id) > picks.count(barren_id)


# --------------------------------------------------------------------------- #
# Idea outcome ledger and incremental digest progress                          #
# (keeps the same recipe from being reopened again and again)                  #
# --------------------------------------------------------------------------- #
def test_backprop_writes_idea_outcome():
    gm, sch, root = seeded()
    idea = Idea(title="good idea", level="L3",
                target_parent_filter={"group_family": "dihedral"})
    sch.enqueue([idea])
    child = make_node(0.9, parents=[root.id], level="L3",
                      spec=make_spec(terms_seed=31), idea_id=idea.id)
    gm.write_evaluated(child, inspect_info={"normal_flags": {"K": False},
                                            "degenerate_LP": False})
    sch.backprop(child)
    o = idea.outcome
    assert o["node_id"] == child.id
    assert o["beat_parent"] is True and o["is_elite"] is True
    assert o["failure_reason"] is None
    assert o["seq"] == gm.evaluated_count
    # lossless serialisation round trip (scheduler_state.json / resume)
    assert Idea.from_dict(idea.to_dict()).outcome == o


def test_backprop_outcome_on_rejected_child():
    gm, sch, root = seeded()
    idea = Idea(title="bad idea", level="L1")
    sch.enqueue([idea])
    bad = Node(parent_ids=[root.id], mutation_level="L1", idea_id=idea.id,
               spec=make_spec(terms_seed=32))
    gm.write_rejected(bad, "repair_reject")
    sch.backprop(bad)
    assert idea.status == "done"
    assert idea.outcome["failure_reason"] == "repair_reject"
    assert idea.outcome["is_elite"] is False


def test_failed_validation_never_raises_confidence():
    """A failed validation idea must not raise the lesson's confidence. Regression
    test: mechanically appending it as +1 support pushed a 0.50 hypothesis to
    0.667, past the 0.60 injection threshold. backprop only records the outcome;
    the Curator reads the polarity from ideas_history (rows with lesson_id) and
    settles it."""
    from bp_search.graph_manager import _idea_row
    gm, sch, root = seeded()
    gm.write_lessons([Lesson(id="lesson-v", statement="to be validated",
                             status="hypothesis")])
    idea = Idea(title="validate it", level="L1", lesson_id="lesson-v")
    sch.enqueue([idea])
    bad = Node(parent_ids=[root.id], mutation_level="L1", idea_id=idea.id,
               spec=make_spec(terms_seed=33))
    gm.write_rejected(bad, "repair_reject")
    sch.backprop(bad)
    lesson = gm.lessons["lesson-v"]
    assert lesson.evidence == [] and lesson.counter_evidence == []
    assert lesson.confidence == pytest.approx(0.5)      # still below the 0.60 injection threshold
    assert lesson.confidence < CONF_LEANING
    # Back-reference the Curator needs for settlement: the row carries lesson_id + outcome
    row = _idea_row(idea)
    assert row["lesson_id"] == "lesson-v"
    assert "failed:repair_reject" in row["result"]


def test_digest_ideas_history_and_progress():
    gm, sch, root = seeded()
    mark = gm.evaluated_count            # time of the "previous council" (only root in the graph)
    idea = Idea(title="t-lift champion", level="L2", tags=["L2_lift"],
                target_parent_filter={"group_family": "dihedral"})
    dropped = Idea(title="unmatchable", level="L4", status="dropped",
                   match_misses=21)
    sch.enqueue([idea])
    child = make_node(0.9, parents=[root.id], level="L2",
                      spec=make_spec(terms_seed=41), idea_id=idea.id)
    gm.write_evaluated(child, inspect_info={"normal_flags": {"K": False},
                                            "degenerate_LP": False})
    sch.backprop(child)

    digest = gm.build_digest(light=True, tag_stats={}, queue=sch.queue,
                             ideas=list(sch.ideas.values()) + [dropped],
                             since_count=mark, prev_best_F=0.3)
    hist = digest["ideas_history"]
    assert len(hist) == 2                # full history: both done and dropped
    by_title = {r["title"]: r for r in hist}
    assert "promoted to elite" in by_title["t-lift champion"]["result"]
    assert "no parent matched" in by_title["unmatchable"]["result"]

    prog = digest["progress_since_last"]
    assert prog["evaluated_delta"] == 1
    assert prog["best_F"]["improved"] is True
    assert prog["ideas_completed"][0]["title"] == "t-lift champion"
    assert prog["new_elites"] and prog["new_elites"][0]["node_id"] == child.id
    # Without since/ideas neither section appears (backward-compatible calls)
    plain = gm.build_digest(light=True, tag_stats={}, queue=[])
    assert "ideas_history" not in plain and "progress_since_last" not in plain


def test_worker_notes_roundtrip_and_injection(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path))
    root = make_node(0.3, spec=make_spec(terms_seed=61))
    root.worker_notes = "tried A/B local terms; B has a 30% higher probe F, submitted B"
    gm.write_evaluated(root, inspect_info={"normal_flags": {"K": False},
                                           "degenerate_LP": False})
    child = make_node(0.6, parents=[root.id], spec=make_spec(terms_seed=62))
    gm.write_evaluated(child, inspect_info={"normal_flags": {"K": False},
                                            "degenerate_LP": False})
    # survives serialisation and resume
    gm2 = GraphManager(run_dir=str(tmp_path))
    gm2.load()
    assert gm2.nodes[root.id].worker_notes.startswith("tried A/B")
    # The lineage carries ancestor notes; digest top candidates carry their note
    trail = gm2.lineage_trail(gm2.nodes[child.id], depth=4)
    assert trail[0]["note"].startswith("tried A/B") and trail[-1]["note"] is None
    brief = gm2.build_digest(light=True)["top_candidates"]
    by_id = {b["id"]: b for b in brief}
    assert by_id[root.id]["note"].startswith("tried A/B")
    assert by_id[child.id]["note"] is None


def test_worker_note_legacy_fallback():
    """Legacy records (before the worker_notes field) stored the note in
    repair_notes under a "worker: " prefix; the reader falls back to it."""
    from bp_search.graph_manager import worker_note_of
    old = make_node(0.3)
    old.repair_notes = ["repair: adjusted K", "worker: legacy note text"]
    assert worker_note_of(old) == "legacy note text"
    new = make_node(0.3)
    new.worker_notes = "new-style note"
    new.repair_notes = ["worker: legacy note"]
    assert worker_note_of(new) == "new-style note"      # the dedicated field takes precedence
    assert worker_note_of(make_node(0.3)) == ""


def test_failed_sibling_carries_worker_note():
    gm = GraphManager()
    parent = make_node(0.4, spec=make_spec(terms_seed=71))
    gm.write_evaluated(parent, inspect_info={"normal_flags": {"K": False},
                                             "degenerate_LP": False})
    bad = Node(parent_ids=[parent.id], mutation_level="L1",
               spec=make_spec(terms_seed=72))
    bad.worker_notes = "expected denser terms to raise d, but the weight went over the cap"
    gm.write_rejected(bad, "ldpc_violation")
    sibs = gm.failed_siblings([parent], "L1")
    assert sibs[0]["worker_note"].startswith("expected denser terms")


def test_curator_summarize_user_renders_notes_block():
    from bp_search.llm.prompts import curator_summarize_user
    notes = [{"node_id": "n-1", "level": "L1", "credible_F": 0.5,
              "failure_reason": None, "tags": [], "note": "two-term enrichment failed everywhere"}]
    with_notes = curator_summarize_user({"best_F": 1}, [], notes)
    assert "<WORKER_NOTES_JSON>" in with_notes and "two-term enrichment failed everywhere" in with_notes
    without = curator_summarize_user({"best_F": 1}, [])
    assert "<WORKER_NOTES_JSON>" not in without


def test_eval_order_rebuilt_on_load(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path))
    a = make_node(0.3, spec=make_spec(terms_seed=51))
    b = make_node(0.5, spec=make_spec(terms_seed=52))
    gm.write_evaluated(a)
    gm.write_evaluated(b)
    assert gm.eval_order == [a.id, b.id]
    gm2 = GraphManager(run_dir=str(tmp_path))
    gm2.load()
    assert gm2.eval_order == [a.id, b.id]
    assert len(gm2.eval_order) == gm2.evaluated_count
    # After resume, since = current count -> empty delta, no false progress
    prog = gm2.build_digest(light=True, ideas=[],
                            since_count=gm2.evaluated_count
                            )["progress_since_last"]
    assert prog["evaluated_delta"] == 0 and prog["ideas_completed"] == []


# --------------------------------------------------------------------------- #
# Lesson confidence: continuous credibility with a counter-evidence channel    #
# --------------------------------------------------------------------------- #
def test_confidence_beta_mean():
    # confidence = (1 + prior + |support|) / (2 + prior + |support| + |counter|)
    assert Lesson(evidence=["a", "b"]).confidence == pytest.approx(3 / 4)
    assert Lesson(evidence=list("abcde")).confidence == pytest.approx(6 / 7)
    assert Lesson(evidence=list("abc"),
                  counter_evidence=["x"]).confidence == pytest.approx(4 / 6)
    assert Lesson(prior=PRIOR_SEED_HELD).confidence == pytest.approx(9 / 10)
    assert Lesson(prior=PRIOR_SEED_HELD,
                  counter_evidence=["x", "y"]).confidence == pytest.approx(9 / 12)
    assert Lesson().confidence == pytest.approx(1 / 2)          # no evidence -> 0.5
    # node_id deduplication: repeats count once (the minimum independence guarantee)
    assert Lesson(evidence=["a", "a", "b"]).confidence == pytest.approx(3 / 4)


def test_graph_confidence_counts_independent_root_groups_not_descendants():
    gm = GraphManager()
    r1 = make_node(0.2, task_kind="seed", spec=make_spec(terms_seed=101))
    r2 = make_node(0.2, task_kind="seed", spec=make_spec(terms_seed=102))
    gm.write_evaluated(r1, inspect_info={})
    gm.write_evaluated(r2, inspect_info={})
    a = make_node(0.3, parents=[r1.id], spec=make_spec(terms_seed=103))
    b = make_node(0.4, parents=[a.id], spec=make_spec(terms_seed=104))
    c = make_node(0.3, parents=[r2.id], spec=make_spec(terms_seed=105))
    for node in (a, b, c):
        gm.write_evaluated(node, inspect_info={})

    lesson = Lesson(statement="cross-lineage rule", evidence=[a.id, b.id])
    gm.write_lessons([lesson])
    assert lesson._support_units == 1
    assert lesson.confidence == pytest.approx(2 / 3)

    lesson.evidence.append(c.id)
    gm.write_lessons([lesson])
    assert lesson._support_units == 2
    assert lesson.confidence == pytest.approx(3 / 4)


def test_evidenced_statement_is_frozen_and_revision_supersedes():
    old = Lesson(id="lesson-old", statement="old claim", evidence=["node-a"])
    existing = {old.id: old}
    _parse_lessons([{"id": old.id, "statement": "reversed new claim",
                     "counter_evidence": ["node-b"]}], existing)
    assert old.statement == "old claim"
    assert "node-b" in old.counter_evidence

    revised = _parse_lessons([{"statement": "reversed new claim",
                               "supersedes": [old.id]}], existing)[0]
    assert revised.id != old.id and revised.supersedes == [old.id]


def test_superseded_lessons_have_explicit_inactive_set():
    gm = GraphManager()
    old = Lesson(id="lesson-old", statement="old")
    new = Lesson(id="lesson-new", statement="new", supersedes=[old.id])
    gm.write_lessons([old, new])
    assert gm.superseded_lesson_ids() == {old.id}


def test_worker_feedback_excludes_superseded_lessons():
    from bp_search.main_loop import SearchRun

    gm, sch, _root = seeded()
    old = Lesson(id="lesson-old", statement="old rule", prior=2)
    new = Lesson(id="lesson-new", statement="revised rule", prior=2,
                 supersedes=[old.id])
    gm.write_lessons([old, new])
    run = SearchRun.__new__(SearchRun)
    run.gm, run.scheduler = gm, sch
    run.cfg = SimpleNamespace(worker_exemplars_k=0, worker_lineage_depth=0)

    (positive, anti, _siblings, _exemplars, _lineage,
     _family_registry, _parent_family_detail) = run._worker_feedback(
        TaskUnit(kind="auto_refine", level="L1", parents=[]))
    injected = {lesson.id for lesson in positive + anti}
    assert old.id not in injected and new.id in injected


def test_final_settlement_closes_missing_verdict_as_inconclusive():
    from bp_search.main_loop import SearchRun

    gm, sch, root = seeded()
    lesson = Lesson(id="lesson-final", statement="to be validated")
    gm.write_lessons([lesson])
    idea = Idea(id="idea-final", title="final ablation", lesson_id=lesson.id,
                status="done")
    child = make_node(0.2, parents=[root.id], spec=make_spec(terms_seed=991),
                      idea_id=idea.id)
    gm.write_evaluated(child, inspect_info={})
    idea.outcome = {"node_id": child.id, "credible_F": 0.2, "seq": 1}
    sch.ideas[idea.id] = idea

    run = SearchRun.__new__(SearchRun)
    run.scheduler = sch
    run.curator = SimpleNamespace(settle=lambda _pending: [])
    run.log = lambda _message: None
    run._settle_pending_validations()

    assert idea.settlement["verdict"] == "inconclusive"
    assert sch.pending_validations() == []
    assert child.id not in lesson.evidence
    assert child.id not in lesson.counter_evidence


def test_positive_tier_thresholds():
    assert positive_tier(0.90) == "confirmed"
    assert positive_tier(CONF_CONFIRMED) == "confirmed"
    assert positive_tier(0.75) == "leaning"
    assert positive_tier(CONF_LEANING) == "leaning"
    assert positive_tier(0.59) == "hypothesis"


def test_parse_lessons_tier_is_earned_not_self_declared():
    # The LLM declares confirmed with only 2 pieces of evidence -> the claimed
    # status is ignored and credibility gives leaning (0.75)
    out = _parse_lessons(
        [{"statement": "s", "status": "confirmed", "evidence": ["n1", "n2"]}], {})
    assert out[0].status == "leaning"
    # 5 net supporting items -> confirmed (2 are not enough)
    out = _parse_lessons(
        [{"statement": "s", "evidence": ["n1", "n2", "n3", "n4", "n5"]}], {})
    assert out[0].status == "confirmed"
    # 3 supporting + 1 counter -> leaning (counter-evidence lowers it immediately)
    out = _parse_lessons(
        [{"statement": "s", "evidence": list("abc"),
          "counter_evidence": ["x"]}], {})
    assert out[0].status == "leaning"


def test_parse_lessons_strips_llm_prior():
    """prior is a pseudo-evidence strength reserved for human-written seed
    lessons. A "prior" in the LLM's JSON must be stripped; otherwise the LLM
    could manufacture confirmed lessons, although it must never set confidence."""
    out = _parse_lessons(
        [{"statement": "s", "prior": 50, "evidence": ["n1"]}], {})
    assert out[0].prior == 0.0
    assert out[0].confidence == pytest.approx(2 / 3)    # counts only the 1 piece of evidence
    assert out[0].status == "leaning"                   # not a prior-inflated confirmed


def test_parse_lessons_counter_evidence_erodes_confirmed():
    out = _parse_lessons(
        [{"id": "L", "statement": "s", "evidence": list("abcde")}], {})
    assert out[0].status == "confirmed"
    existing = {"L": out[0]}
    # Add 4 counter-examples -> (1+5)/(2+5+4)=6/11~0.545 -> falls back to
    # hypothesis (the tier is not a ratchet)
    out2 = _parse_lessons(
        [{"id": "L", "statement": "s", "counter_evidence": list("wxyz")}],
        existing)
    assert out2[0].confidence == pytest.approx(6 / 11)
    assert out2[0].status == "hypothesis"
    assert set(out2[0].evidence) == set("abcde")            # support remains, diluted by counter-evidence


def test_parse_lessons_anti_polarity_preserved_and_reversible():
    out = _parse_lessons([{"statement": "bad", "status": "anti"}], {})
    lid = out[0].id
    assert out[0].status == "anti"
    existing = {lid: out[0]}
    # Update without status -> anti polarity is kept
    out2 = _parse_lessons(
        [{"id": lid, "statement": "bad", "counter_evidence": ["n1"]}], existing)
    assert out2[0].status == "anti"
    # An explicit positive status -> flips back to positive (tier set by credibility, no longer anti)
    out3 = _parse_lessons(
        [{"id": lid, "statement": "bad", "status": "hypothesis"}], existing)
    assert out3[0].status in ("hypothesis", "leaning", "confirmed")


def test_seed_lessons_get_prior_and_injection_gate(tmp_path):
    import json as _json
    import types
    from bp_search.main_loop import SearchRun

    seed = [
        {"statement": "strong prior", "status": "confirmed", "tags": ["t"]},
        {"statement": "negative prior", "status": "anti", "tags": ["t"]},
        {"statement": "opening conjecture", "status": "hypothesis", "tags": ["t"]},
    ]
    p = tmp_path / "seed.json"
    p.write_text(_json.dumps(seed), encoding="utf-8")
    gm = GraphManager(run_dir=str(tmp_path))
    fake = types.SimpleNamespace(gm=gm, log=lambda *_: None)
    SearchRun._load_seed_lessons(fake, str(p))       # call the real method with a fake self

    by = {l.statement: l for l in gm.lessons.values()}
    assert by["strong prior"].prior == PRIOR_SEED_HELD and by["strong prior"].status == "confirmed"
    assert by["negative prior"].prior == PRIOR_SEED_HELD and by["negative prior"].status == "anti"
    assert by["opening conjecture"].prior == 0.0 and by["opening conjecture"].status == "hypothesis"
    # Injection threshold (confidence >= CONF_LEANING, as in _worker_feedback):
    # seeded priors pass, plain hypotheses do not
    inject = [l for l in gm.lessons.values()
              if l.status != "anti" and l.confidence >= CONF_LEANING]
    assert by["strong prior"] in inject and by["opening conjecture"] not in inject


# --------------------------------------------------------------------------- #
# Barren succession: when a niche champion is exhausted, the best fresh        #
# runner-up in that niche enters the sampling pool                             #
# --------------------------------------------------------------------------- #
_INFO = {"normal_flags": {"K": False}, "degenerate_LP": False}


def test_niche_groups_ordering_and_filtering():
    gm = GraphManager()
    a = make_node(1.0, spec=make_spec(terms_seed=81))
    b = make_node(0.9, spec=make_spec(terms_seed=82))
    gm.write_evaluated(a, inspect_info=_INFO)
    gm.write_evaluated(b, inspect_info=_INFO)
    bad = Node(spec=make_spec(terms_seed=83))
    gm.write_rejected(bad, "repair_reject")           # failed nodes are not grouped
    groups = gm.niche_groups()
    assert len(groups) == 1                           # same niche
    (key, members), = groups.items()
    assert [n.id for _, n in members] == [a.id, b.id]  # descending credible_F
    assert key in gm.elites and gm.elites[key][0] == a.id


def test_barren_succession_surfaces_runner_up():
    gm = GraphManager()
    a = make_node(1.0, spec=make_spec(terms_seed=84))   # niche champion
    b = make_node(0.9, spec=make_spec(terms_seed=85))   # runner-up in the same niche (at 90% of the champion)
    gm.write_evaluated(a, inspect_info=_INFO)
    gm.write_evaluated(b, inspect_info=_INFO)
    assert len(gm.elites) == 1                          # winner-take-all is unchanged
    sch = Scheduler(gm, rng_seed=5)                     # succession_barren defaults to 4
    # Healthy champion: the runner-up is invisible (the shadowing effect itself)
    picks = {sch._sample_auto_parents(1)[0].id for _ in range(60)}
    assert picks == {a.id}
    # Exhausted champion (barren at the threshold) -> the succession window
    # opens and the fresh runner-up takes most picks
    sch.lineage[a.id] = {"N": 6, "best_desc_F": 1.0, "barren": 6}
    picks = [sch._sample_auto_parents(1)[0].id for _ in range(200)]
    assert b.id in picks
    assert picks.count(b.id) > picks.count(a.id)
    # The champion is productive again (backprop resets barren) -> the window
    # closes and the niche is back to one slot
    sch.lineage[a.id] = {"N": 0, "best_desc_F": 1.0, "barren": 0}
    picks = {sch._sample_auto_parents(1)[0].id for _ in range(60)}
    assert picks == {a.id}


def test_succession_ratio_floor_blocks_junk():
    gm = GraphManager()
    a = make_node(1.0, spec=make_spec(terms_seed=86))
    junk = make_node(0.1, spec=make_spec(terms_seed=87))   # < 0.3x the champion, not eligible
    gm.write_evaluated(a, inspect_info=_INFO)
    gm.write_evaluated(junk, inspect_info=_INFO)
    sch = Scheduler(gm, rng_seed=5)
    sch.lineage[a.id] = {"N": 8, "best_desc_F": 1.0, "barren": 9}
    picks = {sch._sample_auto_parents(1)[0].id for _ in range(100)}
    assert junk.id not in picks                          # weak nodes are not promoted


def test_succession_skips_exhausted_runner_up():
    """If the runner-up is exhausted too, succession moves on to the third-ranked node."""
    gm = GraphManager()
    a = make_node(1.0, spec=make_spec(terms_seed=88))
    b = make_node(0.9, spec=make_spec(terms_seed=89))
    c = make_node(0.6, spec=make_spec(terms_seed=90))
    for n in (a, b, c):
        gm.write_evaluated(n, inspect_info=_INFO)
    sch = Scheduler(gm, rng_seed=5)
    sch.lineage[a.id] = {"N": 6, "best_desc_F": 1.0, "barren": 6}
    sch.lineage[b.id] = {"N": 5, "best_desc_F": 0.9, "barren": 5}   # runner-up exhausted as well
    picks = {sch._sample_auto_parents(1)[0].id for _ in range(200)}
    assert c.id in picks and b.id not in picks


def test_succession_disabled_by_zero():
    gm = GraphManager()
    a = make_node(1.0, spec=make_spec(terms_seed=91))
    b = make_node(0.9, spec=make_spec(terms_seed=92))
    gm.write_evaluated(a, inspect_info=_INFO)
    gm.write_evaluated(b, inspect_info=_INFO)
    sch = Scheduler(gm, rng_seed=5, succession_barren=0)   # disabled -> no succession
    sch.lineage[a.id] = {"N": 8, "best_desc_F": 1.0, "barren": 99}
    picks = {sch._sample_auto_parents(1)[0].id for _ in range(60)}
    assert picks == {a.id}


# --------------------------------------------------------------------------- #
# Weight-class allocation: epsilon floor + sqrt(niche count) weighted sampling #
# vs strict rotation (ablation baseline)                                       #
# --------------------------------------------------------------------------- #
def test_auto_weight_eps_sqrt_sampling():
    gm = GraphManager()
    sch = Scheduler(gm, rng_seed=7, auto_parent_weights=(6, 7, 8, 9, 10),
                    auto_weight_floor_eps=0.3)
    counts = {6: 30, 8: 150}                     # weight classes 7/9/10 are empty
    draws = [sch._next_auto_weight(counts) for _ in range(4000)]
    assert set(draws) == {6, 8}                  # empty classes are never drawn
    s6, s8 = math.sqrt(31.0), math.sqrt(151.0)
    expect6 = 0.3 / 2 + 0.7 * s6 / (s6 + s8)     # ~0.368: 15% floor + sqrt share
    assert abs(draws.count(6) / len(draws) - expect6) < 0.03

    # eps=0: pure sqrt proportions (no floor)
    pure = Scheduler(gm, rng_seed=11, auto_parent_weights=(6, 8),
                     auto_weight_floor_eps=0.0)
    draws0 = [pure._next_auto_weight({6: 3, 8: 120}) for _ in range(4000)]
    expect8 = math.sqrt(121.0) / (math.sqrt(4.0) + math.sqrt(121.0))  # 11/13
    assert abs(draws0.count(8) / len(draws0) - expect8) < 0.03


def test_auto_weight_legacy_rotation_when_eps_disabled():
    gm = GraphManager()
    sch = Scheduler(gm, rng_seed=7, auto_parent_weights=(6, 7, 8, 9, 10),
                    auto_weight_floor_eps=1.0)   # constructor default: strict rotation
    counts = {6: 1, 8: 40, 10: 2}                # empty classes 7/9 are skipped
    seq = [sch._next_auto_weight(counts) for _ in range(6)]
    assert seq == [6, 8, 10, 6, 8, 10]           # equal share per class, independent of niche counts
    assert sch._next_auto_weight({}) is None     # all empty -> None
