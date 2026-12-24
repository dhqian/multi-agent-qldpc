"""Scoring and prompts as defined in the paper's Methods, and the cold start from an
empty seed set (seeds_set="none", not a formal campaign).

Q_proxy = k·min(d_ub, 1.3√n)²/n (exact rows use d directly, with no absolute cap);
records and scheduler credit are compared within overall_weight classes; no quota and
no kpush. With no seeds and no lessons the researcher council opens the run (a council
is held synchronously when no task can be dispatched, and while the graph has no
parent every idea is dispatched as parentless). In the seeded runs of the controlled
comparison the cold-start branch never fires. Fully offline.
"""
import dataclasses
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bp_search.config import SearchConfig
from bp_search.graph_manager import GraphManager
from bp_search.llm import prompts
from bp_search.llm.council import EXPERTS
from bp_search.main_loop import JobResult, SearchRun
from bp_search.models import Evaluation, Idea, Node
from bp_search.run_manifest import write_immutable_manifest
from bp_search.scheduler import Scheduler
from bp_search.seeds import (
    active_seed_catalog,
    initial_families,
    initial_seeds,
    set_seeds_set,
)

from tests.test_weight_class_objective import add, make_spec, row

ROOT = Path(__file__).resolve().parents[1]
CONFIG15 = ROOT / "configs" / "comparison_complete.toml"   # scoring/scheduler switches
DOMAIN = (6, 7, 8, 9, 10)
COLD_NOTE = "No evaluated node can serve as a parent yet"


@pytest.fixture(autouse=True)
def restore_seed_set():
    try:
        yield
    finally:
        set_seeds_set("public")             # SearchRun / write_immutable_manifest switch the seed set


def qnode(n, k, d, *, seed, source="qdistevol_upper", w=8):
    r = row(6, k * d * d / n, w, d=d, n=n, k=k)
    r["d_source"] = source
    ev = Evaluation(per_t=[r], F_family=r["S_raw"], champion_t=6, failure_reason=None)
    return Node(parent_ids=[], mutation_level="L1", task_kind="idea",
                spec=make_spec(seed), evaluation=ev)


def test_none_seed_set_is_empty():
    set_seeds_set("none")
    assert initial_seeds((40, 400)) == []
    assert initial_families() == []
    assert active_seed_catalog() == []


def test_empty_start_has_no_formal_campaign(tmp_path):
    cfg = dataclasses.replace(SearchConfig.from_toml(str(CONFIG15)),
                              campaign="", seeds_set="none", rng_seed=43)
    with pytest.raises(ValueError, match="defined only for the comparison arms"):
        write_immutable_manifest(cfg, tmp_path / "run", config_path=str(CONFIG15),
                                 invocation={})
    assert not (tmp_path / "run").exists()


# --------------------------------------------------------------------------- #
# Score = the paper's Q_proxy                                                  #
# --------------------------------------------------------------------------- #
def test_score_is_paper_q_proxy():
    cfg = SearchConfig.from_toml(str(CONFIG15))
    gm = GraphManager(credible_ratio=cfg.credible_d_sqrt_n_ratio, d_cap=cfg.score_d_cap,
                      record_weights=tuple(cfg.auto_parent_weights))
    exact24, upper24, exact20 = add(
        gm,
        qnode(300, 12, 24, seed=1, source="exact_proven"),   # 1.3·√300 = 22.5 < 24
        qnode(300, 12, 24, seed=2),
        qnode(384, 32, 20, seed=3, source="exact_proven"))
    assert gm.credible_F(exact24) == pytest.approx(12 * 24 ** 2 / 300)
    assert gm.credible_F(upper24) == pytest.approx(12 * 1.3 ** 2 * 300 / 300)
    assert gm.credible_F(exact20) == pytest.approx(32 * 20 ** 2 / 384)
    # For contrast: score_d_cap=19 would also cap an exact d=20 at 19.
    gm14 = GraphManager(credible_ratio=1.3, d_cap=19.0, record_weights=DOMAIN)
    old, = add(gm14, qnode(384, 32, 20, seed=3, source="exact_proven"))
    assert gm14.credible_F(old) == pytest.approx(32 * 19 ** 2 / 384)


def test_no_kpush_no_quota_and_weight_class_credit():
    cfg = SearchConfig.from_toml(str(CONFIG15))
    assert cfg.weight_class_objective is True
    gm = GraphManager(credible_ratio=1.3, d_cap=cfg.score_d_cap, record_weights=DOMAIN)
    a, _rec10 = add(gm, qnode(384, 32, 24, seed=1, w=8),      # F=48
                    qnode(384, 48, 24, seed=3, w=10))         # w10 record F=72
    s = Scheduler(gm, auto_parent_weights=DOMAIN, auto_weight_floor_eps=0.3,
                  weight_class_objective=cfg.weight_class_objective,
                  auto_weight_quota=cfg.auto_weight_quota,
                  kpush_enabled=cfg.kpush_enabled)
    assert s.kpush_candidates() == [] and s.auto_weight_quota == {}
    for _ in range(20):
        assert s.select().kind == "auto_refine"

    def credit(child):
        child.parent_ids = [a.id]
        s.lineage[a.id] = {"N": 1, "best_desc_F": 0.0, "barren": 3}
        add(gm, child)
        s.backprop(child)
        return s.lineage[a.id]["barren"]

    # Per-class credit: a child that moves up to w10 beats the parent (60 > 48)
    # but not the w10 record (72) -> no credit.
    assert credit(qnode(384, 40, 24, seed=2, w=10)) > 3
    # Same class and better than the parent -> credit.
    assert credit(qnode(384, 36, 24, seed=4, w=8)) == 0


# --------------------------------------------------------------------------- #
# prompt                                                                      #
# --------------------------------------------------------------------------- #
def test_prompts_carry_paper_formula_and_weight_class_objective():
    cfg = SearchConfig.from_toml(str(CONFIG15))
    dom = tuple(cfg.auto_parent_weights)
    wco, d_cap = cfg.weight_class_objective, cfg.score_d_cap
    assert (wco, d_cap) == (True, 0.0)
    systems = [prompts.worker_system(wco, d_cap=d_cap, weight_domain=dom),
               prompts.curator_summarize_system(wco, d_cap, dom),
               prompts.curator_synthesize_system(wco, d_cap, dom)]
    systems += [prompts.researcher_system(e, wco, d_cap, dom) for e in EXPERTS]
    for text in systems:
        # Weight-class objective and weight domain, but no distance cap and no kpush.
        assert "[Weight-class objective]" in text
        assert "is archived but earns no credit" in text
        for banned in ("score_d_cap", "Distance cap", "[K_TARGETS]", "[K_PUSH]"):
            assert banned not in text, banned
    assert "[WEIGHT_RECORDS]" in systems[0]
    assert "Distance cap 19" in prompts.worker_system(True, d_cap=19.0, weight_domain=dom)
    # Worker user message: the paper's formula, no distance cap.
    task = SimpleNamespace(level="L4", parents=[], idea=None, kind="idea")
    user = prompts.worker_user_prompt(task, [], d_cap=d_cap)
    assert "credible_S=(k/n)·min(d_probe,1.3·√n)²" in user
    assert "score_d_cap" not in user and "[GREENFIELD]" in user


# --------------------------------------------------------------------------- #
# Cold start                                                                   #
# --------------------------------------------------------------------------- #
def test_enqueue_forces_parentless_only_while_graph_is_empty():
    gm = GraphManager(record_weights=DOMAIN)
    s = Scheduler(gm, auto_parent_weights=DOMAIN)
    a = Idea(title="a", proposal="p", level="L2",
             target_parent_filter={"group_family": "dihedral"})
    s.enqueue([a])
    assert a.greenfield
    assert COLD_NOTE in gm.build_digest(light=False)["cold_start"]
    task = s.select()
    assert task.kind == "idea" and task.parents == [] and task.idea is a
    add(gm, qnode(384, 32, 18, seed=1))
    b = Idea(title="b", proposal="p", level="L2",
             target_parent_filter={"group_family": "dihedral"})
    s.enqueue([b])
    assert not b.greenfield
    assert "cold_start" not in gm.build_digest(light=False)
    assert s.select().parents != []


def test_out_of_domain_node_is_not_a_parent():
    gm = GraphManager(record_weights=DOMAIN)
    add(gm, qnode(384, 32, 18, seed=1, w=5))
    s = Scheduler(gm, auto_parent_weights=DOMAIN)
    idea = Idea(title="a", proposal="p", level="L2")
    s.enqueue([idea])
    assert idea.greenfield              # the only node is outside the weight domain: still a cold start


def _bare_run(gm, scheduler):
    run = SearchRun.__new__(SearchRun)
    run.gm, run.scheduler = gm, scheduler
    run._consecutive_failures = 0
    run._consecutive_rate_limited = 0
    run._persist_failure = lambda _r: None
    run.log = lambda _msg: None
    return run


def test_failing_idea_is_dropped_after_patience():
    gm = GraphManager(record_weights=DOMAIN)
    s = Scheduler(gm, auto_parent_weights=DOMAIN, idea_match_patience=2)
    idea = Idea(title="x", proposal="y", level="L4")
    s.enqueue([idea])
    run = _bare_run(gm, s)
    for _ in range(3):
        task = s.select()
        assert task.idea is idea and task.parents == []
        run._collect(JobResult(task, None, None, None, None,
                               error="worker: agent (error_max_turns)"))
    assert idea.status == "dropped" and idea.drop_reason == "worker failed 3 times"
    assert idea not in s.queue and s.ideas[idea.id] is idea
    assert s.select() is None
    # Rate-limited attempts do not count against the patience.
    other = Idea(title="z", proposal="y", level="L4")
    s.enqueue([other])
    task = s.select()
    run._collect(JobResult(task, None, None, None, None, error="worker: 503",
                           rate_limited=True))
    assert other.status == "queued" and other.match_misses == 0


class _Stub:
    """Returns canned text per role and records every call as (role, user)."""

    def __init__(self, canned: dict):
        self.canned = canned
        self.calls: list[tuple[str, str]] = []

    def run_role(self, *, system, user, model, role="generic", **_kw):
        self.calls.append((role, user))
        return self.canned.get(role, "{}")


def _cold_run(tmp_path, canned):
    cfg = dataclasses.replace(
        SearchConfig.from_toml(str(CONFIG15)), campaign="", seeds_set="none",
        formal_one_shot=False, scoring_backend="cheap",
        council_parallel=False, circuit_breaker_cooldown_s=0.0)
    client = _Stub(canned)
    return SearchRun(cfg, str(tmp_path / "run"), llm_client=client), client


def _proposals(n):
    return json.dumps({"proposals": [
        {"title": f"p{i}", "level": "L4", "proposal": "Dic_m host with non-normal K"}
        for i in range(n)]})


def test_cold_start_council_opens_the_loop(tmp_path):
    canned = {e: _proposals(1) for e in EXPERTS}
    canned["curator_synthesize"] = json.dumps({"ideas": [
        {"title": "Dic_m balanced product", "level": "L4", "priority": 0.9,
         "proposal": "Build H=Dic_m with a non-normal order-2 K and 2x3 prototypes",
         "target_parent_filter": {"group_family": "dihedral"}},
        {"title": "semidirect Z_m x Z_4", "level": "L4", "priority": 0.5,
         "proposal": "New semidirect-product host family", "greenfield": True}],
        "lessons": []})
    run, client = _cold_run(tmp_path, canned)
    try:
        run.seed()
        assert run.gm.evaluated_count == 0 and run.gm.lessons == {}
        assert run.scheduler.select() is None
        assert run._idle_council(time.time()) is True
        assert run._idle_councils == 1 and not run._council_thread.is_alive()
        proposes = [user for role, user in client.calls
                    if role in EXPERTS and user.startswith("<DIGEST_JSON>")]
        assert len(proposes) == len(EXPERTS)
        assert all(COLD_NOTE in user for user in proposes)
        queued = [i for i in run.scheduler.queue if i.status == "queued"]
        assert len(queued) == 2 and all(i.greenfield for i in queued)
        task = run.scheduler.select()
        assert task.kind == "idea" and task.parents == []
        assert task.idea.title == "Dic_m balanced product"
        assert run._load_pending_council() is None
    finally:
        run._log_file.close()
    events = (tmp_path / "run" / "events.log").read_text(encoding="utf-8")
    assert "expert council (startup)" in events


def test_idle_council_finishes_pending_package_before_a_new_council(tmp_path):
    canned = {"curator_synthesize": json.dumps({"ideas": [
        {"title": "from pending", "level": "L4", "proposal": "Dic_m host"}],
        "lessons": []})}
    run, client = _cold_run(tmp_path, canned)
    try:
        run._save_pending_council({"package": {"proposals": {}}, "why": "startup",
                                   "created_count": 0, "synthesize_attempts": 0})
        assert run._idle_council(time.time()) is True
        assert [role for role, _ in client.calls] == ["curator_synthesize"]
        assert run._idle_councils == 0 and run._load_pending_council() is None
        assert run.scheduler.select().idea.title == "from pending"
    finally:
        run._log_file.close()


def test_run_stops_after_three_barren_idle_councils(tmp_path):
    canned = {e: _proposals(0) for e in EXPERTS}
    canned["curator_synthesize"] = json.dumps({"ideas": [], "lessons": []})
    run, client = _cold_run(tmp_path, canned)
    run.run()
    assert run._run_completion["stop_reason"] == "no_ready_task"
    assert run._run_completion["status"] == "incomplete"
    assert sum(role == "curator_synthesize" for role, _ in client.calls) == 3
    events = (tmp_path / "run" / "events.log").read_text(encoding="utf-8")
    assert events.count("expert council (startup)") == 3


def test_idle_council_off_in_simple_mode():
    run = SearchRun.__new__(SearchRun)
    run.cfg = SimpleNamespace(experiment_mode="simple")
    assert run._idle_council(time.time()) is False
