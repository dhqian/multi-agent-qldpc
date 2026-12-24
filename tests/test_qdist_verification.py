"""High-budget QDistEvol verification requested by the curator: request parsing,
write-back of the distance bound and lesson provenance."""
import json
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bp_search.config import SearchConfig
from bp_search.graph_manager import GraphManager
from bp_search.llm.curator import _parse_ideas, _parse_verifications
from bp_search.main_loop import SearchRun
from bp_search.models import Evaluation, Lesson, Node, VerificationRequest
from bp_search.qdist_verification import (
    _command, _summary_errors, build_candidate_pool, build_candidate_window,
    matrix_hash, run_request,
)


def _row(d=30, source="qdistevol_upper_escalated"):
    n, k = 384, 16
    score = (k / n) * d * d
    return {
        "t": 4, "n": n, "k": k, "k_over_n": k / n,
        "d_probe": d, "G_gain": 1.0, "gamma_novelty": 1.0,
        "S_raw": score, "S_score": score, "d_source": source,
        "overall_weight": 8, "coset_count_D": 96, "scored": True,
    }


def _node(d=30, source="qdistevol_upper_escalated"):
    row = _row(d, source)
    return Node(
        spec={"group_family": "test"},
        evaluation=Evaluation(per_t=[row], F_family=row["S_score"],
                              champion_t=4),
        status="evaluated")


def test_verification_request_roundtrip():
    req = VerificationRequest(node_id="node-x", t=4, reason="top candidate")
    req.candidate_roles = ["global_top5"]
    req.researcher_recommendations = [
        {"researcher": "researcher_decoding", "reason": "uncertain d"}]
    req.curator_mode = "council"
    loaded = VerificationRequest.from_dict(req.to_dict())
    assert loaded.node_id == "node-x" and loaded.t == 4
    assert loaded.profile == "qdist_1m_xz_4seeds"
    assert loaded.candidate_roles == ["global_top5"]
    assert loaded.researcher_recommendations[0]["reason"] == "uncertain d"
    assert loaded.curator_mode == "council"


def test_verification_command_uses_fixed_million_iteration_profile():
    cfg = SearchConfig()
    req = VerificationRequest(node_id="node-x", t=4)
    cmd = _command(req, cfg, Path("."), Path("codes"), Path("results"))
    assert cmd[2] == "node-x_t4"
    assert cmd[cmd.index("--iter-count") + 1] == "1000000"
    assert cmd[cmd.index("--gen-count") + 1] == "10000"
    assert cmd[cmd.index("--components") + 1:cmd.index("--seeds")] == ["X", "Z"]
    assert cmd[cmd.index("--seeds") + 1:cmd.index("--max-workers")] == [
        "1001", "1002", "1003", "1004",
    ]
    assert cmd[cmd.index("--max-workers") + 1] == "4"


def test_run_request_passes_absolute_paths_to_qdist_cli(tmp_path, monkeypatch):
    """A relative run directory must not be re-rooted below ``dist_tool``."""
    monkeypatch.chdir(tmp_path)
    run_dir = Path("relative-run")
    artifact = run_dir / "matrices" / "code_t4.npz"
    artifact.parent.mkdir(parents=True)
    np.savez(artifact, Hx=np.zeros((1, 2), dtype=np.uint8),
             Hz=np.zeros((1, 2), dtype=np.uint8))
    actual_hash = matrix_hash(artifact)
    req = VerificationRequest(node_id="node-x", t=4)
    req.matrix_relpath = "matrices/code_t4.npz"
    req.matrix_hash = actual_hash
    cfg = SearchConfig()
    cfg.qdist_verification_components = ("X",)
    cfg.qdist_verification_seeds = (1001,)

    def fake_run(cmd, **_kwargs):
        codes_dir = Path(cmd[cmd.index("--codes-dir") + 1])
        results_dir = Path(cmd[cmd.index("--out-dir") + 1])
        assert codes_dir.is_absolute()
        assert results_dir.is_absolute()
        assert (codes_dir / "node-x_t4.npz").exists()
        result_dir = results_dir / "node-x_t4"
        result_dir.mkdir(parents=True)
        result_dir.joinpath("result.json").write_text(json.dumps({
            "method": "QDistEvol", "matrix_hash": actual_hash,
            "iter_count_per_seed": cfg.qdist_verification_iter_count,
            "gen_count": cfg.qdist_verification_gen_count,
            "max_minwords": cfg.qdist_verification_max_minwords,
            "components": ["X"], "seeds": [1001],
            "planned_jobs": 1, "valid_jobs": 1,
            "complete": True, "d_upper": 2,
        }), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("bp_search.qdist_verification.subprocess.run", fake_run)
    result = run_request(req, cfg, run_dir)
    assert result["status"] == "complete"
    assert result["d_upper"] == 2


def test_shipped_concurrency_profile_is_12_plus_3x8():
    """Profile for a 48-core machine: the 8 independent jobs of one request
    (X/Z x 4 seeds) run in a single parallel wave."""
    cfg = SearchConfig.from_toml("configs/discovery.toml")
    assert cfg.score_parallelism == 12
    assert cfg.qdist_verification_parallel_requests == 3
    assert cfg.qdist_verification_max_workers == 8
    assert cfg.qdist_verification_requests_per_curator == 3
    assert (cfg.score_parallelism
            + cfg.qdist_verification_parallel_requests
            * cfg.qdist_verification_max_workers) == 36


def test_verification_summary_must_match_matrix_and_profile():
    cfg = SearchConfig()
    summary = {
        "method": "QDistEvol", "matrix_hash": "hash-a",
        "iter_count_per_seed": 1_000_000, "gen_count": 10_000,
        "max_minwords": 1, "components": ["X", "Z"],
        "seeds": [1001, 1002, 1003, 1004],
        "planned_jobs": 8, "valid_jobs": 8,
        "complete": True, "d_upper": 24,
    }
    assert _summary_errors(summary, cfg, "hash-a") == []
    bad = dict(summary, matrix_hash="stale", iter_count_per_seed=10_000)
    errors = _summary_errors(bad, cfg, "hash-a")
    assert any("matrix_hash" in error for error in errors)
    assert any("iter_count_per_seed" in error for error in errors)


def test_curator_parses_fixed_profile_and_rejects_measurement_idea():
    requests = _parse_verifications([
        {"node_id": "node-x", "t": 4, "reason": "ranking"},
        {"node_id": "node-x", "t": 4, "reason": "duplicate"},
    ], "curator")
    assert len(requests) == 1
    assert requests[0].profile == "qdist_1m_xz_4seeds"

    ideas = _parse_ideas([{
        "title": "Exact distance proof",
        "level": "L1",
        "proposal": "Run CP-SAT distance proof on node-x",
    }, {
        "title": "Million-budget distance recheck",
        "level": "L1",
        "proposal": "Run QDistEvol verification on node-x",
    }], "curator", 5)
    # Not silently discarded: recorded as dropped ideas with the cause in
    # drop_reason (kept in ideas_history).
    assert [idea.status for idea in ideas] == ["dropped", "dropped"]
    assert all("verifications" in idea.drop_reason for idea in ideas)
    assert "solver-proof jobs are retired" in ideas[0].drop_reason
    # The matched fragment is recorded with the cause, so the reason is visible
    # even when the match lies beyond the 500-character truncation.
    assert all("[guard hit:" in idea.drop_reason for idea in ideas)


def test_measurement_guard_keeps_mutation_ideas_that_mention_distance():
    """Mutation/ablation proposals may legitimately say "verify ... distance";
    the guard must not drop them."""
    ideas = _parse_ideas([{
        "title": "Ablate K to verify the distance-improvement lesson",
        "level": "L3",
        "proposal": "Swap the K generators; expect the distance to improve "
                    "and verify via full evaluation.",
    }, {
        "title": "Shrink local terms",
        "level": "L1",
        "proposal": "Drop one local term per block; the distance should not "
                    "collapse and the evaluation will confirm it.",
    }], "curator", 5)
    assert [idea.status for idea in ideas] == ["queued", "queued"]


def test_curator_verification_parser_caps_at_three():
    requests = _parse_verifications([
        {"node_id": f"node-{i}", "t": i + 1, "reason": "candidate"}
        for i in range(4)
    ], "curator", cap=3)
    assert [(req.node_id, req.t) for req in requests] == [
        ("node-0", 1), ("node-1", 2), ("node-2", 3)]


def test_candidate_pool_is_deterministic_union_with_hard_exclusions(tmp_path):
    gm = GraphManager(credible_ratio=1.3)
    nodes = []
    for i, d in enumerate((20, 19, 18, 17, 16, 15, 14)):
        source = ("exact_proven" if i == 1 else
                  "qdistevol_upper_1m" if i == 4 else
                  "qdistevol_upper_escalated")
        node = _node(d=d, source=source)
        node.id = f"node-{i}"
        gm.nodes[node.id] = node
        nodes.append(node)
        if i != 3:  # node-3 is deliberately missing its scored matrix artifact
            matrix = tmp_path / node.id / "job" / "code_t4.npz"
            matrix.parent.mkdir(parents=True)
            matrix.touch()

    # node-6 enters only through MAP; node-5 enters only through parent-frequency.
    gm.elites = {("map-family", "K", 0, 8): ("node-6", gm.credible_F(nodes[6]))}
    scheduler = SimpleNamespace(lineage={
        "node-5": {"N": 12}, "node-6": {"N": 2},
    })
    existing = [
        VerificationRequest(node_id="node-2", t=4, status="queued")]

    pool = build_candidate_pool(
        gm, scheduler, existing, tmp_path, high_freq_parent_top_k=1)
    assert [item["node_id"] for item in pool] == [
        "node-0", "node-5", "node-6"]
    by_id = {item["node_id"]: item for item in pool}
    assert by_id["node-0"]["roles"] == ["global_top5"]
    assert by_id["node-5"]["roles"] == ["high_frequency_parent"]
    assert by_id["node-6"]["roles"] == ["map_champion"]
    assert all(item["t"] == 4 for item in pool)


def test_verification_prompt_window_is_bounded_stratified_and_rotating():
    gm = GraphManager(credible_ratio=1.3)
    pool = []
    for index in range(100):
        node = _node(d=14 + index % 7)
        node.id = f"node-{index:03d}"
        node.family_id = f"family-{index % 20:02d}"
        node.tags = ["K:trivial" if index % 3 else "non_normal_K"]
        row = node.evaluation.per_t[0]
        weight = 4 + index % 7
        row["overall_weight"] = weight
        row["row_wt_max"] = weight
        row["col_wt_max"] = weight
        gm.nodes[node.id] = node
        gm.eval_order.append(node.id)
        pool.append({
            "node_id": node.id, "t": 4,
            "credible_F": 100.0 - index,
            "parent_dispatch_count": 20 if index in (40, 41) else 0,
            "roles": ["map_champion"], "map_niches": [],
        })
    gm.evaluated_count = len(gm.eval_order)

    first = build_candidate_window(
        pool, gm, since_count=90, rotation_index=0, cap=60)
    repeat = build_candidate_window(
        pool, gm, since_count=90, rotation_index=0, cap=60)
    second = build_candidate_window(
        pool, gm, since_count=90, rotation_index=1, cap=60)

    assert first == repeat
    assert len(first) == len(second) == 60
    first_ids = {row["node_id"] for row in first}
    assert {f"node-{index:03d}" for index in range(15)} <= first_ids
    assert {f"node-{index:03d}" for index in range(90, 100)} <= first_ids
    assert {row["overall_weight"] for row in first} == set(range(4, 11))
    assert all(row["window_reasons"] for row in first)
    assert first_ids != {row["node_id"] for row in second}

    run = SearchRun.__new__(SearchRun)
    run.gm = gm
    run.cfg = SimpleNamespace(curator_every=25)
    run._verification_candidate_pool = lambda: pool
    _full, base_window = run._verification_prompt_candidates(90)
    base_ids = {row["node_id"] for row in base_window}
    omitted = next(row for row in pool if row["node_id"] not in base_ids)
    _full, carried = run._verification_prompt_candidates(
        90, recommendations=[{"node_id": omitted["node_id"], "t": 4}])
    by_id = {row["node_id"]: row for row in carried}
    assert len(carried) == len(base_window) + 1
    assert by_id[omitted["node_id"]]["window_reasons"] == [
        "researcher_recommendation_carryover"]


def _bare_verification_run(tmp_path):
    run = SearchRun.__new__(SearchRun)
    run.cfg = SearchConfig()
    run.run_dir = str(tmp_path)
    run._verification_path = str(tmp_path / "requests.json")
    run._verification_requests = {}
    run._verification_queue = queue.SimpleQueue()
    run._verification_results = queue.SimpleQueue()
    run._verification_lock = threading.RLock()
    run._verification_infra_strikes = 0
    run._verification_channel_down = False
    run.log = lambda _message: None
    return run


def test_backend_enforces_pool_and_persists_researcher_provenance(
        tmp_path, monkeypatch):
    run = _bare_verification_run(tmp_path)
    node = _node()
    node.id = "legal"
    run.gm = SimpleNamespace(nodes={"legal": node})
    monkeypatch.setattr(
        "bp_search.main_loop.prepare_request",
        lambda request, _run_dir, _matrices_dir: request)
    pool = [{"node_id": "legal", "t": 4,
             "roles": ["global_top5", "map_champion"]}]
    recs = [{"node_id": "legal", "t": 4, "recommendations": [
        {"researcher": "researcher_decoding", "reason": "uncertain d"}]}]

    n, rejected = run._enqueue_verification_requests(
        [VerificationRequest(node_id="outside", t=4)],
        allowed_candidates=pool, curator_mode="council",
        recommendations=recs)
    assert n == 0 and "outside current-call prompt whitelist" in rejected[0]

    request = VerificationRequest(node_id="legal", t=4)
    n, rejected = run._enqueue_verification_requests(
        [request], allowed_candidates=pool, curator_mode="council",
        recommendations=recs)
    assert n == 1 and rejected == []
    assert request.status == "queued"
    assert request.candidate_roles == ["global_top5", "map_champion"]
    assert request.researcher_recommendations == recs[0]["recommendations"]
    assert request.curator_mode == "council"


def test_three_verification_consumers_limit_code_level_concurrency(
        tmp_path, monkeypatch):
    run = _bare_verification_run(tmp_path)
    lock = threading.Lock()
    release = threading.Event()
    three_started = threading.Event()
    all_finished = threading.Event()
    state = {"active": 0, "max_active": 0, "finished": 0}

    def fake_run_request(_request, _cfg, _run_dir):
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            if state["active"] == 3:
                three_started.set()
        assert release.wait(5)
        with lock:
            state["active"] -= 1
            state["finished"] += 1
            if state["finished"] == 4:
                all_finished.set()
        return {"status": "failed", "error": "stub"}

    monkeypatch.setattr("bp_search.main_loop.run_request", fake_run_request)
    for i in range(4):
        request = VerificationRequest(id=f"verify-{i}", node_id=f"node-{i}",
                                      t=4, status="queued")
        run._verification_requests[request.id] = request
        run._verification_queue.put(request.id)
    threads = [
        threading.Thread(target=run._verification_worker, daemon=True)
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()

    assert three_started.wait(3)
    time.sleep(0.05)
    assert state["max_active"] == 3
    assert sum(req.status == "running"
               for req in run._verification_requests.values()) == 3
    assert sum(req.status == "queued"
               for req in run._verification_requests.values()) == 1
    release.set()
    assert all_finished.wait(3)
    assert state["max_active"] == 3


def test_qdist_upper_writeback_is_monotone_and_upgrades_source():
    gm = GraphManager(credible_ratio=1.3)
    node = _node(d=38)
    gm.nodes[node.id] = node
    gm._recompute_archive()
    credible_before = gm.credible_F(node)
    metadata = {
        "profile": "qdist_1m_xz_4seeds", "status": "complete",
        "witness_valid": True, "iter_count_per_seed": 1_000_000,
        "gen_count": 10_000, "valid_jobs": 8, "planned_jobs": 8,
    }

    assert gm.apply_distance_upper_bound(
        node.id, 4, 30, "qdistevol_upper_1m", metadata)
    row = node.evaluation.per_t[0]
    assert row["d_probe"] == 30
    assert row["d_source"] == "qdistevol_upper_1m"
    assert row["distance_verification"]["valid_jobs"] == 8
    # Provenance does not relax the cap; a tighter upper bound must not raise
    # the credible score.
    assert gm.credible_F(node) <= credible_before + 1e-12

    # A looser upper bound must not overwrite an existing witness.
    assert not gm.apply_distance_upper_bound(
        node.id, 4, 34, "qdistevol_upper_1m", metadata)
    assert row["d_probe"] == 30

    # A lower-provenance result with the same d must not downgrade a complete
    # 1M result.
    assert not gm.apply_distance_upper_bound(
        node.id, 4, 30, "qdistevol_upper_1m_partial",
        dict(metadata, status="partial", valid_jobs=4))
    assert row["d_source"] == "qdistevol_upper_1m"


def test_historical_exact_is_never_overwritten():
    gm = GraphManager()
    node = _node(d=20, source="exact_proven")
    gm.nodes[node.id] = node
    gm._recompute_archive()
    assert not gm.apply_distance_upper_bound(
        node.id, 4, 18, "qdistevol_upper_1m", {"witness_valid": True})
    assert node.evaluation.per_t[0]["d_source"] == "exact_proven"


def test_lesson_distance_evidence_is_derived_from_node():
    gm = GraphManager()
    node = _node(d=30)
    gm.nodes[node.id] = node
    gm._recompute_archive()
    gm.apply_distance_upper_bound(
        node.id, 4, 24, "qdistevol_upper_1m", {
            "profile": "qdist_1m_xz_4seeds", "status": "complete",
            "witness_valid": True, "iter_count_per_seed": 1_000_000,
            "gen_count": 10_000, "valid_jobs": 8, "planned_jobs": 8,
        })
    lesson = Lesson(statement="the 1M budget tightened the upper bound to 24",
                    evidence=[node.id])
    gm.write_lessons([lesson])
    item = lesson.distance_evidence[0]
    assert item["distance_source"] == "qdistevol_upper_1m"
    assert item["d_upper"] == 24 and item["is_upper_bound"] is True
    assert item["witness_valid"] is True
    assert item["iter_count_per_seed"] == 1_000_000
    assert lesson.distance_source == "qdistevol_upper_1m"
    assert lesson.is_exact is False and lesson.is_upper_bound is True


def test_exact_language_requires_all_support_evidence_to_be_historical_exact():
    gm = GraphManager()
    upper = _node(d=24)
    exact = _node(d=20, source="exact_proven")
    gm.nodes[upper.id] = upper
    gm.nodes[exact.id] = exact
    gm._recompute_archive()

    invalid = Lesson(statement="distance d=24 is exact-confirmed",
                     evidence=[upper.id])
    gm.write_lessons([invalid])
    assert invalid.claim_validation["valid"] is False
    assert invalid.is_upper_bound is True

    valid = Lesson(statement="distance d=20 is exact-confirmed",
                   evidence=[exact.id])
    gm.write_lessons([valid])
    assert valid.claim_validation["valid"] is True
    assert valid.distance_source == "exact_proven"
    assert valid.is_exact is True and valid.is_upper_bound is False


# --------------------------------------------------------------------------- #
# Failure back-off: failed requests are cooled down and capped so that the    #
# same failing candidate is not requested again and again.                     #
# --------------------------------------------------------------------------- #
def _failed_request(node_id, failed_at):
    req = VerificationRequest(node_id=node_id, t=4, status="failed")
    req.failed_at_count = failed_at
    req.error = f"qdist runner exit=1; stderr= ({node_id})"
    return req


def test_failed_at_count_roundtrips():
    loaded = VerificationRequest.from_dict(_failed_request("node-9", 42).to_dict())
    assert loaded.failed_at_count == 42 and loaded.status == "failed"
    # Older ledgers lack the field -> None (no cooldown; still counts towards
    # consecutive failures).
    legacy = VerificationRequest.from_dict(
        {**VerificationRequest(node_id="node-8", t=4).to_dict(),
         "failed_at_count": None})
    assert legacy.failed_at_count is None


def test_candidate_pool_applies_failure_cooldown_and_permanent_cap(tmp_path):
    from bp_search.qdist_verification import failed_verification_notes
    gm = GraphManager(credible_ratio=1.3)
    for i, d in enumerate((20, 19, 18)):
        node = _node(d=d)
        node.id = f"node-{i}"
        gm.nodes[node.id] = node
        matrix = tmp_path / node.id / "job" / "code_t4.npz"
        matrix.parent.mkdir(parents=True)
        matrix.touch()
    scheduler = SimpleNamespace(lineage={})
    requests = [
        _failed_request("node-0", 100), _failed_request("node-0", 130),
        _failed_request("node-0", 160),                  # 3 failures -> removed for good
        _failed_request("node-1", 130),                  # cooling down (160-130 < 50)
    ]

    pool = build_candidate_pool(
        gm, scheduler, requests, tmp_path,
        evaluated_count=160, max_attempts=3, failure_cooldown=50)
    ids = [item["node_id"] for item in pool]
    assert "node-0" not in ids and "node-1" not in ids and "node-2" in ids

    # After the cooldown node-1 is back in the pool; node-0 stays out (failure cap).
    pool2 = build_candidate_pool(
        gm, scheduler, requests, tmp_path,
        evaluated_count=190, max_attempts=3, failure_cooldown=50)
    ids2 = [item["node_id"] for item in pool2]
    assert "node-1" in ids2 and "node-0" not in ids2

    # Pairs removed after repeated failures go to digest.verification_failures
    # with the last error and a "do not recommend" note.
    notes = failed_verification_notes(requests, 3)
    assert [(n["node_id"], n["failed_attempts"]) for n in notes] == [("node-0", 3)]
    assert "do NOT recommend" in notes[0]["note"]
    assert "exit=1" in notes[0]["last_error"]

    # Both limits at 0 disable the back-off (node-0 and node-1 stay in the pool).
    pool3 = build_candidate_pool(gm, scheduler, requests, tmp_path)
    assert {"node-0", "node-1", "node-2"} <= {i["node_id"] for i in pool3}


def test_infra_failure_breaker_pauses_channel(tmp_path):
    run = _bare_verification_run(tmp_path)
    run.cfg.qdist_verification_infra_breaker = 3
    run.cfg.qdist_verification_max_attempts = 3
    run.gm = SimpleNamespace(evaluated_count=7)
    run._verification_infra_strikes = 0
    run._verification_channel_down = False
    logs = []
    run.log = logs.append

    infra = {"error": "qdist runner exit=1; stderr=", "elapsed_seconds": 18.0}
    for i in range(3):
        req = VerificationRequest(node_id=f"node-{i}", t=4, status="failed")
        run._verification_requests[req.id] = req
        run._note_verification_failure(req, infra)
    assert run._verification_channel_down is True
    assert any("channel breaker tripped" in m for m in logs)

    # A numerical failure (after a full run) is not an instant infrastructure
    # failure and resets the strike counter.
    run._verification_channel_down = False
    run._verification_infra_strikes = 2
    run._note_verification_failure(
        VerificationRequest(node_id="node-x", t=4, status="failed"),
        {"error": "qdist result/profile mismatch: seeds", "elapsed_seconds": 4000.0})
    assert run._verification_infra_strikes == 0
    assert run._verification_channel_down is False


def test_third_strike_is_announced_loudly(tmp_path):
    run = _bare_verification_run(tmp_path)
    run.cfg.qdist_verification_max_attempts = 3
    run.cfg.qdist_verification_infra_breaker = 0     # test only the repeated-failure warning
    run.gm = SimpleNamespace(evaluated_count=9)
    run._verification_infra_strikes = 0
    run._verification_channel_down = False
    logs = []
    run.log = logs.append
    for at in (1, 2, 3):
        req = _failed_request("node-0", at)
        run._verification_requests[req.id] = req
    run._note_verification_failure(
        run._verification_requests[list(run._verification_requests)[-1]],
        {"error": "boom", "elapsed_seconds": 10.0})
    assert any("failed 3 times in a row" in m and "node-0" in m for m in logs)


# --------------------------------------------------------------------------- #
# Measurement-only guard: regression corpus of proposals the guard must keep.  #
# --------------------------------------------------------------------------- #
def test_measurement_guard_false_positive_corpus():
    """Six kinds of construction proposals that a naive guard would drop as
    measurement-only; all of them must pass."""
    survivors = [
        # 1) Construction proposal citing the parent's exact_proven evidence
        #    (contains 'exact_proven distance').
        {"title": "BB/GB A-B exponent + mixed-monomial search on the "
                  "exact-proven [[288,24,16]] abelian node",
         "proposal": "Mutate the A/B blocks while keeping the exact_proven "
                     "distance-16 anchor as parent; sweep mixed monomials."},
        # 2) Non-solvable host PSL(2,7) whose text mentions distance measurement
        #    in passing.
        {"title": "First non-solvable host in the registry: PSL(2,7) at n=336",
         "proposal": "Register H(t) = PSL(2,7) x Z_t with K = Z_t, 4+4 local "
                     "terms, weight 8. After construction the distance measure "
                     "will follow the standard pipeline."},
        # 3) Resubmission quoting an earlier drop reason (must not re-trigger
        #    the guard).
        {"title": "Frobenius/Singer host Q = Z_31 : Z_5 (resubmission)",
         "proposal": "Previous attempt was dropped as a 'measurement-only "
                     "distance request'. This is a construction proposal: build "
                     "the semidirect product host and register the family."},
        # 4) Upper-case adverb 'EXACTLY' (must not match the exact-proof branch).
        {"title": "M_27 x Z_7 k-ladder at pinned t=7",
         "proposal": "Enumerate the reachable k spectrum EXACTLY, i.e. "
                     "score-PINNED: every distance row inherits the ladder via "
                     "subgroup swaps in K1."},
        # 5) 'measured distance' used descriptively, in the past tense.
        {"title": "Spend the largest wasted d surplus on rate",
         "proposal": "node-0a1b2c3d4e5f has measured distance far above the "
                     "credible cap; trade it for k by mutating the B block "
                     "generators."},
        # 6) 'rung' contains 'run' (purely lexical false positive).
        {"title": "Climb the t ladder one rung",
         "proposal": "Move one rung up the t ladder for the dihedral family; "
                     "distance behaviour should follow the girth trend."},
    ]
    ideas = _parse_ideas(survivors, "council", 10)
    assert [idea.status for idea in ideas] == ["queued"] * len(survivors)


def test_measurement_guard_still_blocks_pure_distance_jobs():
    """Pure measurement or exact-proof requests without construction content are
    still dropped, and the drop reason itself contains no trigger words."""
    from bp_search.llm.curator import _EXACT_JOB_RE, _MEASUREMENT_JOB_RE
    doomed = [
        {"title": "Re-run QDistEvol at 1M on the champion",
         "proposal": "rerun QDistEvol with iter_count=10^6 on "
                     "node-1b2c3d4e5f60 t=6; the d=24 upper bound is suspect."},
        {"title": "确认冠军码距",
         "proposal": "对 node-2c3d4e5f6071 t=6 重跑 QDistEvol，把距离上界收紧。"},
        {"title": "Prove the record",
         "proposal": "compute the exact distance of node-2c3d4e5f6071 with "
                     "MILP; we need a proof."},
    ]
    ideas = _parse_ideas(doomed, "curator", 10)
    assert all(idea.status == "dropped" for idea in ideas)
    assert all("verifications" in idea.drop_reason for idea in ideas)
    assert all("[guard hit:" in idea.drop_reason for idea in ideas)
    assert "solver-proof jobs are retired" in ideas[2].drop_reason
    # The reason text (without the matched fragment) matches neither guard
    # regex, so quoting it cannot create a new hit.
    for idea in ideas:
        reason_body = idea.drop_reason.split("[guard hit:")[0]
        assert _EXACT_JOB_RE.search(reason_body) is None
        assert _MEASUREMENT_JOB_RE.search(reason_body) is None
