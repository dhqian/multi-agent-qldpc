"""Public seed matrices, the fixed-rotation scheduler option and run bookkeeping."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bp_search.config import SearchConfig
from bp_search.main_loop import JobResult, SearchRun
from bp_search.models import Evaluation, Node, TaskUnit, VerificationRequest
from bp_search.repair import Repair
from bp_search.scheduler import Scheduler
from bp_search.public_seed_matrices import build_public_seed_matrix


def _node(node_id, weight, score, *, seed=True):
    return Node(
        id=node_id, task_kind=("seed" if seed else "auto_refine"),
        evaluation=Evaluation(
            per_t=[{"t": 1, "n": 100, "k": 2, "overall_weight": weight,
                    "scored": True}],
            F_family=score, champion_t=1))


class _GM:
    evaluated_count = 5
    elites = {}

    def __init__(self, nodes):
        self.nodes = {node.id: node for node in nodes}

    def evaluated_nodes(self):
        return list(self.nodes.values())

    @staticmethod
    def credible_F(node):
        return node.F


def test_fixed_public_seed_matrices_recompute_expected_parameters():
    from qec_score.gf2 import css_check_commute, css_params
    from qec_score.weights import css_weight_report

    expected = {
        "w7_cover_248_10": (248, 10, 7),
        "w8_cover_306_22": (306, 22, 8),
        "w9_tricycle_180_12": (180, 12, 9),
    }
    for name, wanted in expected.items():
        Hx, Hz = build_public_seed_matrix(name, 1)
        n, k, _rx, _rz = css_params(Hx, Hz)
        assert css_check_commute(Hx, Hz)
        assert (n, k, css_weight_report(Hx, Hz)["overall_weight"]) == wanted


def test_fixed_public_matrix_adapter_is_reserved_for_initial_seeds():
    repair = Repair(object())
    result = repair.check(
        {"construction_adapter": "fixed_public_matrix"},
        "def build_matrices(t):\n    return None, None\n")
    assert not result.passed
    assert result.failure_reason == "repair_reject"
    assert "initial seed catalog" in result.notes[0]


def test_simple_scheduler_uses_fixed_weight_and_level_rotation():
    seeds = [_node(f"seed-w{w}", w, float(w)) for w in range(6, 11)]
    # Two legal new w6 nodes tie; stable id must win over both insertion order and seed.
    seeds += [_node("node-b", 6, 99.0, seed=False),
              _node("node-a", 6, 99.0, seed=False)]
    scheduler = Scheduler(
        _GM(seeds), auto_parent_weights=(6, 7, 8, 9, 10),
        mode="fixed_rotation")
    tasks = [scheduler.select() for _ in range(10)]
    assert [task.level for task in tasks] == ["L1"] * 5 + ["L2"] * 5
    assert [Scheduler._champion_weight(task.parents[0]) for task in tasks] == (
        [6, 7, 8, 9, 10] * 2)
    assert tasks[0].parents[0].id == "node-a"
    assert all(task.kind == "auto_refine" and task.idea is None for task in tasks)


def test_simple_checkpoint_selects_highest_credible_candidate():
    run = SearchRun.__new__(SearchRun)
    pool = [
        {"node_id": "node-b", "t": 2, "credible_F": 5.0},
        {"node_id": "node-a", "t": 1, "credible_F": 5.0},
        {"node_id": "node-c", "t": 3, "credible_F": 4.0},
    ]
    run._verification_candidate_pool = lambda: pool
    captured = {}

    def enqueue(requests, **kwargs):
        captured["requests"] = requests
        captured["kwargs"] = kwargs
        return 1, []

    run._enqueue_verification_requests = enqueue
    run._audit_verification_decision = lambda *args, **kwargs: None
    run._run_simple_verification_checkpoint()
    request = captured["requests"][0]
    assert (request.node_id, request.t, request.source) == (
        "node-a", 1, "simple_checkpoint")


def test_failure_record_links_task_and_call(tmp_path):
    run = SearchRun.__new__(SearchRun)
    run.run_dir = str(tmp_path)
    task = TaskUnit(kind="auto_refine", level="L1", parents=[])
    run._persist_failure(JobResult(
        task, None, None, None, None, error="boom", call_id="call-test"))
    record = json.loads((tmp_path / "failures.jsonl").read_text(encoding="utf-8"))
    assert record["task_id"] == task.id
    assert record["call_id"] == "call-test"


def test_verification_completion_requires_terminal_pair_states():
    run = SearchRun.__new__(SearchRun)
    run._verification_lock = __import__("threading").RLock()
    run._verification_channel_down = False
    run.cfg = SimpleNamespace(qdist_verification_max_attempts=3)
    failed = [VerificationRequest(node_id="n1", t=1, status="failed")
              for _ in range(3)]
    queued = VerificationRequest(node_id="n2", t=2, status="queued")
    run._verification_requests = {r.id: r for r in [*failed, queued]}
    state = run._verification_completion_state()
    assert state["terminal_pair_count"] == 1
    assert not state["all_terminal"] and state["pending_pairs"][0]["node_id"] == "n2"
    queued.status = "partial"
    assert run._verification_completion_state()["all_terminal"]


def test_normal_completion_requires_budget_and_clean_verification_terminal_state():
    clean = {"all_terminal": True, "channel_down": False}
    assert SearchRun._is_normal_completion(600, 600, clean)
    assert not SearchRun._is_normal_completion(599, 600, clean)
    assert not SearchRun._is_normal_completion(
        600, 600, {"all_terminal": False, "channel_down": False})
    assert not SearchRun._is_normal_completion(
        600, 600, {"all_terminal": True, "channel_down": True})


def test_agent_protocol_rejects_multiple_result_messages(monkeypatch):
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk.types import ResultMessage
    from bp_search.llm.agent_client import ClaudeAgentClient
    from bp_search.llm.client import LLMError

    result = ResultMessage(
        subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
        num_turns=1, session_id="s", total_cost_usd=0.0)
    client = ClaudeAgentClient(max_attempts=2, retry_backoff_s=0)

    async def polluted(*_args, **_kwargs):
        return result, [], ["{}"], 1, 2

    monkeypatch.setattr(client, "_arun_guarded", polluted)
    with pytest.raises(LLMError, match="protocol contamination"):
        client.run_role(system="s", user="u", model="m")
