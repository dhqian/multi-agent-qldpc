"""The controlled comparison (Methods): frozen configurations, preflight and both arms.

complete = the complete system (experiment_mode full), simplified = the simplified system
(experiment_mode simple). The frozen configurations differ only in campaign and
experiment_mode; five public seeds, no seeded lessons, rng_seed 42/43/44 only. Fully
offline (cheap scoring and canned LLM replies).
"""
import dataclasses
import json
from pathlib import Path

import pytest

from bp_search import run_manifest
from bp_search.config import SearchConfig
from bp_search.main_loop import SearchRun
from bp_search.run_manifest import (
    COMPARISON_FROZEN_CONFIGS,
    COMPARISON_MODES,
    COMPARISON_PINNED_DEPENDENCIES,
    check_comparison_dependencies,
    formal_campaign,
    sha256_file,
    validate_formal_comparison_config,
    write_immutable_manifest,
)
from bp_search.scheduler import Scheduler
from bp_search.seeds import set_seeds_set

from tests.test_public_seeds_and_simple_mode import _GM, _node

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"complete": ROOT / "configs" / "comparison_complete.toml",
           "simplified": ROOT / "configs" / "comparison_simplified.toml"}
DISCOVERY = ROOT / "configs" / "discovery.toml"


@pytest.fixture(autouse=True)
def restore_seed_set():
    try:
        yield
    finally:
        set_seeds_set("public")             # SearchRun / write_immutable_manifest switch the seed set


def load(name, **changes):
    cfg = SearchConfig.from_toml(str(CONFIGS[name]))
    return dataclasses.replace(cfg, **{"rng_seed": 43, **changes})


@pytest.fixture
def no_runtime_checks(monkeypatch):
    """The local SDK may not be the pinned 0.2.160, so manifest tests skip the
    dependency-version and agent-runtime checks."""
    monkeypatch.setattr(run_manifest, "check_comparison_dependencies",
                        lambda label: None)
    monkeypatch.setattr("bp_search.llm.agent_client.check_agent_runtime",
                        lambda builtin_tools: None)


# --------------------------------------------------------------------------- #
# Frozen configurations                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("campaign", ["complete", "simplified"])
def test_frozen_config_hash_and_line_endings(campaign):
    path, digest = COMPARISON_FROZEN_CONFIGS[campaign]
    assert path == CONFIGS[campaign]
    assert sha256_file(path) == digest
    assert b"\r\n" not in path.read_bytes()
    cfg = SearchConfig.from_toml(str(path))
    assert cfg.campaign == campaign and formal_campaign(cfg) == campaign
    assert cfg.experiment_mode == COMPARISON_MODES[campaign]
    assert cfg.rng_seed == 0            # must be given explicitly: --set rng_seed=42/43/44


def test_full_and_simple_differ_only_in_campaign_and_mode():
    full, simple = load("complete").to_dict(), load("simplified").to_dict()
    assert (full.pop("campaign"), simple.pop("campaign")) == ("complete", "simplified")
    assert (full.pop("experiment_mode"), simple.pop("experiment_mode")) == (
        "full", "simple")
    assert full == simple
    left = CONFIGS["complete"].read_text(encoding="utf-8").splitlines()
    right = CONFIGS["simplified"].read_text(encoding="utf-8").splitlines()
    assert len(left) == len(right)
    changed = [(a, b) for a, b in zip(left, right) if a != b]
    assert changed[1:] == [('campaign = "complete"', 'campaign = "simplified"'),
                       ('experiment_mode = "full"', 'experiment_mode = "simple"')]


# Every difference between the complete-system comparison arm and the discovery template
# (comparison value, discovery value).
DECLARED_DISCOVERY_CHANGES = {
    "campaign": ("complete", ""),
    "max_candidates": (305, 2000),
    "max_hours": (120.0, 300.0),
    "rng_seed": (43, 42),
    "formal_one_shot": (True, False),
    "agent_builtin_web": (False, True),
    "qdist_verification_requests_per_curator": (1, 3),
    "researcher_web_enabled": (False, True),
    "researcher_exa_enabled": (False, True),
}


def test_discovery_differs_from_the_complete_arm_only_as_declared():
    ours = load("complete").to_dict()
    discovery = SearchConfig.from_toml(str(DISCOVERY)).to_dict()
    diff = {key: (ours[key], discovery.get(key)) for key in ours
            if ours[key] != discovery.get(key)}
    assert diff == DECLARED_DISCOVERY_CHANGES
    assert (ours["worker_model"], ours["curator_model"], ours["researcher_model"]) == (
        "claude-sonnet-5", "claude-fable-5", "claude-fable-5")
    assert (ours["worker_max_turns"], ours["worker_max_budget_usd"]) == (40, 6.0)
    assert (ours["score_d_cap"], ours["auto_weight_quota"], ours["kpush_enabled"]) == (
        0.0, {}, False)


@pytest.mark.parametrize("campaign", ["complete", "simplified"])
def test_preflight_accepts_the_three_replicate_seeds_only(campaign):
    for seed in (42, 43, 44):
        validate_formal_comparison_config(load(campaign, rng_seed=seed))
    for seed in (0, 41, 45):
        with pytest.raises(ValueError, match=r"rng_seed=.*--set rng_seed"):
            validate_formal_comparison_config(load(campaign, rng_seed=seed))


@pytest.mark.parametrize("campaign,changes,needle", [
    ("complete", {"experiment_mode": "simple"}, "experiment_mode="),
    ("simplified", {"experiment_mode": "full"}, "experiment_mode="),
    ("complete", {"campaign": "discovery"}, "campaign="),
    ("complete", {"max_candidates": 600}, "max_candidates="),
    ("complete", {"max_hours": 300.0}, "max_hours="),
    ("complete", {"worker_model": "another-model"}, "worker_model="),
    ("complete", {"curator_model": "another-model"}, "curator_model="),
    ("simplified", {"researcher_model": "another-model"}, "researcher_model="),
    ("complete", {"researcher_max_turns": 16}, "researcher_max_turns="),
    ("complete", {"researcher_web_enabled": True}, "researcher_web_enabled="),
    ("complete", {"seed_lessons_path": "seed_lessons.json"}, "seed_lessons_path="),
    ("complete", {"seeds_set": "none"}, "seeds_set="),
    ("complete", {"score_d_cap": 19.0}, "score_d_cap="),
    ("complete", {"weight_class_objective": False}, "weight_class_objective="),
    ("simplified", {"weight_class_objective": False}, "weight_class_objective="),
    ("complete", {"kpush_enabled": True}, "kpush_enabled="),
    ("complete", {"auto_weight_quota": {6: 0.25}}, "auto_weight_quota="),
    ("complete", {"worker_max_turns": 100}, "worker_max_turns="),
    ("simplified", {"worker_max_budget_usd": 40.0}, "worker_max_budget_usd="),
    ("complete", {"agent_builtin_tools": False}, "agent_builtin_tools="),
    ("simplified", {"agent_builtin_tools": False}, "agent_builtin_tools="),
    ("complete", {"agent_builtin_roles": ()}, "agent_builtin_roles="),
    ("simplified", {"agent_builtin_roles": ("worker", "curator", "researcher")},
     "agent_builtin_roles="),
    ("complete", {"agent_builtin_web": True}, "agent_builtin_web="),
    ("complete", {"qdist_verification_requests_per_curator": 3},
     "qdist_verification_requests_per_curator="),
    ("complete", {"council_every": 40}, "council_every="),
    ("simplified", {"n_window": [40, 900]}, "n_window="),
    ("simplified", {"auto_parent_weights": [4, 5, 6, 7, 8, 9, 10]},
     "auto_parent_weights="),
])
def test_preflight_rejects_protocol_deviations(campaign, changes, needle):
    with pytest.raises(ValueError, match="preflight failed") as info:
        validate_formal_comparison_config(load(campaign, **changes))
    assert needle in str(info.value)


def test_preflight_checks_the_evaluator_config(tmp_path, monkeypatch):
    text = (ROOT / "config.toml").read_text(encoding="utf-8")
    assert "max_overall_weight = 10 " in text
    (tmp_path / "config.toml").write_text(
        text.replace("max_overall_weight = 10 ", "max_overall_weight = 12 "),
        encoding="utf-8")
    monkeypatch.setattr(run_manifest, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="eval max_overall_weight=12"):
        validate_formal_comparison_config(load("complete"))


def test_pinned_dependencies_match_requirements_file():
    lines = (ROOT / "requirements.txt").read_text(
        encoding="utf-8").splitlines()
    pins = dict(line.split("==") for line in lines
                if line.strip() and not line.startswith("#"))
    assert pins == COMPARISON_PINNED_DEPENDENCIES
    assert pins["claude-agent-sdk"] == "0.2.160"


def test_dependency_check_names_every_mismatch(monkeypatch):
    fake = dict(COMPARISON_PINNED_DEPENDENCIES, ldpc="2.3.7")
    fake["claude-agent-sdk"] = "0.2.137"
    monkeypatch.setattr(run_manifest, "_dependency_versions", lambda: fake)
    with pytest.raises(ValueError, match="requirements.txt") as info:
        check_comparison_dependencies("Complete")
    assert "ldpc==2.3.7" in str(info.value)
    assert "claude-agent-sdk==0.2.137" in str(info.value)
    assert "numpy" not in str(info.value)


# --------------------------------------------------------------------------- #
# manifest                                                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("campaign", ["complete", "simplified"])
def test_manifest_records_public_seeds_and_no_lessons(tmp_path, no_runtime_checks,
                                                      campaign):
    cfg = load(campaign, rng_seed=44)
    path = write_immutable_manifest(cfg, tmp_path / "run",
                                    config_path=str(CONFIGS[campaign]),
                                    invocation={"override_keys": ["rng_seed"]})
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["run_id"].startswith(campaign + "-")
    assert manifest["experiment_mode"] == COMPARISON_MODES[campaign]
    assert manifest["effective_config"]["campaign"] == campaign
    assert manifest["effective_config"]["rng_seed"] == 44
    assert manifest["seed_lessons"] is None
    assert len(manifest["seed_catalog"]) == 5
    assert manifest["config_source"]["sha256"] == COMPARISON_FROZEN_CONFIGS[campaign][1]
    assert [a["name"] for a in manifest["public_seed_artifacts"]] == [
        "w7_cover_248_10", "w8_cover_306_22"]
    with pytest.raises(FileExistsError):
        write_immutable_manifest(cfg, tmp_path / "run",
                                 config_path=str(CONFIGS[campaign]), invocation={})


def test_manifest_rejects_copied_config_and_missing_seed(tmp_path, no_runtime_checks):
    copy = tmp_path / "comparison_complete.toml"
    copy.write_bytes(CONFIGS["complete"].read_bytes())
    with pytest.raises(ValueError, match="must use the frozen config"):
        write_immutable_manifest(load("complete"), tmp_path / "a",
                                 config_path=str(copy), invocation={})
    with pytest.raises(ValueError, match="rng_seed"):
        write_immutable_manifest(load("complete", rng_seed=0), tmp_path / "b",
                                 config_path=str(CONFIGS["complete"]), invocation={})
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


@pytest.mark.parametrize("campaign", ["complete", "simplified"])
@pytest.mark.parametrize("extra", [
    [],                                  # no rng_seed given (0 in the config)
    ["--set", "rng_seed=45"],
    ["--set", "rng_seed=43", "--set", "max_candidates=10"],
    ["--set", "rng_seed=43", "--resume"],
    ["--set", "rng_seed=43", "--budget", "10"],
])
def test_formal_cli_rejects_before_creating_run_dir(tmp_path, campaign, extra):
    from run_search import main

    run_dir = tmp_path / "must-not-start"
    argv = ["--config", str(CONFIGS[campaign]), "--run-dir", str(run_dir), *extra]
    assert main(argv) == 2
    assert not run_dir.exists()


# --------------------------------------------------------------------------- #
# Runtime behaviour of the two arms (full / simple)                            #
# --------------------------------------------------------------------------- #
class _Stub:
    def run_role(self, *, system, user, model, role="generic", **_kw):
        return "{}"


def _run(tmp_path, campaign):
    cfg = load(campaign, scoring_backend="cheap", formal_one_shot=False)
    return SearchRun(cfg, str(tmp_path / "run"), llm_client=_Stub())


@pytest.mark.parametrize("campaign,expected", [
    ("complete", ("adaptive", ["curator", "council"])),
    ("simplified", ("adaptive", ["simple_checkpoint"])),
])
def test_slow_loops_follow_experiment_mode(tmp_path, campaign, expected):
    run = _run(tmp_path, campaign)
    try:
        calls = []
        run._run_curator = lambda since: calls.append("curator")
        run._launch_council = lambda why, since: calls.append("council")
        run._run_simple_verification_checkpoint = (
            lambda: calls.append("simple_checkpoint"))
        run._last_curator_at, run._last_council_at = -25, -50
        run._maybe_slow_loops()
        assert (run.scheduler.mode, calls) == expected
    finally:
        run._log_file.close()


def test_only_curator_and_researcher_get_offline_builtin_tools(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import bp_search.main_loop as ml
    from bp_search.llm import agent_client as ac

    made = {}

    def fake_make_client(provider, **kwargs):
        made.update(kwargs)
        return _Stub()

    monkeypatch.setattr(ml, "make_client", fake_make_client)
    run = SearchRun(load("complete", scoring_backend="cheap", formal_one_shot=False),
                    str(tmp_path / "run"))
    run._log_file.close()
    flags = {k: made[k] for k in ("builtin_tools", "builtin_roles", "builtin_web")}
    assert flags == {"builtin_tools": True, "builtin_roles": ("curator", "researcher"),
                     "builtin_web": False}

    captured = {}

    def fake_run(coro):
        coro.close()
        return SimpleNamespace(result="{}", is_error=False), [], [], 1, 1

    monkeypatch.setattr(ac, "check_agent_runtime", lambda builtin_tools: {})
    monkeypatch.setattr(ac, "ClaudeAgentOptions", lambda **kw: captured.update(kw))
    monkeypatch.setattr(ac.asyncio, "run", fake_run)
    client = ac.ClaudeAgentClient(max_attempts=1, **flags,
                                  log_path=str(tmp_path / "run" / "llm_calls.jsonl"))
    # worker: MCP tools only; all built-in and web tools are disabled.
    client.run_role(system="s", user="u", model="m", role="worker")
    assert captured["tools"] == [] and "cwd" not in captured
    assert {"Bash", "Read", "WebSearch", "WebFetch"} <= set(captured["disallowed_tools"])
    assert captured["system_prompt"] == "s"
    # curator/researcher: Bash/Read etc. allowed, but no web tools and the Bash
    # sandbox has no network access.
    for role in ("curator_summarize", "curator_synthesize", "researcher_group_theory"):
        client.run_role(system="s", user="u", model="m", role=role)
        assert {"Bash", "Read", "Write"} <= set(captured["tools"])
        assert not {"WebSearch", "WebFetch"} & set(captured["tools"] + captured["allowed_tools"])
        assert {"WebSearch", "WebFetch"} <= set(captured["disallowed_tools"])
        network = json.loads(captured["settings"])["sandbox"]["network"]
        assert network["allowedDomains"] == [] and network["strictAllowlist"] is True
        assert "There is no internet access" in captured["system_prompt"]
        assert "WebSearch, WebFetch" not in captured["system_prompt"]
    with pytest.raises(ValueError, match="unknown roles"):
        SearchConfig.from_dict({"agent_builtin_roles": ["council"]})


def test_simple_arm_uses_the_full_scheduler_without_ideas(tmp_path):
    """Both arms use the same adaptive scheduler; the simplified arm only lacks
    a source of ideas and lessons."""
    picks = {}
    for campaign in ("complete", "simplified"):
        run = _run(tmp_path / campaign, campaign)
        try:
            run.seed()
            assert run.gm.evaluated_count == 5 and run.gm.lessons == {}
            assert run.scheduler.mode == "adaptive"
            tasks = [run.scheduler.select() for _ in range(12)]
            assert all(t.kind == "auto_refine" and t.idea is None for t in tasks)
            picks[campaign] = [(t.parents[0].id, t.level) for t in tasks]
        finally:
            run._log_file.close()
    # Same rng_seed, same seeds, empty idea queue -> identical dispatch sequences.
    assert picks["complete"] == picks["simplified"]


def test_rate_limit_undo_reissues_the_same_rotation_slot(tmp_path):
    seeds = [_node(f"seed-w{w}", w, float(w)) for w in range(6, 11)]
    gm = _GM(seeds)
    s = Scheduler(gm, auto_parent_weights=(6, 7, 8, 9, 10),
                  mode="fixed_rotation", run_dir=str(tmp_path))
    slot = lambda t: (Scheduler._champion_weight(t.parents[0]), t.level)  # noqa: E731
    first = [s.select() for _ in range(4)]          # 4 in parallel: w6..w9 L1 in flight
    s.undo_dispatch(first[1])                       # w7 L1 lost to a rate limit
    assert s.rotation_retry == [[7, "L1"]] and s.dispatched_total == 3
    assert [slot(s.select()) for _ in range(3)] == [(7, "L1"), (10, "L1"), (6, "L2")]
    assert s.rotation_cursor == 6 and s.rotation_retry == []
    # An undone slot survives a resume.
    s.undo_dispatch(first[2])
    resumed = Scheduler(gm, auto_parent_weights=(6, 7, 8, 9, 10),
                        mode="fixed_rotation", run_dir=str(tmp_path))
    assert resumed.load()
    assert (resumed.rotation_cursor, resumed.rotation_retry) == (6, [[8, "L1"]])
    assert [slot(resumed.select()) for _ in range(2)] == [(8, "L1"), (7, "L2")]
