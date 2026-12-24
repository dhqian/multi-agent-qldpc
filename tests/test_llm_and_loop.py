"""Tests for the LLM layer (JSON extraction, Worker, Curator and Council
parsing) and seed health checks. No LLM is called; fully offline.

Tests that need canned LLM replies use the minimal in-file _StubClient, which
implements the LLMClient protocol.
"""
import json

import pytest

from bp_search.llm.client import LLMError, extract_json
from bp_search.llm.council import EXPERTS, ResearcherCouncil
from bp_search.llm.curator import Curator
from bp_search.llm.worker import Worker
from bp_search.models import Lesson, TaskUnit
from bp_search.seeds import initial_seeds, seed_bp_dihedral


class _StubClient:
    """Minimal LLMClient for tests: returns canned text per role."""

    def __init__(self, canned: dict):
        self.canned = canned

    def run_role(self, *, system, user, model, role="generic",
                 allowed_tools=None, max_turns=6, max_budget_usd=None,
                 effort=None, **_kw):
        return self.canned.get(role, "{}")


# --------------------------------------------------------------------------- #
# JSON extraction                                                              #
# --------------------------------------------------------------------------- #
def test_extract_json_variants():
    assert extract_json('preface\n```json\n{"a": 1}\n```\nafterword') == {"a": 1}
    assert extract_json('no fence {"a": {"b": [1, 2]}} tail') == {"a": {"b": [1, 2]}}
    assert extract_json('[{"x": "y"}]') == [{"x": "y"}]
    assert extract_json('with a string {"s": "has } brace"} ok') == {"s": "has } brace"}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_extract_json_skips_other_language_fences_and_prefers_last_json():
    # The closing ``` of a ```python block must not pair with the opening of a
    # later ```json block (a naive regex would pick up [] from the Python code).
    reply = ('I checked it:\n```python\nK = []\nprint(K)\n```\n\nFinal:\n'
             '```json\n{"spec": {"a": 1}}\n```\n')
    assert extract_json(reply) == {"spec": {"a": 1}}
    # An earlier illustrative snippet yields to the final answer at the end.
    assert extract_json('e.g. ```json\n{"k": 1}\n```\nfinal:\n```json\n{"k": 2}\n```') == {"k": 2}
    # Brackets only inside a code block -> not treated as JSON.
    with pytest.raises(LLMError):
        extract_json("```python\nK = []\n```\nsee above")
    # The fallback to an unfenced balanced block remains and ignores brackets in code blocks.
    assert extract_json('```bash\necho [1]\n```\nanswer {"a": 2}') == {"a": 2}


# --------------------------------------------------------------------------- #
# Worker: parse the spec and generate_src returned by the client               #
# --------------------------------------------------------------------------- #
def test_worker_parses_client_output():
    spec = {"construction": "coset_orbit_balanced_product",
            "group_family": "D_m (dihedral)"}
    src = ("from bp_search.group import LazyGroup\n"
           "from families.toolkit import dihedral_group, subgroup\n"
           "def build(t):\n"
           "    G = dihedral_group(t, cls=LazyGroup)\n"
           "    return {'G': G, 'stabilizers': {'mode': 'single_K',"
           " 'K': subgroup(G, [])}, 'A': [[[G.index[(0, 0)]]]],"
           " 'B': [[[G.index[(1, 0)]]]]}\n")
    client = _StubClient({"worker": json.dumps(
        {"spec": spec, "generate_src": src, "notes": "stub"})})
    parent = seed_bp_dihedral((40, 400))
    task = TaskUnit(kind="auto_refine", level="L1", parents=[parent])
    out = Worker(client, model="stub").generate(task, [])
    assert out.spec == spec
    assert out.generate_src == src and out.notes == "stub"


# --------------------------------------------------------------------------- #
# Reasoning effort is forwarded per role to client.run_role                    #
# --------------------------------------------------------------------------- #
class _RecordClient(_StubClient):
    """Record the (role, effort) of every run_role call and return canned text."""

    def __init__(self, canned):
        super().__init__(canned)
        self.calls = []

    def run_role(self, *, system, user, model, role="generic",
                 allowed_tools=None, max_turns=6, max_budget_usd=None,
                 effort=None, **_kw):
        self.calls.append((role, effort))
        return self.canned.get(role, "{}")


def test_effort_forwarded_by_roles():
    from bp_search.llm.council import EXPERTS, ResearcherCouncil
    from bp_search.llm.curator import Curator
    # worker
    src = ("from bp_search.group import LazyGroup\n"
           "from families.toolkit import dihedral_group, subgroup\n"
           "def build(t):\n"
           "    G = dihedral_group(t, cls=LazyGroup)\n"
           "    return {'G': G, 'stabilizers': {'mode': 'single_K',"
           " 'K': subgroup(G, [])}, 'A': [[[G.index[(0, 0)]]]],"
           " 'B': [[[G.index[(1, 0)]]]]}\n")
    wc = _RecordClient({"worker": json.dumps(
        {"spec": {"construction": "x"}, "generate_src": src, "notes": ""})})
    parent = seed_bp_dihedral((40, 400))
    task = TaskUnit(kind="auto_refine", level="L1", parents=[parent])
    Worker(wc, model="stub", effort="medium").generate(task, [])
    assert ("worker", "medium") in wc.calls

    # curator (summarize)
    cc = _RecordClient({"curator_summarize": json.dumps({"lessons": [], "ideas": []})})
    Curator(cc, model="stub", effort="max").summarize({}, [], {})
    assert ("curator_summarize", "max") in cc.calls

    # council (every expert's propose call carries the effort)
    rc = _RecordClient({e: json.dumps({"proposals": [], "critiques": []})
                        for e in EXPERTS})
    ResearcherCouncil(rc, model="stub", parallel=False, effort="high").run({})
    assert rc.calls and all(eff == "high" for _role, eff in rc.calls)

    # No effort set -> None (SDK default, behaviour unchanged)
    wc2 = _RecordClient({"worker": json.dumps(
        {"spec": {"construction": "x"}, "generate_src": src, "notes": ""})})
    Worker(wc2, model="stub").generate(task, [])
    assert ("worker", None) in wc2.calls


def test_worker_raises_on_bad_output():
    client = _StubClient({"worker": "no json"})
    parent = seed_bp_dihedral((40, 400))
    task = TaskUnit(kind="auto_refine", level="L1", parents=[parent])
    with pytest.raises(LLMError):
        Worker(client, model="stub", max_retries=0).generate(task, [])


def test_worker_prompt_greenfield_no_parent():
    """A greenfield task has no parent: the prompt takes the [GREENFIELD] branch,
    has no PARENT block, does not crash and includes the idea's recipe."""
    from bp_search.llm.prompts import worker_user_prompt
    from bp_search.models import Idea
    idea = Idea(title="A_4 host", level="L4",
                proposal="H=A_4, K=⟨(12)(34)⟩, shape A3x4; reflection is a non-central involution",
                greenfield=True)
    task = TaskUnit(kind="idea", level="L4", parents=[], idea=idea)
    prompt = worker_user_prompt(task, [])          # empty parents must not raise IndexError
    assert "[GREENFIELD]" in prompt
    assert "PARENT_GENERATE_SRC" not in prompt      # no parent block
    assert "A_4 host" in prompt and "K=⟨(12)(34)⟩" in prompt   # the idea's recipe is included


def test_parse_ideas_greenfield_flag():
    from bp_search.llm.curator import _parse_ideas
    ideas = _parse_ideas([{"title": "A_4", "level": "L4", "greenfield": True,
                           "priority": 0.7}], "council", 5)
    assert len(ideas) == 1 and ideas[0].greenfield is True
    # off by default
    plain = _parse_ideas([{"title": "B", "level": "L1", "priority": 0.5}],
                         "council", 5)
    assert plain[0].greenfield is False


# --------------------------------------------------------------------------- #
# Curator / Council: parse canned proposals                                    #
# --------------------------------------------------------------------------- #
def test_curator_summarize_and_synthesize():
    canned = {
        "curator_summarize": json.dumps({
            "lessons": [{"statement": "non-normal K is better on average", "status": "hypothesis",
                         "tags": ["non_normal_K"]}],
            "ideas": []}),
        "curator_synthesize": json.dumps({
            "ideas": [{"title": "switch to Dic_m", "level": "L4",
                       "proposal": "non-abelian double cosets are richer", "priority": 0.8}],
            "lessons": []}),
    }
    curator = Curator(_StubClient(canned), model="stub")
    lessons, ideas, settlements = curator.summarize({}, [], {})
    assert len(lessons) == 1 and lessons[0].status == "hypothesis"
    assert "non_normal_K" in lessons[0].tags
    assert settlements == []
    ideas2, lessons2 = curator.synthesize({}, {}, {})
    assert len(ideas2) == 1 and ideas2[0].source == "council"
    assert 0 <= ideas2[0].priority <= 1


def test_priority_from_factors_weighting():
    from bp_search.llm.curator import _priority_from_factors, PRIORITY_WEIGHTS
    # All 5 (neutral) -> 0.5 (the default priority); all 10 -> 1.0; all 0 -> 0.0
    assert abs(_priority_from_factors({k: 5 for k in PRIORITY_WEIGHTS}) - 0.5) < 1e-9
    assert abs(_priority_from_factors({k: 10 for k in PRIORITY_WEIGHTS}) - 1.0) < 1e-9
    assert abs(_priority_from_factors({k: 0 for k in PRIORITY_WEIGHTS}) - 0.0) < 1e-9
    # Weights apply: high feasibility (0.25) must outscore high expected_quality
    # (0.10); missing factors default to 5.
    assert (_priority_from_factors({"feasibility": 10})
            > _priority_from_factors({"expected_quality": 10}))
    # Not a dict / no numeric factors -> None (fall back to the direct priority)
    assert _priority_from_factors(None) is None
    assert _priority_from_factors({"rationale": "x"}) is None


def test_parse_ideas_factors_and_backcompat():
    from bp_search.llm.curator import _parse_ideas
    # With factors -> the code computes priority and keeps factors/rationale for auditing
    ideas = _parse_ideas([{"title": "A", "level": "L3",
                           "priority_factors": {k: 10 for k in
                                                ("feasibility", "beyond_lp",
                                                 "controlled", "novelty",
                                                 "expected_quality")},
                           "priority_rationale": "all high"}], "council", 5)
    assert len(ideas) == 1 and abs(ideas[0].priority - 1.0) < 1e-9
    assert ideas[0].priority_factors["feasibility"] == 10
    assert ideas[0].priority_rationale == "all high"
    # Backward compatibility: a direct priority without factors is used as is
    old = _parse_ideas([{"title": "B", "level": "L1", "priority": 0.8}],
                       "curator", 5)
    assert abs(old[0].priority - 0.8) < 1e-9


def test_council_run_with_stub():
    per_expert = json.dumps({
        "proposals": [{"title": "p1", "level": "L3", "proposal": "swap K"}],
        "critiques": [{"idea_title": "p1", "verdict": "ok",
                       "degenerate_LP": False}],
    })
    client = _StubClient({e: per_expert for e in EXPERTS})
    council = ResearcherCouncil(client, model="stub", parallel=False)
    package = council.run({})
    assert set(package["proposals"]) == set(EXPERTS)
    total = sum(len(v) for v in package["proposals"].values())
    assert 0 < total <= 10


def test_researcher_recommendations_are_structured_and_pool_limited():
    per_expert = json.dumps({
        "proposals": [],
        "verification_recommendations": [
            {"node_id": "legal", "t": 7, "reason": "tighten this bound"},
            {"node_id": "outside", "t": 9, "reason": "not whitelisted"},
        ],
    })
    client = _StubClient({e: per_expert for e in EXPERTS})
    package = ResearcherCouncil(
        client, model="stub", parallel=False).run({
            "verification_candidates": [{"node_id": "legal", "t": 7}],
        })
    assert len(package["verification_recommendations"]) == 1
    recommendation = package["verification_recommendations"][0]
    assert (recommendation["node_id"], recommendation["t"]) == ("legal", 7)
    assert {item["researcher"] for item in recommendation["recommendations"]} \
        == set(EXPERTS)
    rejected = package["verification_recommendations_rejected"]
    assert len(rejected) == len(EXPERTS)
    assert all(item["rejection"] == "outside_verification_pool"
               for item in rejected)


def test_curator_lesson_upsert_and_tier_earned():
    existing = {"lesson-x": Lesson(id="lesson-x", statement="old",
                                   status="hypothesis")}
    from bp_search.llm.curator import _parse_lessons
    # Self-declared confirmed with only 1 piece of evidence -> the claimed status is
    # ignored and credibility (2/3=0.67) gives leaning (updated in place).
    updated = _parse_lessons(
        [{"id": "lesson-x", "statement": "new", "status": "confirmed",
          "evidence": ["node-1"]}], existing)
    assert updated[0] is existing["lesson-x"]
    assert existing["lesson-x"].statement == "new"
    assert existing["lesson-x"].evidence == ["node-1"]
    assert existing["lesson-x"].status == "leaning"
    # Adding evidence up to 5 independent items -> credibility passes 0.85 and the
    # status becomes confirmed (the tier is earned, not self-declared).
    _parse_lessons(
        [{"id": "lesson-x", "statement": "new",
          "evidence": ["node-2", "node-3", "node-4", "node-5"]}], existing)
    assert existing["lesson-x"].evidence == ["node-1", "node-2", "node-3",
                                             "node-4", "node-5"]
    assert existing["lesson-x"].status == "confirmed"


def test_curator_same_batch_new_lesson_id_is_rewritten_into_validation():
    canned = {"curator_summarize": json.dumps({
        "lessons": [{"id": "new:fold-rule", "statement": "folding helps"}],
        "ideas": [{"title": "validate folding", "level": "L3",
                   "lesson_id": "new:fold-rule"}],
        "settlements": [],
    })}
    curator = Curator(_StubClient(canned), model="stub")
    lessons, ideas, settlements = curator.summarize({}, [], {})
    assert len(lessons) == len(ideas) == 1 and settlements == []
    assert lessons[0].id.startswith("lesson-")
    assert lessons[0].id != "new:fold-rule"
    assert ideas[0].lesson_id == lessons[0].id


def test_curator_rejects_unknown_validation_lesson_id():
    canned = {"curator_summarize": json.dumps({
        "lessons": [],
        "ideas": [{"title": "bad reference", "level": "L1",
                   "lesson_id": "lesson-made-up"}],
    })}
    curator = Curator(_StubClient(canned), model="stub")
    lessons, ideas, settlements = curator.summarize({}, [], {})
    assert lessons == [] and ideas == [] and settlements == []


# --------------------------------------------------------------------------- #
# Researcher web literature tools (build_researcher_web_config; no SDK, no network) #
# --------------------------------------------------------------------------- #
def test_web_config_arxiv_and_exa():
    from bp_search.config import SearchConfig
    from bp_search.main_loop import (RESEARCHER_ARXIV_TOOLS, RESEARCHER_EXA_TOOLS,
                                     build_researcher_web_config)
    cfg = SearchConfig(researcher_web_enabled=True, researcher_exa_enabled=True,
                       arxiv_mcp_command="arxiv-mcp-server",
                       arxiv_storage_path="/tmp/papers")
    servers, tools = build_researcher_web_config(cfg, agent_path=True,
                                                 exa_api_key="k-123")
    # arxiv: stdio with --storage-path
    assert servers["arxiv"]["type"] == "stdio"
    assert servers["arxiv"]["args"] == ["--storage-path", "/tmp/papers"]
    # exa: http, key in the x-api-key header, tools appended to the URL
    assert servers["exa"]["type"] == "http"
    assert servers["exa"]["headers"]["x-api-key"] == "k-123"
    assert "tools=" in servers["exa"]["url"] and servers["exa"]["url"].startswith("https://")
    assert tools == list(RESEARCHER_ARXIV_TOOLS) + list(RESEARCHER_EXA_TOOLS)
    assert "mcp__exa__agent_run" in tools
    assert not any("agent_create_run" in tool or "agent_wait_for_run" in tool
                   or "agent_get_run_output" in tool for tool in tools)


def test_web_config_exa_needs_key_and_flags():
    from bp_search.config import SearchConfig
    from bp_search.main_loop import RESEARCHER_ARXIV_TOOLS, build_researcher_web_config
    # Exa enabled but no key -> only arxiv is mounted, not exa
    cfg = SearchConfig(researcher_web_enabled=True, researcher_exa_enabled=True)
    servers, tools = build_researcher_web_config(cfg, agent_path=True, exa_api_key="")
    assert "exa" not in servers and "arxiv" in servers
    assert tools == list(RESEARCHER_ARXIV_TOOLS)
    # both disabled -> empty
    off = SearchConfig(researcher_web_enabled=False, researcher_exa_enabled=False)
    assert build_researcher_web_config(off, agent_path=True, exa_api_key="k") == ({}, [])
    # Non-agent path (injected mock client) -> empty, even with flags on and a key
    on = SearchConfig(researcher_web_enabled=True, researcher_exa_enabled=True)
    assert build_researcher_web_config(on, agent_path=False, exa_api_key="k") == ({}, [])


def test_web_tools_are_researcher_only():
    """The arxiv/exa web tools never appear in the worker/curator allow-lists (those roles stay offline)."""
    from bp_search.agent_tools import TOOL_GROUPS
    from bp_search.main_loop import RESEARCHER_ARXIV_TOOLS, RESEARCHER_EXA_TOOLS
    web = set(RESEARCHER_ARXIV_TOOLS) | set(RESEARCHER_EXA_TOOLS)
    for role in ("worker", "curator", "researcher"):
        assert not (web & set(TOOL_GROUPS.get(role, []))), role


def test_mcp_servers_are_partitioned_by_role_visibility():
    from bp_search.llm.client import mcp_server_profile
    from bp_search.main_loop import build_role_mcp_server_config

    worker_qec = object()
    analysis_qec = object()
    arxiv = {"type": "stdio"}
    exa = {"type": "http"}
    profiles = build_role_mcp_server_config(
        worker_qec_server=worker_qec,
        analysis_qec_server=analysis_qec,
        researcher_web_servers={"arxiv": arxiv, "exa": exa})

    assert profiles["worker"] == {"qec": worker_qec}
    assert profiles["curator"] == {"qec": analysis_qec}
    assert profiles["researcher"] == {
        "qec": analysis_qec, "arxiv": arxiv, "exa": exa}
    assert profiles["none"] == {}
    assert "arxiv" not in profiles["worker"]
    assert "exa" not in profiles["curator"]

    assert mcp_server_profile("worker") == "worker"
    assert mcp_server_profile("researcher_decoding") == "researcher"
    assert mcp_server_profile("researcher_group_theory") == "researcher"
    assert mcp_server_profile("curator_summarize") == "curator"
    assert mcp_server_profile("curator_synthesize") == "curator"
    assert mcp_server_profile("curator_settle") == "none"
    assert mcp_server_profile("generic") == "none"

    with pytest.raises(ValueError, match="reserved name"):
        build_role_mcp_server_config(
            researcher_web_servers={"qec": {"type": "http"}})


# --------------------------------------------------------------------------- #
# Seed health checks                                                           #
# --------------------------------------------------------------------------- #
def test_public_seed_catalog_has_one_seed_per_weight_class():
    from bp_search import seeds
    seeds.set_seeds_set("public")
    nodes = initial_seeds((40, 400))
    assert [node.id for node in nodes] == [
        "seed-w6-gtc-340-16", "seed-w7-cover-248-10", "seed-w8-cover-306-22",
        "seed-w9-tricycle-180-12", "seed-w10-gb-254-28-a1"]
    assert all(node.generate_src or node.build_components_src for node in nodes)
    assert [s["selection"]["target_weight"] for s in seeds.active_seed_catalog()] == [
        6, 7, 8, 9, 10]


# --------------------------------------------------------------------------- #
# Council resilience: per-expert fault tolerance (quorum=2) and catch-up of a  #
# checkpointed package                                                         #
# --------------------------------------------------------------------------- #
class _FlakyClient(_StubClient):
    """Raise for calls from the given roles; return canned text otherwise."""

    def __init__(self, canned, fail_roles, exc_factory):
        super().__init__(canned)
        self.fail_roles = set(fail_roles)
        self.exc_factory = exc_factory

    def run_role(self, *, system, user, model, role="generic",
                 allowed_tools=None, max_turns=6, max_budget_usd=None,
                 effort=None, **_kw):
        if role in self.fail_roles:
            raise self.exc_factory(role)
        return self.canned.get(role, "{}")


def test_council_survives_single_expert_failure():
    from bp_search.llm.client import RateLimitError
    canned = {e: json.dumps({"proposals": [{"title": f"p-{e}"}],
                             "critiques": []}) for e in EXPERTS}
    client = _FlakyClient(canned, {EXPERTS[0]},
                          lambda role: RateLimitError(f"429 for {role}"))
    package = ResearcherCouncil(client, model="stub", parallel=False).run({})
    quorum = package["quorum"]
    assert quorum["proposed"] == list(EXPERTS[1:])
    assert EXPERTS[0] in quorum["stage_a_failures"]
    assert package["proposals"][EXPERTS[0]] == []          # an absent expert is always empty
    assert [p["title"] for p in package["proposals"][EXPERTS[1]]] \
        == [f"p-{EXPERTS[1]}"]
    assert set(package["critiques"]) == set(EXPERTS)       # package structure unchanged for downstream


def test_council_quorum_error_when_two_experts_fail():
    from bp_search.llm.client import RateLimitError
    from bp_search.llm.council import CouncilQuorumError
    canned = {e: json.dumps({"proposals": [{"title": "x"}]}) for e in EXPERTS}
    client = _FlakyClient(canned, set(EXPERTS[:2]),
                          lambda role: RateLimitError("429"))
    with pytest.raises(CouncilQuorumError) as excinfo:
        ResearcherCouncil(client, model="stub", parallel=False).run({})
    assert excinfo.value.rate_limited is True

    # Non-rate-limit failures (e.g. budget exhausted) also count against the
    # quorum but carry no rate-limit flag.
    client2 = _FlakyClient(canned, set(EXPERTS[:2]),
                           lambda role: LLMError("budget exhausted"))
    with pytest.raises(CouncilQuorumError) as excinfo2:
        ResearcherCouncil(client2, model="stub", parallel=False).run({})
    assert excinfo2.value.rate_limited is False


def test_council_pending_package_catchup_and_abandon(tmp_path):
    import os
    from types import SimpleNamespace

    from bp_search.main_loop import SearchRun

    run = SearchRun.__new__(SearchRun)
    run.run_dir = str(tmp_path)
    logs = []
    run.log = logs.append
    run._verification_decisions_path = str(tmp_path / "decisions.jsonl")
    run._verification_queue = None            # _enqueue([]) short-circuits; no queue needed
    run._council_ratelimit_pending = True     # must be cleared after a successful catch-up (no full re-run)
    run.gm = SimpleNamespace(lessons={}, evaluated_count=42,
                             write_lessons=lambda lessons: None)
    run.scheduler = SimpleNamespace(enqueue=lambda ideas: [])
    synth_calls = []
    run.curator = SimpleNamespace(
        synthesize=lambda package, digest, lessons:
            (synth_calls.append(package) or ([], [])),
        take_verification_requests=lambda: [])
    run._council_context = lambda since_count, **_kwargs: ({}, [])

    # 1) Normal catch-up: synthesize is called, pending is cleared, the
    #    rate-limit re-run flag is reset.
    run._save_pending_council({"package": {"proposals": {}}, "why": "periodic",
                               "created_count": 17, "synthesize_attempts": 0})
    run._maybe_finish_pending_council()
    assert len(synth_calls) == 1
    assert run._load_pending_council() is None
    assert run._council_ratelimit_pending is False

    # 2) Retries exhausted: archived as .abandoned, synthesize not called again.
    run._save_pending_council({"package": {"proposals": {}}, "why": "periodic",
                               "created_count": 3, "synthesize_attempts": 2})
    run._maybe_finish_pending_council()
    assert len(synth_calls) == 1
    assert run._load_pending_council() is None
    assert os.path.exists(run._council_pending_path() + ".abandoned")
    assert any("archived and abandoned" in m for m in logs)

    # 3) synthesize fails: pending is kept and attempts is incremented (retried next tick).
    run.curator = SimpleNamespace(
        synthesize=lambda package, digest, lessons:
            (_ for _ in ()).throw(LLMError("budget")),
        take_verification_requests=lambda: [])
    run._save_pending_council({"package": {"proposals": {}}, "why": "periodic",
                               "created_count": 20, "synthesize_attempts": 0})
    run._maybe_finish_pending_council()
    pending = run._load_pending_council()
    assert pending is not None and pending["synthesize_attempts"] == 1


