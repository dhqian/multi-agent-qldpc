from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

from bp_search.agent_tools import check_build_impl
from bp_search.family_registry import (
    FamilyRegistry,
    FamilyRegistryError,
    family_from_draft,
)
from bp_search.evaluator import EvalSettings, Evaluator
from bp_search.graph_manager import GraphManager
from bp_search.llm.curator import _parse_ideas
from bp_search.llm.prompts import worker_user_prompt
from bp_search.llm.worker import Worker
from bp_search.llm.worker import WorkerOutput
from bp_search.main_loop import SearchRun
from bp_search.models import Idea, Node, TaskUnit
from bp_search.repair import Repair
from bp_search.sandbox import Sandbox
from bp_search.spec import changed_axes


FAMILY_SRC = """\
from bp_search.group import LazyGroup
from families.toolkit import cyclic_group

def build_group(t):
    return cyclic_group(t, cls=LazyGroup)
"""

COMPONENTS_SRC = """\
from families.toolkit import subgroup

def build_components(t, G):
    e = G.e
    x = G.index[1 % t]
    K = subgroup(G, [])
    A = [[[e], [x]]]
    B = [[[x], [e]]]
    return {"stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}

def valid_ts():
    return range(3, 9)
"""


def family_draft(name="cyclic_t"):
    return {
        "canonical_name": name,
        "host_definition": "H(t) = Z_t",
        "parameter_domain": "integers t >= 3",
        "probe_ts": [3, 4],
        "build_group_src": FAMILY_SRC,
    }


def spec():
    return {
        "construction": "coset_orbit_balanced_product",
        "valid_t": "3 <= t <= 8",
        "stabilizers": {
            "mode": "single_K",
            "K": "{e}",
            "normal_flags": {"K": True},
        },
        "shape": {"A": [1, 2], "B": [1, 2]},
        "local_terms": {
            "A": [[["e"], ["x"]]],
            "B": [[["x"], ["e"]]],
        },
        "scaling_rule": {
            "group_order": "t",
            "coset_count_D": "t",
            "block_length": "5t",
            "n_window": [1, 100],
        },
    }


def test_family_registry_identity_and_name_conflict(tmp_path):
    registry = FamilyRegistry(str(tmp_path))
    first = family_from_draft(family_draft())
    stored, created = registry.register(first)
    assert created and stored.family_id.startswith("family-")

    # Formatting/comments and display wording do not create a second identity.
    duplicate = family_from_draft({
        **family_draft("same_builder_other_display"),
        "host_definition": "cyclic host",
        "build_group_src": "\n# comment only\n" + FAMILY_SRC,
    })
    reused, created = registry.register(duplicate)
    assert not created and reused.family_id == first.family_id

    different = family_from_draft({
        **family_draft(),
        "build_group_src": FAMILY_SRC.replace(
            "cyclic_group(t", "cyclic_group(t + 1"),
    })
    with pytest.raises(FamilyRegistryError, match="family_name_conflict"):
        registry.register(different)

    loaded = FamilyRegistry(str(tmp_path))
    assert loaded.require(first.family_id).host_definition == "H(t) = Z_t"


def test_split_program_builds_and_components_cannot_override_group(tmp_path):
    sandbox = Sandbox(timeout_s=20, group_order_cap=100)
    family = family_from_draft(family_draft())
    validation = Repair(sandbox, t_min=3, t_max=8).validate_family(family)
    assert validation.passed
    assert [row["group_order"] for row in validation.probes] == [3, 4]

    inspected = sandbox.inspect(
        None, [3], family_src=FAMILY_SRC,
        components_src=COMPONENTS_SRC)[0]
    assert inspected["ok"] and inspected["group_order"] == 3

    generated = sandbox.generate(
        None, [3], keep_dir=str(tmp_path / "matrices"),
        family_src=FAMILY_SRC, components_src=COMPONENTS_SRC)[0]
    assert generated["ok"] and generated["css_ok"]

    self_check = check_build_impl(
        sandbox, None, 3, family_src=FAMILY_SRC,
        build_components_src=COMPONENTS_SRC)
    assert self_check["group"]["group_order"] == 3
    assert self_check["code"]["css_ok"]

    malicious = COMPONENTS_SRC.replace(
        'return {"stabilizers":',
        'return {"G": G, "stabilizers":')
    rejected = sandbox.inspect(
        None, [3], family_src=FAMILY_SRC,
        components_src=malicious)[0]
    assert not rejected["ok"]
    assert "must not return/override G" in rejected["error"]


def test_l4_is_family_id_and_requested_level_is_only_intent():
    base = spec()
    renamed_display = dict(base, group_family="arbitrary prose")
    assert "L4" not in changed_axes(
        base, renamed_display,
        family_id_a="family-same", family_id_b="family-same")
    assert changed_axes(
        base, base,
        family_id_a="family-a", family_id_b="family-b") == ["L4"]

    gm = GraphManager()
    parent = Node(
        id="parent", family_id="family-a", requested_level="L4", spec=base)
    gm.nodes[parent.id] = parent
    child = Node(
        parent_ids=[parent.id],
        family_id="family-b",
        requested_level="L1",
        mutation_level="L1",
        spec={**base, "local_terms": {
            "A": [[["e"], ["e"]]],
            "B": [[["x"], ["e"]]],
        }})
    gm._finalize_levels(child)
    assert child.requested_level == "L1"
    assert child.actual_levels == ["L1", "L4"]
    assert child.mutation_level == "L4"


class _Client:
    def __init__(self, payload):
        self.payload = payload
        self.last_call_id = "call-family"

    def run_role(self, **_kwargs):
        return "```json\n" + json.dumps(self.payload) + "\n```"


def test_worker_can_reuse_or_create_family():
    task = TaskUnit(kind="auto_refine", level="L1", parents=[])
    reuse = Worker(_Client({
        "family_action": {"kind": "reuse", "family_id": "family-existing"},
        "spec": spec(),
        "build_components_src": COMPONENTS_SRC,
        "notes": "kept H(t)",
    }), "stub").generate(task, [])
    assert reuse.family_action == {
        "kind": "reuse", "family_id": "family-existing"}

    create = Worker(_Client({
        "family_action": {"kind": "create", "draft": family_draft()},
        "spec": spec(),
        "build_components_src": COMPONENTS_SRC,
        "notes": "L1 request drifted to a genuinely new H(t)",
    }), "stub").generate(task, [])
    assert create.family_action["kind"] == "create"
    assert "build_group(t)" in create.family_action["draft"]["build_group_src"]


def test_research_l4_intent_reaches_worker_with_authoritative_registry():
    ideas = _parse_ideas([{
        "title": "new host",
        "level": "L4",
        "proposal": "try H(t)",
        "l4_intent": {
            "mode": "propose_new",
            "proposed_name": "new_host",
            "host_definition": "H(t)=A_4 semidirect Z_t",
            "parameter_domain": "even t",
        },
    }], "council", 3)
    assert ideas[0].l4_intent["mode"] == "propose_new"

    task = TaskUnit(kind="idea", level="L4", parents=[],
                    idea=ideas[0])
    prompt = worker_user_prompt(task, [], family_registry=[{
        "family_id": "family-existing",
        "canonical_name": "a4_direct",
        "host_definition": "H(t)=A_4 x Z_t",
        "parameter_domain": "t>=1",
        "status": "active",
        "node_count": 2,
    }])
    assert "[L4_INTENT]" in prompt
    assert '"family_id": "family-existing"' in prompt
    assert "build_components(t,G)" in prompt


def test_worker_gets_complete_catalog_and_primary_family_source():
    registry = FamilyRegistry()
    first, _ = registry.register(family_from_draft(family_draft()))
    second, _ = registry.register(family_from_draft({
        **family_draft("cyclic_shifted"),
        "host_definition": "H(t) = Z_(t+1)",
        "build_group_src": FAMILY_SRC.replace(
            "cyclic_group(t", "cyclic_group(t + 1"),
    }))
    parent = Node(
        id="parent",
        family_id=first.family_id,
        spec=spec(),
        build_components_src=COMPONENTS_SRC,
    )
    gm = GraphManager(family_registry=registry)
    gm.nodes[parent.id] = parent
    run = SearchRun.__new__(SearchRun)
    run.gm = gm
    run.family_registry = registry
    run.scheduler = SimpleNamespace(rng=random.Random(0))
    run.worker = SimpleNamespace(
        allowed_tools=["mcp__qec__get_family"])
    run.cfg = SimpleNamespace(worker_exemplars_k=0, worker_lineage_depth=0)

    (*_feedback, catalog, parent_detail) = run._worker_feedback(
        TaskUnit(kind="auto_refine", level="L1", parents=[parent]))
    assert {row["family_id"] for row in catalog} == {
        first.family_id, second.family_id}
    assert all("build_group_src" not in row for row in catalog)
    assert parent_detail["family_id"] == first.family_id
    assert parent_detail["build_group_src"] == first.build_group_src

    prompt = worker_user_prompt(
        TaskUnit(kind="auto_refine", level="L1", parents=[parent]),
        [], family_registry=catalog, parent_family_detail=parent_detail)
    assert "Complete, untruncated catalog" in prompt
    assert first.family_id in prompt and second.family_id in prompt
    assert "<PARENT_FAMILY_DEFINITION>" in prompt
    assert first.build_group_src.strip() in prompt
    assert "call get_family(family_id)" in prompt

    # Tool-less backends still receive every executable definition inline.
    run.worker = SimpleNamespace(allowed_tools=[])
    (*_feedback, inline_catalog, _parent_detail) = run._worker_feedback(
        TaskUnit(kind="auto_refine", level="L1", parents=[parent]))
    assert all(row.get("build_group_src") for row in inline_catalog)
    inline_prompt = worker_user_prompt(
        TaskUnit(kind="auto_refine", level="L1", parents=[parent]),
        [], family_registry=inline_catalog)
    assert "complete executable definitions" in inline_prompt
    assert "no family lookup tool is required" in inline_prompt


def test_search_job_creates_registers_and_activates_family(tmp_path):
    sandbox = Sandbox(timeout_s=20, group_order_cap=100)
    registry = FamilyRegistry(str(tmp_path))
    run = SearchRun.__new__(SearchRun)
    run.family_registry = registry
    run.sandbox = sandbox
    run.repair = Repair(sandbox, t_min=3, t_max=8)
    run.gm = GraphManager(str(tmp_path), family_registry=registry)
    run.evaluator = Evaluator(
        EvalSettings(
            n_window=(1, 100), t_min=3, t_max=8, K_rate=1,
            scoring_backend="cheap", store_matrices=False),
        sandbox, family_registry=registry)

    class _Worker:
        def generate(self, *_args, **_kwargs):
            return WorkerOutput(
                spec=spec(), notes="implemented a new H(t)",
                family_action={
                    "kind": "create",
                    "draft": family_draft(),
                },
                build_components_src=COMPONENTS_SRC,
                call_id="call-create")

    class _Scheduler:
        def __init__(self):
            self.nodes = []

        def backprop(self, node):
            self.nodes.append(node.id)

    run.worker = _Worker()
    run.scheduler = _Scheduler()
    run._consecutive_failures = 0
    run._consecutive_rate_limited = 0
    run.log = lambda _msg: None

    task = TaskUnit(kind="auto_refine", level="L1", parents=[])
    result = run._job(task, [], [], [], [], [], [])
    assert result.error is None
    assert result.family is not None
    assert result.evaluation is not None
    assert result.evaluation.failure_reason is None

    run._collect(result)
    node = result.node
    assert registry.require(node.family_id).status == "active"
    assert node.requested_level == "L1"
    assert node.actual_levels == ["L4"]
    assert node.mutation_level == "L4"
    assert node.generate_src == ""
    assert node.build_components_src == COMPONENTS_SRC

    # A later Worker may mistakenly say "create" for the exact same builder.
    # The framework resolves identity before evaluation and treats it as reuse.
    repeated = run._job(task, [], [], [], [], [], [])
    assert repeated.family is None
    assert repeated.node.family_id == node.family_id
    assert not repeated.node.family_created

    class _ValidFamilyBadCandidate:
        def generate(self, *_args, **_kwargs):
            draft = family_draft("cyclic_2t")
            draft["host_definition"] = "H(t) = Z_(2t)"
            draft["build_group_src"] = FAMILY_SRC.replace(
                "cyclic_group(t", "cyclic_group(2 * t")
            return WorkerOutput(
                spec=spec(), notes="host valid, candidate invalid",
                family_action={"kind": "create", "draft": draft},
                build_components_src=COMPONENTS_SRC.replace(
                    'return {"stabilizers":',
                    'return {"G": G, "stabilizers":'))

    run.worker = _ValidFamilyBadCandidate()
    failed_seed = run._job(task, [], [], [], [], [], [])
    assert failed_seed.family is not None
    assert failed_seed.evaluation is None
    run._collect(failed_seed)
    assert registry.require(
        failed_seed.node.family_id).status == "validated_unseeded"


def test_clean_seed_catalog_defines_family_once(monkeypatch):
    from bp_search import seeds as seeds_module

    monkeypatch.setattr(
        seeds_module, "_ACTIVE_FAMILY_DRAFTS", [family_draft()])
    monkeypatch.setattr(seeds_module, "_ACTIVE_SEEDS", [{
        "id": "seed-clean",
        "family_name": "cyclic_t",
        "spec": spec(),
        "build_components_src": COMPONENTS_SRC,
    }])
    families = seeds_module.initial_families()
    nodes = seeds_module.initial_seeds((1, 100))
    assert len(families) == 1
    assert nodes[0].family_id == families[0].family_id
    assert nodes[0].build_components_src == COMPONENTS_SRC
