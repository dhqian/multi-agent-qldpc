"""Worker: turns one idea into a (Sigma_BP recipe + build(t) source) pair.

Reads: one idea (or an empty auto_refine shell) + reference recipes + confirmed
       lessons + cross-niche exemplars ([EXEMPLARS]) + the successful lineage
       trajectory ([LINEAGE]).
Writes: a new recipe + generator code (handed to Repair for checking; the worker
        never touches the matrices itself).
"""
from __future__ import annotations

from dataclasses import dataclass

from bp_search.llm.client import LLMClient, LLMError, extract_json
from bp_search.llm.prompts import worker_system, worker_user_prompt
from bp_search.models import Lesson, TaskUnit


@dataclass
class WorkerOutput:
    spec: dict
    notes: str
    family_action: dict
    build_components_src: str = ""
    # Compatibility only. Workers must use family_action +
    # build_components_src, never a monolithic build(t).
    generate_src: str = ""
    call_id: str | None = None       # id of the LLM call that produced this candidate (links to the session transcript)


class Worker:
    def __init__(self, client: LLMClient, model: str,
                 max_retries: int = 1,
                 allowed_tools: list[str] | None = None,
                 max_turns: int = 4, max_budget_usd: float | None = None,
                 effort: str | None = None,
                 probe_enabled: bool = False,
                 wall_timeout_s: float | None = None,
                 credible_ratio: float = 1.3,
                 weight_class_objective: bool = False,
                 d_cap: float = 0.0,
                 weight_domain: tuple | None = None):
        self.client = client
        self.model = model
        self.max_retries = max_retries
        # allowed_tools is passed in by main_loop (with skills_enabled: the
        # check_build/check_duplicate self-checks + the restricted real evaluation
        # probe_score; otherwise empty)
        self.allowed_tools = allowed_tools or []
        self.max_turns = max_turns
        self.max_budget_usd = max_budget_usd
        self.effort = effort           # reasoning effort (""/None = SDK default, high)
        # Free in-session exploration (set by main_loop; off when the probe tool is
        # not attached): no call quota; exploration is bounded mainly by
        # wall_timeout_s (the worker's own wall clock), with turns/budget as backstops.
        self.probe_enabled = bool(probe_enabled)
        self.credible_ratio = float(credible_ratio)
        self.d_cap = float(d_cap or 0.0)          # absolute cap on the distance term (0 = no cap; base prompt text)
        self.weight_domain = tuple(weight_domain) if weight_domain else None  # None = default domain
        self.wall_timeout_s = wall_timeout_s
        # State the objective per overall_weight class (off = base prompt text)
        self.weight_class_objective = bool(weight_class_objective)

    def generate(self, task: TaskUnit,
                 confirmed_lessons: list[Lesson],
                 anti_lessons: list[Lesson] | None = None,
                 failed_siblings: list[dict] | None = None,
                 exemplars: list[dict] | None = None,
                 lineage: list[dict] | None = None,
                 family_registry: list[dict] | None = None,
                 parent_family_detail: dict | None = None,
                 weight_view: dict | None = None) -> WorkerOutput:
        user = worker_user_prompt(task, confirmed_lessons,
                                  anti_lessons, failed_siblings,
                                  exemplars, lineage,
                                  probe_enabled=self.probe_enabled,
                                  credible_ratio=self.credible_ratio,
                                  d_cap=self.d_cap,
                                  wall_timeout_s=self.wall_timeout_s,
                                  max_turns=self.max_turns,
                                  family_registry=family_registry,
                                  parent_family_detail=parent_family_detail,
                                  weight_view=(weight_view if self.weight_class_objective
                                               else None))
        last_err = None
        for attempt in range(self.max_retries + 1):
            prompt = user if attempt == 0 else (
                user + f"\n\n[RETRY] The previous output could not be parsed "
                       f"({last_err}). Re-output the complete JSON, strictly "
                       "following the output format.")
            text = self.client.run_role(
                system=worker_system(self.weight_class_objective, d_cap=self.d_cap,
                                     weight_domain=self.weight_domain),
                user=prompt, model=self.model,
                role="worker",
                allowed_tools=self.allowed_tools, max_turns=self.max_turns,
                max_budget_usd=self.max_budget_usd, effort=self.effort,
                wall_timeout_s=self.wall_timeout_s)
            call_id = getattr(self.client, "last_call_id", None)
            try:
                data = extract_json(text)
                if not isinstance(data, dict):
                    raise LLMError("top level is not a JSON object")
                if "error" in data and "spec" not in data:
                    raise LLMError(str(data["error"]))
                spec = data.get("spec")
                if not isinstance(spec, dict):
                    raise LLMError("missing spec")
                action = data.get("family_action")
                components_src = data.get("build_components_src")
                if isinstance(action, dict):
                    kind = str(action.get("kind") or "")
                    if kind not in ("reuse", "create"):
                        raise LLMError(
                            "family_action.kind must be 'reuse' or 'create'")
                    if kind == "reuse" and not str(
                            action.get("family_id") or "").strip():
                        raise LLMError(
                            "reuse family_action requires family_id")
                    if kind == "create" and not isinstance(
                            action.get("draft"), dict):
                        raise LLMError(
                            "create family_action requires draft object")
                    if (not isinstance(components_src, str)
                            or not components_src.strip()):
                        raise LLMError(
                            "split candidate requires build_components_src")
                    return WorkerOutput(
                        spec=spec, notes=str(data.get("notes", "")),
                        family_action=dict(action),
                        build_components_src=components_src,
                        call_id=call_id)

                # Transitional parser for existing fixtures and legacy outputs that
                # use a monolithic generate_src.
                src = data.get("generate_src")
                if not isinstance(src, str) or not src.strip():
                    raise LLMError(
                        "missing family_action/build_components_src")
                return WorkerOutput(
                    spec=spec, notes=str(data.get("notes", "")),
                    family_action={}, generate_src=src, call_id=call_id)
            except LLMError as e:
                last_err = e
        raise LLMError(f"worker output failed to parse: {last_err}")
