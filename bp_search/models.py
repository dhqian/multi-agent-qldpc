"""Core objects passed around the system.

All are plain data dataclasses that serialize to JSON (to_dict / from_dict
round-trip losslessly). Components exchange only these objects: the data is
defined first, the roles second.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

LEVELS = ("L1", "L2", "L3", "L4")

# Node.task_kind: the two task sources (automatic refinement and ideas), plus
# initial seeding; kpush = automatic task that trades surplus distance for
# larger k (see Scheduler._select_kpush).
TASK_KINDS = ("auto_refine", "idea", "seed", "kpush")

# Values of Evaluation.failure_reason (no_valid_t = no legal t in the window).
FAILURE_REASONS = (
    "css_fail", "k=0", "ldpc_violation", "generate_error",
    "degenerate_LP", "no_valid_t", "repair_reject",
    "invalid_family_builder", "family_name_conflict",
)

# Lesson status: hypothesis/leaning/confirmed are three tiers of the same
# positive polarity, assigned automatically from the confidence computed by the
# framework (see Lesson.confidence / positive_tier); anti is a separate
# negative-lesson polarity outside this tiering. The intermediate "leaning"
# tier avoids a binary jump from conjecture to established rule, so that
# confirmation is gradual and reversible.
LESSON_STATUSES = ("hypothesis", "leaning", "confirmed", "anti")
IDEA_STATUSES = ("queued", "running", "done", "dropped")
VERIFICATION_STATUSES = ("queued", "running", "complete", "partial", "failed")
NODE_STATUSES = ("proposed", "evaluated", "rejected")

# Confidence thresholds of the positive lesson tiers (confidence >= threshold
# puts a lesson in that tier). The confirmed threshold follows from the Beta
# mean: an LLM lesson with prior=0 needs >= 5 net supporting units to reach
# 0.85; 2 units give only 0.75.
CONF_CONFIRMED = 0.85
CONF_LEANING = 0.60                      # below this = hypothesis (not injected into workers, only shapes the Curator)
# A new lesson should be one concise falsifiable statement; drafts over the hard
# limit are rejected rather than truncated (truncation could change the meaning).
LESSON_STATEMENT_TARGET_CHARS = 600
LESSON_STATEMENT_MAX_CHARS = 800
# Pseudo-evidence strength of hand-written seed lessons: confirmed/anti seeds
# have no node evidence, so the prior carries their confidence (8 -> 0.90) and
# they are injected as usual; real counterexamples can still erode it
# (2 counterexamples -> 0.75, leaning), so hand-written priors are falsifiable.
PRIOR_SEED_HELD = 8.0


def positive_tier(confidence: float) -> str:
    """Tier of a positive lesson by confidence (anti is a separate polarity and not handled here)."""
    if confidence >= CONF_CONFIRMED:
        return "confirmed"
    if confidence >= CONF_LEANING:
        return "leaning"
    return "hypothesis"


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


# --------------------------------------------------------------------------- #
# Evaluation result                                                           #
# --------------------------------------------------------------------------- #
@dataclass
class Evaluation:
    """Output of the Evaluator. Each per_t entry is a dict with the fields

    t, n, k, k_over_n, d_probe, G_gain, gamma_novelty, S_score,
    row_wt_max, col_wt_max, overall_weight, coset_count_D,
    css_ok, ldpc_ok, degenerated_to_LP, inspect_summary,
    tanner_canonical_hash, duplicate_of
    """
    per_t: list[dict] = field(default_factory=list)
    F_family: float = 0.0
    champion_t: int | None = None
    failure_reason: str | None = None
    # diagnostics (not scored): t values that were tried but invalid, with reasons
    attempts: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "per_t": self.per_t,
            "F_family": self.F_family,
            "champion_t": self.champion_t,
            "failure_reason": self.failure_reason,
            "attempts": self.attempts,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Evaluation":
        return cls(
            per_t=list(d.get("per_t") or []),
            F_family=float(d.get("F_family") or 0.0),
            champion_t=d.get("champion_t"),
            failure_reason=d.get("failure_reason"),
            attempts=list(d.get("attempts") or []),
        )


# --------------------------------------------------------------------------- #
# Candidate node                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class Node:
    """A parameterized code family.

    ``family_id`` points to a unique host construction ``H(t)``, and
    ``build_components_src`` only defines ``build_components(t, G)``, which
    returns K/A/B. The system combines the two and assembles Hx/Hz uniformly.
    ``generate_src`` is kept only for legacy monolithic ``build(t)`` fixtures;
    new nodes should not use it.
    """
    id: str = field(default_factory=lambda: new_id("node"))
    parent_ids: list[str] = field(default_factory=list)
    # The task's level is only a suggestion; mutation_level is a compatibility
    # view giving the highest level in the final actual_levels.
    requested_level: str = ""
    mutation_level: str = "L1"
    actual_levels: list[str] = field(default_factory=list)
    edge_changed_axes: dict[str, list[str]] = field(default_factory=dict)
    task_kind: str = "auto_refine"          # auto_refine | idea | seed | kpush
    idea_id: str | None = None
    tags: list[str] = field(default_factory=list)
    family_id: str = ""
    family_created: bool = False
    spec: dict = field(default_factory=dict)
    build_components_src: str = ""
    generate_src: str = ""
    evaluation: Evaluation | None = None
    status: str = "proposed"                # proposed | evaluated | rejected
    repair_notes: list[str] = field(default_factory=list)
    # Free-form worker exploration notes (variants tried, probe results, why
    # this one was chosen, dead ends). Passed down the lineage to descendant
    # workers (lineage_trail), included for top candidates in the digest, and
    # summarized by the Curator.
    worker_notes: str = ""
    created_at: float = field(default_factory=time.time)
    # id of the worker LLM call that produced this candidate (links the node to
    # its session transcript in agent_logs/).
    llm_call_id: str | None = None

    @property
    def F(self) -> float:
        return self.evaluation.F_family if self.evaluation else 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "parent_ids": self.parent_ids,
            "requested_level": self.requested_level,
            "mutation_level": self.mutation_level,
            "actual_levels": self.actual_levels,
            "edge_changed_axes": self.edge_changed_axes,
            "task_kind": self.task_kind,
            "idea_id": self.idea_id,
            "tags": self.tags,
            "family_id": self.family_id,
            "family_created": self.family_created,
            "spec": self.spec,
            "build_components_src": self.build_components_src,
            "generate_src": self.generate_src,
            "evaluation": self.evaluation.to_dict() if self.evaluation else None,
            "status": self.status,
            "repair_notes": self.repair_notes,
            "worker_notes": self.worker_notes,
            "created_at": self.created_at,
            "llm_call_id": self.llm_call_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        ev = d.get("evaluation")
        return cls(
            id=d["id"],
            parent_ids=list(d.get("parent_ids") or []),
            requested_level=d.get("requested_level", ""),
            mutation_level=d.get("mutation_level", "L1"),
            actual_levels=[x for x in (d.get("actual_levels") or [])
                           if x in LEVELS],
            edge_changed_axes={
                str(parent_id): [x for x in (axes or []) if x in LEVELS]
                for parent_id, axes in
                (d.get("edge_changed_axes") or {}).items()
            },
            task_kind=d.get("task_kind", "auto_refine"),
            idea_id=d.get("idea_id"),
            tags=list(d.get("tags") or []),
            family_id=str(d.get("family_id") or ""),
            family_created=bool(d.get("family_created", False)),
            spec=dict(d.get("spec") or {}),
            build_components_src=d.get("build_components_src", ""),
            generate_src=d.get("generate_src", ""),
            evaluation=Evaluation.from_dict(ev) if ev else None,
            status=d.get("status", "proposed"),
            repair_notes=list(d.get("repair_notes") or []),
            worker_notes=d.get("worker_notes", ""),
            created_at=float(d.get("created_at") or 0.0),
            llm_call_id=d.get("llm_call_id"),
        )


# --------------------------------------------------------------------------- #
# Idea                                                                        #
# --------------------------------------------------------------------------- #
@dataclass
class Idea:
    """An exploration direction to be tried. Proposed by the Researcher,
    prioritized by the Curator, and dispatched to a Worker by the Scheduler."""
    id: str = field(default_factory=lambda: new_id("idea"))
    title: str = ""
    level: str = "L1"
    proposal: str = ""
    # L4 is a research intent, not an implementation. The Researcher/Curator may
    # propose a new H(t); the Worker decides whether to reuse or create a family
    # and delivers an executable build_group(t).
    l4_intent: dict = field(default_factory=dict)
    # used by the Scheduler to match parents: group_family / subgroup_schema /
    # score_range / tags / n_such (number of parents when several are needed)
    target_parent_filter: dict = field(default_factory=dict)
    # greenfield only means parentless: the Scheduler dispatches with
    # parents=[]. Whether a new family is created is decided separately by
    # l4_intent / the Worker's final family_action.
    greenfield: bool = False
    lesson_id: str | None = None            # lesson targeted by a validation/ablation idea
    tags: list[str] = field(default_factory=list)
    priority: float = 0.5                   # set once (static) by the Curator at creation;
    #                                         computed from priority_factors with fixed weights
    priority_factors: dict = field(default_factory=dict)   # five 0-10 dimension scores (for auditing)
    priority_rationale: str = ""            # Curator's one-sentence rationale for the scores (for auditing)
    status: str = "queued"                  # queued | running | done | dropped
    source: str = "curator"                 # diagnostic: curator | council | mock
    created_at: float = field(default_factory=time.time)
    match_misses: int = 0                   # consecutive failures to match a parent
    # Reason for dropping (GM.filter_diagnosis: how many candidates survive each
    # filter condition). Written into the dropped row of ideas_history so that
    # later councils see which key blocked the idea, not just "dropped".
    drop_reason: str = ""
    # Outcome record (written when backprop marks the idea done):
    # {node_id, F/credible_F (for judgement), raw_F (for auditing),
    # failure_reason, is_elite, niche, beat_parent, seq}. The ideas_history /
    # progress sections of the digest read it directly; without it, later
    # councils could not see that the idea was tried and how it turned out.
    outcome: dict | None = None
    # Semantic settlement of a validation/ablation idea. done + lesson_id +
    # settlement is None = pending settlement; verdict is one of
    # support/counter/inconclusive. The framework updates the lesson record;
    # the LLM only judges the polarity.
    settlement: dict | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "title": self.title, "level": self.level,
            "proposal": self.proposal,
            "l4_intent": self.l4_intent,
            "target_parent_filter": self.target_parent_filter,
            "greenfield": self.greenfield,
            "lesson_id": self.lesson_id, "tags": self.tags,
            "priority": self.priority, "priority_factors": self.priority_factors,
            "priority_rationale": self.priority_rationale, "status": self.status,
            "source": self.source, "created_at": self.created_at,
            "match_misses": self.match_misses,
            "drop_reason": self.drop_reason,
            "outcome": self.outcome,
            "settlement": self.settlement,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Idea":
        return cls(
            id=d.get("id") or new_id("idea"),
            title=d.get("title", ""),
            level=d.get("level", "L1") if d.get("level") in LEVELS else "L1",
            proposal=d.get("proposal", ""),
            l4_intent=dict(d.get("l4_intent") or {}),
            target_parent_filter=dict(d.get("target_parent_filter") or {}),
            greenfield=bool(d.get("greenfield") or False),
            lesson_id=d.get("lesson_id"),
            tags=list(d.get("tags") or []),
            priority=float(d.get("priority") if d.get("priority") is not None else 0.5),
            priority_factors=dict(d.get("priority_factors") or {}),
            priority_rationale=d.get("priority_rationale", ""),
            status=d.get("status", "queued"),
            source=d.get("source", "curator"),
            created_at=float(d.get("created_at") or time.time()),
            match_misses=int(d.get("match_misses") or 0),
            drop_reason=str(d.get("drop_reason") or ""),
            outcome=(dict(d["outcome"])
                     if isinstance(d.get("outcome"), dict) else None),
            settlement=(dict(d["settlement"])
                        if isinstance(d.get("settlement"), dict) else None),
        )


# --------------------------------------------------------------------------- #
# High-budget QDistEvol verification request                                  #
# --------------------------------------------------------------------------- #
@dataclass
class VerificationRequest:
    """High-budget QDistEvol task, requested by the Curator, that tightens the
    distance upper bound of an existing ``node_id + t``.

    It is not a mutation Idea: it matches no parent, is not dispatched to a
    regular Worker, creates no child Node and does not consume the search
    candidate budget. A dedicated verification runner executes it
    asynchronously with a fixed profile and writes the result back to the
    original Node.
    """
    id: str = field(default_factory=lambda: new_id("verify"))
    node_id: str = ""
    t: int = 0
    reason: str = ""
    profile: str = "qdist_1m_xz_4seeds"
    status: str = "queued"
    source: str = "curator"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    matrix_hash: str = ""
    matrix_relpath: str = ""
    candidate_roles: list[str] = field(default_factory=list)
    researcher_recommendations: list[dict] = field(default_factory=list)
    curator_mode: str = ""
    result: dict | None = None
    error: str = ""
    # Failure back-off record: evaluated_count at the time of failure (None =
    # not failed, or legacy record). The eligible pool uses it for cool-down and
    # for removing pairs after repeated failures, so that the same (node, t) is
    # not requested over and over.
    failed_at_count: int | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "node_id": self.node_id, "t": self.t,
            "reason": self.reason, "profile": self.profile,
            "status": self.status, "source": self.source,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "matrix_hash": self.matrix_hash,
            "matrix_relpath": self.matrix_relpath,
            "candidate_roles": self.candidate_roles,
            "researcher_recommendations": self.researcher_recommendations,
            "curator_mode": self.curator_mode,
            "result": self.result, "error": self.error,
            "failed_at_count": self.failed_at_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VerificationRequest":
        status = str(d.get("status") or "queued")
        return cls(
            id=d.get("id") or new_id("verify"),
            node_id=str(d.get("node_id") or ""),
            t=int(d.get("t") or 0),
            reason=str(d.get("reason") or "")[:2000],
            profile=str(d.get("profile") or "qdist_1m_xz_4seeds"),
            status=(status if status in VERIFICATION_STATUSES else "queued"),
            source=str(d.get("source") or "curator"),
            created_at=float(d.get("created_at") or time.time()),
            updated_at=float(d.get("updated_at") or time.time()),
            matrix_hash=str(d.get("matrix_hash") or ""),
            matrix_relpath=str(d.get("matrix_relpath") or ""),
            candidate_roles=list(d.get("candidate_roles") or []),
            researcher_recommendations=[
                dict(item) for item in (d.get("researcher_recommendations") or [])
                if isinstance(item, dict)
            ],
            curator_mode=str(d.get("curator_mode") or ""),
            result=(dict(d["result"]) if isinstance(d.get("result"), dict)
                    else None),
            error=str(d.get("error") or "")[:2000],
            failed_at_count=(int(d["failed_at_count"])
                             if d.get("failed_at_count") is not None else None),
        )


# --------------------------------------------------------------------------- #
# Lesson                                                                      #
# --------------------------------------------------------------------------- #
@dataclass
class Lesson:
    """The single carrier of accumulated knowledge. Its life cycle is managed
    entirely by the Curator in the slow loop.

    Confidence is not stored but computed from the evidence (Beta posterior
    mean, computed by code; the LLM cannot change it):
        confidence = (1 + prior + |support|) / (2 + prior + |support| + |counter|)
    support = evidence (nodes supporting the lesson), counter = counter_evidence
    (nodes violating it), prior = pseudo-evidence strength of hand-written
    seeds. The status of a positive lesson is assigned from its confidence by
    positive_tier (hypothesis/leaning/confirmed); anti is a separate negative
    polarity without tiering, but its confidence is computed the same way."""
    id: str = field(default_factory=lambda: new_id("lesson"))
    statement: str = ""
    status: str = "hypothesis"              # hypothesis | leaning | confirmed | anti
    evidence: list[str] = field(default_factory=list)          # supporting node ids
    counter_evidence: list[str] = field(default_factory=list)  # violating node ids
    prior: float = 0.0                      # pseudo-evidence strength of hand-written seeds (0 for LLM lessons)
    tags: list[str] = field(default_factory=list)
    # Derived automatically by GraphManager from the nodes referenced in
    # evidence/counter_evidence; the LLM cannot fill these in. Each entry
    # records the distance source of the champion t, its upper-bound /
    # historical-exact semantics and the high-budget verification profile, so
    # that natural-language text cannot misreport a credible/QDistEvol result
    # as exact. Persisted so that audits can read it directly.
    distance_evidence: list[dict] = field(default_factory=list)
    distance_source: str = ""
    is_exact: bool = False
    is_upper_bound: bool = False
    claim_validation: dict = field(default_factory=dict)
    # A new statement can explicitly supersede old ones; workers receive only
    # active lessons that no other lesson supersedes.
    supersedes: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    # Number of independent lineage evidence units, computed by GraphManager
    # from the search graph. None (not yet in a graph) falls back to the raw
    # node count, which keeps pure model/parsing unit tests simple. Not
    # persisted; recomputed from the node graph after load/write_lessons.
    _support_units: int | None = field(default=None, repr=False, compare=False)
    _counter_units: int | None = field(default=None, repr=False, compare=False)

    @property
    def confidence(self) -> float:
        """Beta posterior mean with Laplace smoothing: low with little evidence,
        high only with ample evidence, and dropping as soon as counterexamples appear."""
        s = (self._support_units if self._support_units is not None
             else len(set(self.evidence)))
        c = (self._counter_units if self._counter_units is not None
             else len(set(self.counter_evidence)))
        return (1.0 + self.prior + s) / (2.0 + self.prior + s + c)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "statement": self.statement, "status": self.status,
            "evidence": self.evidence, "counter_evidence": self.counter_evidence,
            "prior": self.prior, "tags": self.tags,
            "distance_evidence": self.distance_evidence,
            "distance_source": self.distance_source,
            "is_exact": self.is_exact,
            "is_upper_bound": self.is_upper_bound,
            "claim_validation": self.claim_validation,
            "supersedes": self.supersedes,
            "confidence": round(self.confidence, 3),   # for read-only consumers (summary)
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Lesson":
        status = d.get("status", "hypothesis")
        return cls(
            id=d.get("id") or new_id("lesson"),
            statement=d.get("statement", ""),
            status=status if status in LESSON_STATUSES else "hypothesis",
            evidence=list(d.get("evidence") or []),
            counter_evidence=list(d.get("counter_evidence") or []),
            prior=float(d.get("prior") or 0.0),
            tags=list(d.get("tags") or []),
            distance_evidence=list(d.get("distance_evidence") or []),
            distance_source=str(d.get("distance_source") or ""),
            is_exact=bool(d.get("is_exact", False)),
            is_upper_bound=bool(d.get("is_upper_bound", False)),
            claim_validation=dict(d.get("claim_validation") or {}),
            supersedes=list(d.get("supersedes") or []),
            created_at=float(d.get("created_at") or time.time()),
        )


# --------------------------------------------------------------------------- #
# Execution unit between Scheduler and Worker (not persisted; Node is the     #
# persistent object)                                                          #
# --------------------------------------------------------------------------- #
@dataclass
class TaskUnit:
    """Output of Scheduler.select(): the smallest work package for one worker.

    idea is None for automatic refinement (auto_refine). parents are full
    Nodes (read-only for the worker)."""
    kind: str                               # auto_refine | idea | kpush
    level: str
    parents: list[Any]                      # list[Node]
    idea: Idea | None = None
    priority_score: float = 0.0
    # kpush trigger data (n/k/d of the parent's champion row, potential score,
    # current record of this weight class, dedup key), used in the worker prompt
    # and for cancelling the dispatch; None for other tasks.
    directive: dict | None = None
    id: str = field(default_factory=lambda: new_id("task"))

    @property
    def idea_id(self) -> str | None:
        return self.idea.id if self.idea else None
