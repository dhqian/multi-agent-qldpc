"""Curator: moderator / bookkeeper, the only LLM with write permission.

Two entry points:
  * summarize(digest_light, pairs)   -- every curator_every candidates: aggregate scan +
                                        contrast-pair analysis -> new/promoted/
                                        demoted lessons + validation/ablation ideas
  * synthesize(package, digest_full) -- after each council meeting: synthesize the
                                        three experts' proposals and critiques ->
                                        3-5 ideas + lesson-library updates

It only returns objects; the actual writes (gm.write_lessons / scheduler.enqueue)
are executed by the main loop.
"""
from __future__ import annotations

import re

from bp_search.llm.client import LLMClient, LLMError, extract_json
from bp_search.llm import prompts
from bp_search.models import (LESSON_STATEMENT_MAX_CHARS, LEVELS, Idea, Lesson,
                              VerificationRequest, positive_tier)


def _recompute_status(lesson: Lesson) -> Lesson:
    """Assign a positive lesson its tier (confirmed/leaning/hypothesis) from its
    confidence; anti is a separate polarity and is left unchanged. The confidence is
    computed by the framework from the support/counter-example counts (Beta mean);
    a "confirmed" status claimed by the LLM is ignored here and the evidence decides.
    This is the core of soft confirmation: confirmation has to be earned, and enough
    counter-examples demote a lesson automatically."""
    if lesson.status != "anti":
        lesson.status = positive_tier(lesson.confidence)
    return lesson


def _parse_lessons(raw, existing: dict[str, Lesson], *,
                   return_aliases: bool = False):
    """Parse a batch of lessons and map the LLM's temporary ids for new lessons to
    the framework's canonical ids.

    The statement of a lesson that already has evidence or a prior is frozen: a
    semantic revision must create a new lesson + supersedes, so a claim cannot be
    changed in place while keeping its old evidence. evidence/counter_evidence are
    always mutually exclusive; the explicit polarity that appears last wins.
    """
    out: list[Lesson] = []
    aliases: dict[str, str] = {}
    records: list[tuple[dict, Lesson, bool]] = []
    for d in raw or []:
        if not isinstance(d, dict) or not d.get("statement"):
            continue
        lid = str(d.get("id") or "").strip() or None
        statement = str(d.get("statement") or "").strip()
        existing_lesson = existing.get(lid) if lid else None
        statement_is_frozen = bool(
            existing_lesson and (existing_lesson.evidence
                                 or existing_lesson.counter_evidence
                                 or existing_lesson.prior > 0))
        # Updates to a frozen claim use only the canonical statement, so however
        # long the text the LLM repeats, evidence is still recorded. New claims and
        # still-editable drafts without evidence must respect the hard length limit;
        # they are rejected rather than truncated (truncation could change the meaning).
        if (not statement_is_frozen
                and len(statement) > LESSON_STATEMENT_MAX_CHARS):
            continue
        if lid and lid in existing:
            lesson, is_new = existing[lid], False
        else:
            # New lessons do not keep the LLM id; it only serves as a temporary
            # reference within this batch. prior may still be set only by the seed loader.
            payload = {k: v for k, v in d.items()
                       if k not in ("id", "prior", "supersedes")}
            payload["statement"] = statement
            lesson = Lesson.from_dict(payload)
            is_new = True
            if lid:
                aliases[lid] = lesson.id
        out.append(lesson)
        records.append((d, lesson, is_new))

    known_ids = set(existing) | {lesson.id for lesson in out}
    for d, lesson, is_new in records:
        # Drafts without evidence may be reworded; once there is evidence or a
        # prior the claim is frozen and a revision needs a new superseding lesson.
        if (not is_new and not lesson.evidence and not lesson.counter_evidence
                and lesson.prior <= 0):
            lesson.statement = statement

        for ev in d.get("evidence") or []:
            if not isinstance(ev, str) or not ev:
                continue
            if ev in lesson.counter_evidence:
                lesson.counter_evidence.remove(ev)
            if ev not in lesson.evidence:
                lesson.evidence.append(ev)
        for ev in d.get("counter_evidence") or []:
            if not isinstance(ev, str) or not ev:
                continue
            if ev in lesson.evidence:
                lesson.evidence.remove(ev)
            if ev not in lesson.counter_evidence:
                lesson.counter_evidence.append(ev)
        lesson._support_units = None
        lesson._counter_units = None
        lesson.tags = sorted(set(lesson.tags) | set(d.get("tags") or []))

        if is_new:
            refs = d.get("supersedes") or []
            if isinstance(refs, str):
                refs = [refs]
            lesson.supersedes = sorted({aliases.get(ref, ref) for ref in refs
                                        if isinstance(ref, str)
                                        and aliases.get(ref, ref) in known_ids
                                        and aliases.get(ref, ref) != lesson.id})

        # The LLM sets the polarity; the positive tier is still computed by the
        # framework from the evidence, ignoring a self-assigned "confirmed".
        incoming = d.get("status")
        if incoming == "anti":
            lesson.status = "anti"
        elif incoming in ("hypothesis", "leaning", "confirmed"):
            lesson.status = "hypothesis"
        _recompute_status(lesson)

    return (out, aliases) if return_aliases else out


# Per-factor weights for idea.priority (they correspond exactly to the priority
# scoring section of the prompt). Weights reflect how well each factor can be
# judged in advance: expected_quality is lowest (that is the Evaluator's job; an
# LLM guess of d is noise), feasibility is highest (DOMAIN_RULES can decide it).
# The result is normalized by the weight sum, so the weights need not add up to 1.
PRIORITY_WEIGHTS = {
    "feasibility": 0.25, "beyond_lp": 0.20, "controlled": 0.20,
    "novelty": 0.20, "expected_quality": 0.10,
}
_PRIORITY_W_SUM = sum(PRIORITY_WEIGHTS.values())


def _priority_from_factors(factors) -> float | None:
    """Combine the five 0-10 factor scores with fixed weights into a 0-1 priority.
    Missing factors count as a neutral 5 (all 5 -> 0.5, the same as the default);
    if factors is not a dict or has no numeric factor at all, return None (the
    caller falls back to a directly given priority). The weights are fixed in code
    and cannot be changed by the LLM."""
    if not isinstance(factors, dict):
        return None
    if not any(isinstance(factors.get(k), (int, float)) for k in PRIORITY_WEIGHTS):
        return None
    total = 0.0
    for k, w in PRIORITY_WEIGHTS.items():
        try:
            v = float(factors.get(k, 5))
        except (TypeError, ValueError):
            v = 5.0
        total += w * min(10.0, max(0.0, v))
    return min(1.0, max(0.0, total / (10.0 * _PRIORITY_W_SUM)))


# --------------------------------------------------------------------------- #
# Measurement-only guard                                                      #
#                                                                              #
# Design pitfalls this guard avoids: (1) trigger words without word boundaries #
# ("EXACTLY"/"exact_proven" matching exact, "rung" matching run,              #
# "measured/measurement" matching measure) would discard prose that merely    #
# describes the parent's evidence; (2) a single-veto rule would kill a        #
# construction proposal that ends with one sentence asking for a distance     #
# measurement; (3) a drop reason containing a trigger word would get a        #
# rewritten idea that quotes it blocked again, a self-perpetuating loop.      #
#                                                                              #
# Rule: drop only pure measurement requests that do nothing except ask for a  #
# distance number. After a measurement regex matches, construction signals    #
# are checked, and anything with construction content passes. The guard is   #
# only candidate-budget hygiene: workers have no high-budget distance tools   #
# anyway (enforced by the per-role allowlist in agent_tools), so borderline   #
# items with construction content are let through rather than risk killing a  #
# structural proposal. The drop reason contains no trigger word and includes  #
# the matched fragment (the match may lie beyond the stored 500-character     #
# proposal excerpt, so it would otherwise be invisible afterwards).           #
# --------------------------------------------------------------------------- #
_EXACT_JOB_RE = re.compile(
    r"(?:(?<![\w-])exact(?![\w-])|\bMILP\b|\bCP-SAT\b).{0,40}"
    r"(?:\bdistances?\b|码距|\bproofs?\b|证明)|"
    r"(?:\bdistances?\b|码距).{0,40}"
    r"(?:(?<![\w-])exact(?![\w-])|\bMILP\b|\bCP-SAT\b|\bproofs?\b|证明)",
    re.IGNORECASE)
_MEASURE_VERB = (r"\b(?:re-?run(?:ning)?|run(?:ning)?|measure|measuring"
                 r"|re-?check(?:ing)?|re-?comput(?:e|ing))\b"
                 r"|复核|重测|重跑|测量|计算")
_DIST_WORD = r"\bQDist\w*|\bdistances?\b|码距|距离"
_MEASUREMENT_JOB_RE = re.compile(
    f"(?:{_MEASURE_VERB}).{{0,50}}(?:{_DIST_WORD})|"
    f"(?:{_DIST_WORD}).{{0,50}}(?:{_MEASURE_VERB})|"
    rf"(?:\bmillions?\b|百万|\b10\^?6\b|\b1e6\b|\b1m\b).{{0,40}}"
    rf"(?:{_DIST_WORD}|\biterations?\b)|"
    rf"(?:{_DIST_WORD}).{{0,40}}(?:\bmillions?\b|百万|\b1m\b|\bbudget\b|预算)",
    re.IGNORECASE)
# Construction signals: any match marks the item as a mutation proposal with
# construction content, and it passes. Deliberately broad: a false pass costs
# an occasional wasted worker slot, a false drop loses a whole structural direction.
_CONSTRUCTION_SIGNAL_RE = re.compile(
    r"\b(?:sub-?groups?|cosets?|generators?|stabili[sz]ers?|orbits?|hosts?"
    r"|famil(?:y|ies)|shapes?|torsion|semi-?direct|wreath|metacyclic|dihedral"
    r"|dicyclic|abelian|quaternion|conjuga\w+|extensions?|monomials?"
    r"|exponents?|blocks?|mutat\w*|swap\w*|register\w*|lift\w*|bivariate"
    r"|build_components|PSL|Sylow)\b"
    r"|(?<!in )(?<!-)\bterms?\b"
    r"|子群|陪集|生成元|构造|突变|变异|宿主|轨道|扭转|新族|换群",
    re.IGNORECASE)


def _parse_ideas(raw, source: str, cap: int, *,
                 lesson_aliases: dict[str, str] | None = None,
                 valid_lesson_ids: set[str] | None = None) -> list[Idea]:
    out = []
    queued = 0
    aliases = lesson_aliases or {}
    for d in raw or []:
        if not isinstance(d, dict) or not d.get("title"):
            continue
        # A pure measurement request must not pose as a mutation Idea for an
        # ordinary Worker (it belongs in verifications). Criterion: a measurement
        # regex matches AND the text has no construction signal; see the
        # module-level comment above. verify/confirm are too common in mutation
        # prose ("verify the distance improves") to be used as a criterion.
        # Matching items are not dropped silently: they are recorded as dropped
        # in ideas_history.
        text = f"{d.get('title', '')} {d.get('proposal', '')}"
        exact_job = _EXACT_JOB_RE.search(text)
        guard_hit = exact_job or _MEASUREMENT_JOB_RE.search(text)
        if guard_hit and not _CONSTRUCTION_SIGNAL_RE.search(text):
            dropped = Idea(
                title=str(d.get("title"))[:200],
                level=d.get("level") if d.get("level") in LEVELS else "L1",
                proposal=str(d.get("proposal") or "")[:500],
                tags=[str(t) for t in (d.get("tags") or [])][:6],
                status="dropped", source=source,
                # The wording deliberately avoids every trigger word (a reason such
                # as "measurement-only distance request" would itself match the
                # regex, and rewrites quoting it would be blocked in turn).
                drop_reason=(
                    "asks only for a tighter d bound and proposes no structural "
                    "change; such jobs belong in the verifications field, never "
                    "a Worker idea"
                    + (" (solver-proof jobs are retired outright)"
                       if exact_job else "")
                    + f" [guard hit: {guard_hit.group(0)[:80]!r}]"))
            out.append(dropped)
            continue
        raw_lid = d.get("lesson_id")
        if raw_lid:
            lesson_id = aliases.get(raw_lid, raw_lid)
            # The validation foreign key must resolve within the creating batch;
            # unknown/abbreviated ids are not queued.
            if valid_lesson_ids is not None and lesson_id not in valid_lesson_ids:
                continue
            d = dict(d, lesson_id=lesson_id)
        if d.get("level") not in LEVELS:
            d = dict(d, level="L1")
        intent = d.get("l4_intent")
        if isinstance(intent, dict):
            intent = dict(intent)
            mode = str(intent.get("mode") or "worker_decide")
            if mode not in ("reuse", "propose_new", "worker_decide"):
                mode = "worker_decide"
            if mode == "reuse" and not str(
                    intent.get("family_id") or "").strip():
                mode = "worker_decide"
            if mode == "propose_new" and (
                    not str(intent.get("host_definition") or "").strip()
                    or not str(intent.get("parameter_domain") or "").strip()):
                mode = "worker_decide"
            intent["mode"] = mode
            d = dict(d, l4_intent=intent)
        elif d.get("level") == "L4":
            d = dict(d, l4_intent={"mode": "worker_decide"})
        # Prefer the priority computed from the factor scores; without factors fall
        # back to a directly given priority (backward compatible)
        computed = _priority_from_factors(d.get("priority_factors"))
        if computed is not None:
            d = dict(d, priority=computed)
        else:
            try:
                d = dict(d, priority=min(1.0, max(0.0,
                                                  float(d.get("priority", 0.5)))))
            except (TypeError, ValueError):
                d = dict(d, priority=0.5)
        idea = Idea.from_dict({k: v for k, v in d.items() if k != "id"})
        idea.source = source
        out.append(idea)
        queued += 1
        if queued >= cap:           # recorded dropped entries do not count against the idea cap
            break
    return out


def _parse_verifications(raw, source: str, cap: int = 3
                         ) -> list[VerificationRequest]:
    """Parse the Curator's top-budget QDistEvol requests; the profile is fixed and
    the LLM cannot change the budget."""
    cap = max(0, int(cap))
    if cap == 0:
        return []
    out: list[VerificationRequest] = []
    seen: set[tuple[str, int]] = set()
    for d in raw or []:
        if not isinstance(d, dict):
            continue
        node_id = str(d.get("node_id") or "").strip()
        try:
            t = int(d.get("t"))
        except (TypeError, ValueError):
            continue
        if not node_id or t <= 0 or (node_id, t) in seen:
            continue
        seen.add((node_id, t))
        out.append(VerificationRequest(
            node_id=node_id, t=t,
            reason=str(d.get("reason") or "")[:2000],
            profile="qdist_1m_xz_4seeds", source=source))
        if len(out) >= cap:
            break
    return out


def _parse_settlements(raw, pending: list[dict]) -> list[dict]:
    """Accept only one-to-one, three-valued (support/counter/inconclusive) verdicts
    on the currently pending validations."""
    expected = {p.get("idea_id"): p for p in pending if p.get("idea_id")}
    out, seen = [], set()
    for d in raw or []:
        if not isinstance(d, dict):
            continue
        idea_id = d.get("idea_id")
        target = expected.get(idea_id)
        verdict = d.get("verdict")
        if (not target or idea_id in seen
                or verdict not in ("support", "counter", "inconclusive")):
            continue
        lesson_id = d.get("lesson_id") or target.get("lesson_id")
        if lesson_id != target.get("lesson_id"):
            continue
        seen.add(idea_id)
        out.append({"idea_id": idea_id, "lesson_id": lesson_id,
                    "verdict": verdict, "reason": str(d.get("reason") or "")[:1000]})
    return out


class Curator:
    def __init__(self, client: LLMClient, model: str,
                 max_ideas_summarize: int = 2, max_ideas_synthesize: int = 5,
                 allowed_tools: list[str] | None = None,
                 max_turns: int = 6, max_budget_usd: float | None = None,
                 effort: str | None = None, max_verifications: int = 3,
                 weight_class_objective: bool = False,
                 d_cap: float = 0.0, weight_domain: tuple | None = None):
        self.client = client
        self.model = model
        self.max_ideas_summarize = max_ideas_summarize
        self.max_ideas_synthesize = max_ideas_synthesize
        self.max_verifications = max(0, int(max_verifications))
        # main_loop injects allowed_tools per role (read-only measurement tools);
        # empty when the SDK is missing or skills_enabled=false
        self.allowed_tools = allowed_tools or []
        self.max_turns = max_turns
        self.max_budget_usd = max_budget_usd
        self.effort = effort           # reasoning effort (""/None = SDK default, high)
        self._pending_verifications: list[VerificationRequest] = []
        # State the objective per overall_weight class (off = base system prompt text)
        self.weight_class_objective = bool(weight_class_objective)
        # Absolute cap on the distance term / non-default weight domain
        # (0/None = base system prompt text)
        self.d_cap = float(d_cap or 0.0)
        self.weight_domain = tuple(weight_domain) if weight_domain else None

    def take_verification_requests(self) -> list[VerificationRequest]:
        """Take the requests parsed by the last summarize/synthesize call (kept
        separate so the existing return-value protocol is unchanged)."""
        out, self._pending_verifications = self._pending_verifications, []
        return out

    # ------------------------------------------------------------------ #
    def summarize(self, digest: dict, pairs: list[dict],
                  existing_lessons: dict[str, Lesson],
                  worker_notes: list[dict] | None = None,
                  pending_validations: list[dict] | None = None
                  ) -> tuple[list[Lesson], list[Idea], list[dict]]:
        self._pending_verifications = []
        pending = pending_validations or []
        text = self.client.run_role(
            system=prompts.curator_summarize_system(
                self.weight_class_objective, self.d_cap, self.weight_domain),
            user=prompts.curator_summarize_user(
                digest, pairs, worker_notes, pending_validations=pending),
            model=self.model,
            role="curator_summarize",
            allowed_tools=self.allowed_tools, max_turns=self.max_turns,
            max_budget_usd=self.max_budget_usd, effort=self.effort)
        try:
            data = extract_json(text)
        except LLMError:
            return [], [], []
        lessons, aliases = _parse_lessons(
            data.get("lessons"), existing_lessons, return_aliases=True)
        valid_lesson_ids = set(existing_lessons) | {l.id for l in lessons}
        ideas = _parse_ideas(data.get("ideas"), "curator",
                             self.max_ideas_summarize,
                             lesson_aliases=aliases,
                             valid_lesson_ids=valid_lesson_ids)
        self._pending_verifications = _parse_verifications(
            data.get("verifications"), "curator",
            cap=self.max_verifications)
        settlements = _parse_settlements(data.get("settlements"), pending)
        return lessons, ideas, settlements

    # ------------------------------------------------------------------ #
    def synthesize(self, package: dict, digest: dict,
                   existing_lessons: dict[str, Lesson]
                   ) -> tuple[list[Idea], list[Lesson]]:
        self._pending_verifications = []
        text = self.client.run_role(
            system=prompts.curator_synthesize_system(
                self.weight_class_objective, self.d_cap, self.weight_domain),
            user=prompts.curator_synthesize_user(package, digest),
            model=self.model,
            role="curator_synthesize",
            allowed_tools=self.allowed_tools, max_turns=self.max_turns,
            max_budget_usd=self.max_budget_usd, effort=self.effort)
        # A parse failure must be raised, not returned as empty: the caller has
        # already checkpointed the expert package, and only an LLMError routes it
        # to the pending-package retry path. Silently returning empty would treat
        # the whole meeting's output as "synthesized, nothing kept" and discard it
        # (e.g. when the final reply is corrupted into non-JSON by injected content).
        data = extract_json(text)
        lessons, aliases = _parse_lessons(
            data.get("lessons"), existing_lessons, return_aliases=True)
        valid_lesson_ids = set(existing_lessons) | {l.id for l in lessons}
        ideas = _parse_ideas(data.get("ideas"), "council",
                             self.max_ideas_synthesize,
                             lesson_aliases=aliases,
                             valid_lesson_ids=valid_lesson_ids)
        self._pending_verifications = _parse_verifications(
            data.get("verifications"), "council",
            cap=self.max_verifications)
        return ideas, lessons

    # ------------------------------------------------------------------ #
    def settle(self, pending_validations: list[dict]) -> list[dict]:
        """For wrap-up/retry only: judge pending validations without producing
        lessons or ideas."""
        if not pending_validations:
            return []
        text = self.client.run_role(
            system=prompts.CURATOR_SETTLE_SYSTEM,
            user=prompts.curator_settle_user(pending_validations),
            model=self.model, role="curator_settle",
            # Settlement only judges existing results and needs no measurement
            # tools; during wrap-up the scoring pool is already closed.
            allowed_tools=[], max_turns=self.max_turns,
            max_budget_usd=self.max_budget_usd, effort=self.effort)
        try:
            data = extract_json(text)
        except LLMError:
            return []
        return _parse_settlements(data.get("settlements"), pending_validations)
