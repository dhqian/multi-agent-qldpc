"""Researcher Council: a meeting of three expert researchers.

Three fixed stages, no open-ended debate:
  A. Independent proposals: the three experts run in parallel without seeing each
     other's proposals. Independence comes from three separate calls; a single
     call role-playing three experts cannot provide it.
  B. Cross-critique: each expert sees the other two experts' proposals and
     critiques them from their own field (one round).
  C. Curator synthesis (in curator.synthesize, not in this module).

Researchers read the digest only; all output goes to the Curator and is never
written to storage directly. One meeting yields at most council_max_ideas
proposals (budget control).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from bp_search.llm.client import (LLMClient, LLMError, RateLimitError,
                                  extract_json)
from bp_search.llm import prompts

EXPERTS = ("researcher_group_theory", "researcher_bp_construction",
           "researcher_decoding")

QUORUM = 2          # minimum successful stage-A experts for a valid meeting (one failure out of three does not void it)


class CouncilQuorumError(LLMError):
    """Fewer than QUORUM experts succeeded in stage A: the whole meeting fails.

    ``rate_limited`` records whether any failure was due to rate limiting; the main
    loop uses it to decide whether to reconvene the meeting automatically once the
    API recovers (otherwise stall-triggered meetings can all be lost to rate
    limiting, leaving a long stretch of candidates without council guidance)."""

    def __init__(self, message: str, *, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


class ResearcherCouncil:
    def __init__(self, client: LLMClient, model: str,
                 max_ideas_total: int = 10, parallel: bool = True,
                 allowed_tools: list[str] | None = None,
                 max_turns: int = 8, max_budget_usd: float | None = None,
                 effort: str | None = None,
                 weight_class_objective: bool = False,
                 d_cap: float = 0.0, weight_domain: tuple | None = None):
        self.client = client
        self.model = model
        self.max_ideas_total = max_ideas_total
        self.parallel = parallel
        self.effort = effort           # reasoning effort (""/None = SDK default, high)
        # allowed_tools is injected per role by main_loop: read-only offline
        # measurement tools (mcp__qec__*) + online literature tools
        # (mcp__arxiv__* / mcp__exa__*, researchers only). Empty when the SDK is
        # missing or all tools are disabled -> experts reason from domain knowledge only.
        self.allowed_tools = allowed_tools or []
        self.max_turns = max_turns
        self.max_budget_usd = max_budget_usd
        # State the objective per overall_weight class (off = base system prompt text)
        self.weight_class_objective = bool(weight_class_objective)
        # Absolute cap on the distance term / non-default weight domain
        # (0/None = base system prompt text)
        self.d_cap = float(d_cap or 0.0)
        self.weight_domain = tuple(weight_domain) if weight_domain else None

    @staticmethod
    def _failure_note(exc: Exception) -> str:
        """Failure entry for the quorum ledger.

        The ledger is passed verbatim with the package into the synthesize prompt
        (agent-visible), which must be English only. The raw exception text from
        agent_client is log wording (it may quote API error bodies, CLI output or
        local paths) and must never be passed through, so only a fixed English
        category is returned here. Full exception details remain available in
        llm_calls.jsonl / agent_logs."""
        if isinstance(exc, RateLimitError):
            kind = "rate_limited"
        elif isinstance(exc, LLMError):
            kind = "call_failed"
        else:
            kind = "unexpected_error"
        return f"{type(exc).__name__}: {kind}"

    def run(self, digest: dict) -> dict:
        """Return the proposals/critiques plus structured verification
        recommendations restricted to the valid candidate pool."""
        candidate_rows = [
            row for row in (digest.get("verification_candidates") or [])
            if isinstance(row, dict)
        ]
        candidate_keys = {
            (str(row.get("node_id") or ""), int(row.get("t") or 0))
            for row in candidate_rows
            if row.get("node_id") and row.get("t")
        }
        candidate_rank = {
            (str(row.get("node_id")), int(row.get("t"))): i
            for i, row in enumerate(candidate_rows)
        }

        # ---- Stage A: independent proposals ---------------------------------- #
        # Per-expert fault tolerance: one expert's failed call (rate limit/budget/
        # timeout/SDK glitch) does not void the meeting; CouncilQuorumError is
        # raised only when fewer than QUORUM succeed. A successful call with
        # unparsable JSON still counts as attendance (the API is healthy, the
        # output is just empty).
        def propose(expert: str) -> dict:
            empty = {"proposals": [], "recommendations": [],
                     "rejected_recommendations": []}
            try:
                text = self.client.run_role(
                    system=prompts.researcher_system(
                        expert, self.weight_class_objective,
                        self.d_cap, self.weight_domain),
                    user=prompts.researcher_propose_user(digest),
                    model=self.model, role=expert,
                    allowed_tools=self.allowed_tools, max_turns=self.max_turns,
                    max_budget_usd=self.max_budget_usd, effort=self.effort)
            except Exception as exc:  # noqa: BLE001 — a failed expert is recorded as absent
                return {**empty, "ok": False,
                        "rate_limited": isinstance(exc, RateLimitError),
                        "error": self._failure_note(exc)}
            try:
                data = extract_json(text)
                props = data.get("proposals") if isinstance(data, dict) else data
                raw_recs = (data.get("verification_recommendations")
                            if isinstance(data, dict) else [])
                recs, rejected, seen = [], [], set()
                for item in raw_recs or []:
                    if not isinstance(item, dict):
                        continue
                    node_id = str(item.get("node_id") or "").strip()
                    try:
                        t = int(item.get("t"))
                    except (TypeError, ValueError):
                        continue
                    key = (node_id, t)
                    if not node_id or t <= 0 or key in seen:
                        continue
                    seen.add(key)
                    record = {
                        "node_id": node_id, "t": t, "researcher": expert,
                        "reason": str(item.get("reason") or "")[:1000],
                    }
                    if key not in candidate_keys:
                        rejected.append({**record,
                                         "rejection": "outside_verification_pool"})
                        continue
                    if len(recs) < 3:
                        recs.append(record)
                return {
                    "proposals": [p for p in (props or [])
                                  if isinstance(p, dict)][:5],
                    "recommendations": recs,
                    "rejected_recommendations": rejected,
                    "ok": True, "rate_limited": False, "error": "",
                }
            except LLMError:
                return {"proposals": [], "recommendations": [],
                        "rejected_recommendations": [],
                        "ok": True, "rate_limited": False, "error": ""}

        if self.parallel:
            with ThreadPoolExecutor(max_workers=len(EXPERTS)) as pool:
                results = list(pool.map(propose, EXPERTS))
            stage_a = dict(zip(EXPERTS, results))
        else:
            stage_a = {e: propose(e) for e in EXPERTS}

        ok_experts = [e for e in EXPERTS if stage_a[e].get("ok")]
        stage_a_failures = {e: stage_a[e].get("error", "")
                            for e in EXPERTS if not stage_a[e].get("ok")}
        if len(ok_experts) < QUORUM:
            n_rate_limited = sum(
                1 for e in stage_a_failures
                if stage_a[e].get("rate_limited"))
            # The exception message stays English because everything agent-visible
            # must be English. The ledger (including the stage_a_failures embedded
            # here) goes with the package into the synthesize prompt, so every
            # failure entry is mapped by _failure_note to an English category and
            # never carries agent_client's raw exception text.
            raise CouncilQuorumError(
                f"only {len(ok_experts)}/{len(EXPERTS)} experts delivered "
                f"stage-A proposals (quorum {QUORUM}): {stage_a_failures}",
                rate_limited=n_rate_limited > 0)
        proposals = {e: stage_a[e]["proposals"] for e in EXPERTS}

        # Budget: at most max_ideas_total proposals per meeting, taken round-robin
        # one per expert, so the first expert cannot use up the quota and leave
        # the other two with nothing (each propose() is already capped at [:5]).
        kept: dict[str, list[dict]] = {e: [] for e in EXPERTS}
        remaining = self.max_ideas_total
        depth = max((len(v) for v in proposals.values()), default=0)
        for i in range(depth):
            for expert in EXPERTS:
                if remaining <= 0:
                    break
                if i < len(proposals[expert]):
                    kept[expert].append(proposals[expert][i])
                    remaining -= 1
            if remaining <= 0:
                break
        proposals = kept

        # ---- Stage B: cross-critique (one round, stage-A attendees only) ------- #
        # A failed critic only loses their own critique (recorded in
        # critique_failures); the proposals still go to synthesis.
        critique_failures: dict[str, str] = {}

        def critique(expert: str) -> list[dict]:
            others = [dict(p, proposed_by=e) for e in EXPERTS if e != expert
                      for p in proposals[e]]
            if not others:
                return []
            try:
                text = self.client.run_role(
                    system=prompts.researcher_system(
                        expert, self.weight_class_objective,
                        self.d_cap, self.weight_domain),
                    user=prompts.researcher_critique_user(digest, others),
                    model=self.model, role=expert,
                    allowed_tools=self.allowed_tools, max_turns=self.max_turns,
                    max_budget_usd=self.max_budget_usd, effort=self.effort)
            except Exception as exc:  # noqa: BLE001 — a missing critique does not void the meeting
                critique_failures[expert] = self._failure_note(exc)
                return []
            try:
                data = extract_json(text)
                crits = data.get("critiques") if isinstance(data, dict) else data
                return [c for c in (crits or []) if isinstance(c, dict)]
            except LLMError:
                return []

        if self.parallel:
            with ThreadPoolExecutor(max_workers=len(ok_experts)) as pool:
                crit_results = list(pool.map(critique, ok_experts))
            critiques = dict(zip(ok_experts, crit_results))
        else:
            critiques = {e: critique(e) for e in ok_experts}
        for expert in EXPERTS:            # absentees get empty critiques, so the package structure stays the same downstream
            critiques.setdefault(expert, [])

        merged: dict[tuple[str, int], dict] = {}
        rejected_recommendations: list[dict] = []
        for expert in EXPERTS:
            rejected_recommendations.extend(
                stage_a[expert]["rejected_recommendations"])
            for rec in stage_a[expert]["recommendations"]:
                key = (rec["node_id"], rec["t"])
                entry = merged.setdefault(key, {
                    "node_id": rec["node_id"], "t": rec["t"],
                    "recommendations": [],
                })
                entry["recommendations"].append({
                    "researcher": rec["researcher"],
                    "reason": rec["reason"],
                })
        recommendations = sorted(
            merged.values(),
            key=lambda item: candidate_rank.get(
                (item["node_id"], item["t"]), len(candidate_rank)))
        return {
            "proposals": proposals,
            "critiques": critiques,
            # Attendance ledger: goes with the package into the synthesize prompt
            # (so the synthesizer knows who was absent) and into the main-loop
            # logs and checkpoints for later review.
            "quorum": {
                "proposed": ok_experts,
                "stage_a_failures": stage_a_failures,
                "critique_failures": critique_failures,
            },
            "verification_recommendations": recommendations,
            "verification_recommendations_rejected": rejected_recommendations,
        }
