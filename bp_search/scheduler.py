"""Scheduler: the arithmetic decision of what to do next.

A pure-code component. Dispatch model:
  1) Expert ideas jump the queue: queued ideas are taken by idea.priority, high to
     low, and the first one that can be matched to a parent is dispatched directly
     (no competition with auto_refine, no weighting; validation ideas are limited by
     the validation budget guard, 10% by default; greenfield only means parentless
     and is unrelated to whether a new family is created).
  1.5) kpush (kpush_enabled): a node whose champion row has d_probe above
     score_d_cap (surplus distance earns nothing) and whose potential score after
     converting all surplus distance into k (assuming k·d² is conserved) reaches the
     record of its weight class gets one task "same group, same weight, trade the
     surplus distance for k"; at most once per code (Tanner hash) and at most
     kpush_max_share of all dispatches.
  2) No dispatchable idea -> auto_refine: _sample_auto_parents(1) samples one parent
     (first an overall-weight class among the configured ones, then a niche by
     quality credible_F x family/rate coverage bonus x freshness; tied top nodes of a
     niche are drawn at random by freshness; the temperature is annealed, broad early
     and focused late), and _sample_auto_level samples the mutation level from the
     annealed mix (more L3/L4 exploration early, more L1/L2 refinement late).

Credit assignment: ancestor lineage / per-level success rates / idea outcome ledger /
concept-tag statistics. Lesson evidence is not booked mechanically here: interpreting
the polarity of validation/ablation results is left to the curator (see step 3 of
backprop).
"""
from __future__ import annotations

import json
import math
import os
import random
import time

from bp_search.graph_manager import GraphManager
from bp_search.models import Idea, Node, TaskUnit
from bp_search.score_policy import credible_score

# The two increments of barren bookkeeping (reward-sensitive freshness):
# hard = the child failed, was rejected or has F<=0 (including exact duplicates with
#        gamma=0): a wasted dispatch, heavy penalty;
# soft = the child is valid but neither entered any niche nor beat its parent:
#        mediocre output, light penalty.
# A productive child (became an elite or beat the parent) resets the count. Enters
# 1/sqrt(1+N+barren) on the same scale as the dispatch count N.
_BARREN_HARD = 2
_BARREN_SOFT = 1

# Tie detection for credible_F within a niche. Scores that are equal in theory in the
# cap-saturated regime can differ in the last floating-point digits, so == cannot be
# used; the tolerance only absorbs numerical error and does not pull genuinely
# near-equal scores into the tie pool.
_TIE_REL_TOL = 1e-9
_TIE_ABS_TOL = 1e-12


class Scheduler:
    def __init__(self, gm: GraphManager, *,
                 softmax_tau: float = 0.3,
                 anneal: bool = False, softmax_tau_start: float | None = None,
                 anneal_horizon: int = 0,
                 validation_budget: float = 0.10,
                 idea_match_patience: int = 20,
                 auto_parent_weights: tuple = (4, 5, 6, 7, 8, 9, 10),
                 auto_weight_floor_eps: float = 1.0,
                 auto_parent_cov_bonus: float = 0.5,
                 auto_level_hot: tuple = (0.40, 0.40, 0.12, 0.08),
                 auto_level_cold: tuple = (0.50, 0.30, 0.08, 0.12),
                 sched_normalize_F: bool = True,
                 succession_barren: int = 4,
                 succession_min_cf_ratio: float = 0.3,
                 rng_seed: int = 0,
                 run_dir: str | None = None,
                 mode: str = "adaptive",
                 weight_class_objective: bool = False,
                 auto_weight_quota: dict | None = None,
                 kpush_enabled: bool = False,
                 kpush_max_share: float = 0.25,
                 kpush_potential_ratio: float = 1.0,
                 kpush_level: str = "L1"):
        self.gm = gm
        # Credit is assigned per overall_weight class (see backprop; config.weight_class_objective)
        self.weight_class_objective = bool(weight_class_objective)
        if mode not in ("adaptive", "fixed_rotation"):
            raise ValueError(
                f"unknown scheduler mode {mode!r}; expected adaptive or fixed_rotation")
        self.mode = mode
        # Annealed temperature: cold (end) = softmax_tau, hot (start) = softmax_tau_start
        # (default = cold). Progress = evaluated_count/anneal_horizon (fraction of the
        # budget used), which realigns itself after resume. Drives only the sampling
        # temperature of _sample_auto_parents and the annealed level mix of
        # _sample_auto_level (no softmax is left).
        self.tau = max(softmax_tau, 1e-6)
        self.anneal = bool(anneal)
        self.tau_start = (max(float(softmax_tau_start), 1e-6)
                          if softmax_tau_start is not None else self.tau)
        self.anneal_horizon = max(int(anneal_horizon), 1)
        self.validation_budget = validation_budget
        self.idea_match_patience = idea_match_patience
        # auto_refine first picks a target overall-weight class (eps>=1 strict rotation /
        # eps<1 epsilon floor + sqrt(niche count) weighted sampling, see _next_auto_weight),
        # then samples within the class by quality/coverage/freshness. Child mutations are
        # not weight-restricted; a child enters the MAP archive under its actual champion
        # overall_weight.
        self.auto_parent_weights = tuple(dict.fromkeys(
            int(w) for w in auto_parent_weights))
        self.auto_weight_floor_eps = float(auto_weight_floor_eps)
        self._auto_weight_cursor = 0
        # Per-class minimum dispatch shares {weight: share}. Every dispatch
        # (idea/kpush/auto_refine) is counted against the overall_weight of the primary
        # parent's champion; auto_refine first serves the class with the largest deficit
        # and uses the eps/sqrt sampling of _next_auto_weight only when no class is
        # behind. Empty = no quotas.
        self.auto_weight_quota = {
            int(w): float(q) for w, q in (auto_weight_quota or {}).items()
            if float(q) > 0}
        self.weight_dispatch: dict[int, int] = {}
        # Trade surplus distance for k (item 1.5 of the module docstring). kpush_done =
        # dedup keys already dispatched (Tanner hash, else node id); potential_ratio =
        # trigger only when potential >= class record x this ratio.
        self.kpush_enabled = bool(kpush_enabled)
        self.kpush_max_share = float(kpush_max_share)
        self.kpush_potential_ratio = float(kpush_potential_ratio)
        self.kpush_level = str(kpush_level)
        self.kpush_dispatched = 0
        self.kpush_done: set[str] = set()
        # Within-class family+rate sparsity coverage bonus, and the two endpoints of the
        # annealed level mix (L1/L2/L3/L4).
        self.auto_parent_cov_bonus = float(auto_parent_cov_bonus)
        self.auto_level_hot = tuple(auto_level_hot)
        self.auto_level_cold = tuple(auto_level_cold)
        # Barren succession: when a niche champion's barren count reaches
        # succession_barren (exhausted by unproductive children), the niche's best fresh
        # runner-up (not exhausted itself, cf >= champion x ratio) is also added to the
        # sampling pool. Otherwise one seat per niche plus the freshness penalty on the
        # champion would silence the whole niche, and a high-scoring runner-up would never
        # get a chance. The window closes as soon as the champion is productive again
        # (barren reset). 0 = disabled.
        self.succession_barren = int(succession_barren)
        self.succession_min_cf_ratio = float(succession_min_cf_ratio)
        # sched_normalize_F is still accepted for configuration compatibility, but the
        # quality measure cannot be switched back to raw F: all scheduler comparisons,
        # statistics and sampling start from gm.credible_F, followed by log1p normalisation.
        self.sched_normalize_F = True
        self._sched_max = 0.0
        self.rng = random.Random(rng_seed)
        self.run_dir = run_dir

        self.queue: list[Idea] = []
        self.ideas: dict[str, Idea] = {}
        # Lineage statistics: N += 1 on select (discourages repeated selection and feeds
        # the freshness of _sample_auto_parents); best_desc_F is updated in backprop
        self.lineage: dict[str, dict] = {}
        self.level_stats: dict[str, dict] = {
            lv: {"n": 0, "mean_F": 0.0, "best_F": 0.0}
            for lv in ("L1", "L2", "L3", "L4")}
        self.tag_stats: dict[str, dict] = {}
        self.N_total = 0
        self.dispatched_total = 0
        self.dispatched_validation = 0
        # Slot cursor of fixed_rotation: only ever increases (undo_dispatch does not rewind
        # it). If it followed dispatched_total, undoing a rate-limited dispatch with 4
        # parallel pipelines would re-dispatch the next in-flight slot and skip the undone
        # one. Undone (weight, level) slots go to rotation_retry and are re-dispatched
        # before the cursor advances.
        self.rotation_cursor = 0
        self.rotation_retry: list[list] = []

    # ------------------------------------------------------------------ #
    # Queue                                                              #
    # ------------------------------------------------------------------ #
    def enqueue(self, ideas: list[Idea]) -> list[Idea]:
        rejected: list[Idea] = []
        for idea in ideas:
            if idea.id in self.ideas:
                known = self.ideas[idea.id]
                # Retry after failure: _collect resets an idea whose dispatch failed to
                # queued and enqueues it again. It must really return to the queue
                # (consistent with load()); otherwise it would never be dispatched again
                # in this run and could only be recovered by a --resume restart.
                if known.status == "queued" and known not in self.queue:
                    self.queue.append(known)
                continue
            if idea.status == "dropped":
                # Drop already booked by the parser (e.g. the curator's measurement-only
                # guard): recorded only so that ideas_history can show the reason; not
                # queued and not validated.
                self.ideas[idea.id] = idea
                continue
            if idea.lesson_id and idea.lesson_id not in self.gm.lessons:
                rejected.append(idea)       # unknown lesson_id: not recorded in any ledger
                continue
            if not idea.greenfield and not self.gm.match_parents({}, k=1):
                # Cold start (empty seed set, no node in the graph can serve as a parent
                # yet): the idea can only write a program from scratch, so it is
                # dispatched as parentless; otherwise it would never match a parent and
                # would wait until it is dropped.
                idea.greenfield = True
            # Whitelist of filter keys: unknown keys are rejected immediately, with the
            # reason returned to the curator/council, instead of being silently ignored
            # (which would leave the idea waiting on an incomplete filter that never
            # matches).
            unknown = (set(idea.target_parent_filter or {})
                       - self.gm.SUPPORTED_FILTER_KEYS)
            if unknown and not idea.greenfield:
                idea.drop_reason = (f"rejected at enqueue: unsupported filter keys "
                                    f"{sorted(unknown)} (allowed: "
                                    f"{sorted(self.gm.SUPPORTED_FILTER_KEYS)})")
                rejected.append(idea)
                continue
            self.ideas[idea.id] = idea
            if idea.status == "queued":
                self.queue.append(idea)
        self._persist()
        return rejected

    def pending_validations(self) -> list[dict]:
        """Return validations that have results but no three-way semantic settlement yet."""
        pending = []
        for idea in self.ideas.values():
            if (idea.status != "done" or not idea.lesson_id or not idea.outcome
                    or idea.settlement is not None):
                continue
            lesson = self.gm.lessons.get(idea.lesson_id)
            if lesson is None:              # guarded at enqueue; protects against manual edits
                continue
            pending.append({
                "idea_id": idea.id,
                "lesson_id": lesson.id,
                "lesson_statement": lesson.statement,
                "idea_title": idea.title,
                "proposal": idea.proposal,
                "outcome": idea.outcome,
            })
        pending.sort(key=lambda p: (p["outcome"].get("seq", 0), p["idea_id"]))
        return pending

    def record_settlement(self, settlement: dict) -> bool:
        """Validate and idempotently record one validation verdict, updating the target lesson."""
        idea = self.ideas.get(settlement.get("idea_id"))
        verdict = settlement.get("verdict")
        if (idea is None or idea.status != "done" or not idea.outcome
                or not idea.lesson_id or idea.settlement is not None
                or settlement.get("lesson_id") != idea.lesson_id):
            return False
        node_id = idea.outcome.get("node_id")
        if not self.gm.apply_lesson_verdict(idea.lesson_id, node_id, verdict):
            return False
        idea.settlement = {
            "verdict": verdict,
            "reason": str(settlement.get("reason") or "")[:1000],
            "settled_at": time.time(),
            "node_id": node_id,
        }
        self._persist()
        return True

    def has_ready_task(self) -> bool:
        return bool([i for i in self.queue if i.status == "queued"]) \
            or bool(self.gm.evaluated_nodes())

    # ------------------------------------------------------------------ #
    # Task selection                                                     #
    # ------------------------------------------------------------------ #
    def select(self) -> TaskUnit | None:
        if self.mode == "fixed_rotation":
            return self._select_fixed_rotation()
        # 1) Expert ideas jump the queue: by idea.priority, high to low, the first one
        #    that matches a parent is dispatched directly (no competition with
        #    auto_refine, no weighting).
        over_validation = (
            self.dispatched_total > 0
            and self.dispatched_validation
            >= self.validation_budget * max(self.dispatched_total, 10))
        queued = sorted((i for i in self.queue if i.status == "queued"),
                        key=lambda i: i.priority, reverse=True)
        for idea in queued:
            if idea.lesson_id and over_validation:
                continue                     # validation/ablation budget guard (default 10%)
            if idea.greenfield:              # parentless: no parent needed, dispatch directly
                return self._dispatch(TaskUnit(kind="idea", level=idea.level,
                                               parents=[], idea=idea))
            n_such = int((idea.target_parent_filter or {}).get("n_such") or 1)
            parents = self.gm.match_parents(idea.target_parent_filter,
                                            k=max(1, n_such))
            if len(parents) < max(1, n_such):
                idea.match_misses += 1
                if idea.match_misses > self.idea_match_patience:
                    idea.status = "dropped"
                    # The drop reason is diagnosed on the graph state at drop time (how
                    # many nodes survive each filter condition) and fed back to the next
                    # council through ideas_history.
                    idea.drop_reason = (
                        f"no parent matched (misses={idea.match_misses}); "
                        + self.gm.filter_diagnosis(idea.target_parent_filter))
                    self.queue.remove(idea)
                continue
            return self._dispatch(TaskUnit(kind="idea", level=idea.level,
                                           parents=parents, idea=idea))

        # 1.5) Trade surplus distance for k (within the share guard)
        task = self._select_kpush()
        if task is not None:
            return task

        # 2) No dispatchable idea -> auto_refine: sample one parent across niches by
        #    quality, coverage and freshness, and a level from the annealed mix.
        parents = self._sample_auto_parents(1)
        if not parents:
            return None
        return self._dispatch(TaskUnit(kind="auto_refine",
                                       level=self._sample_auto_level(),
                                       parents=[parents[0]], idea=None))

    @staticmethod
    def _champion_weight(node: Node) -> int | None:
        ev = node.evaluation
        if ev is None or ev.failure_reason or ev.champion_t is None:
            return None
        row = next((item for item in ev.per_t
                    if item.get("t") == ev.champion_t and item.get("scored")), None)
        if row is None or row.get("overall_weight") is None:
            return None
        return int(row["overall_weight"])

    def _select_fixed_rotation(self) -> TaskUnit | None:
        """Fixed-rotation scheduler: rotate over the configured weights (e.g. w6..w10)
        and the levels L1..L4; an alternative ablation baseline for the simplified system.

        Within the selected weight, use the highest-credible legal non-seed;
        until one exists, fall back to that weight's neutral seed.  Ties are
        resolved by stable node id, so the schedule is independent of map/dict
        insertion order.
        """
        if not self.auto_parent_weights:
            return None
        retry = bool(self.rotation_retry)
        if retry:
            target_weight, level = self.rotation_retry[0]
        else:
            j = self.rotation_cursor
            target_weight = self.auto_parent_weights[
                j % len(self.auto_parent_weights)]
            level = ("L1", "L2", "L3", "L4")[
                (j // len(self.auto_parent_weights)) % 4]
        candidates = [
            node for node in self.gm.evaluated_nodes()
            if self._champion_weight(node) == target_weight
        ]
        fresh = [node for node in candidates if node.task_kind != "seed"]
        pool = fresh or [node for node in candidates if node.task_kind == "seed"]
        if not pool:
            return None
        parent = min(pool, key=lambda node: (-self._node_F(node), node.id))
        if retry:
            self.rotation_retry.pop(0)
        else:
            self.rotation_cursor += 1
        return self._dispatch(TaskUnit(
            kind="auto_refine", level=level, parents=[parent], idea=None))

    def _dispatch(self, task: TaskUnit) -> TaskUnit:
        """Bookkeeping shared by all dispatch paths, then return the task: lineage N += 1
        (discourages repeated selection, feeds freshness), N_total, dispatched_total and
        per-class dispatch counts; an idea is removed from the queue, marked running and
        counted as a validation if it has a lesson; kpush records its share and dedup key."""
        for p in task.parents:
            self.lineage.setdefault(
                p.id, {"N": 0, "best_desc_F": self._node_F(p),
                       "barren": 0})["N"] += 1
        self.N_total += 1
        self.dispatched_total += 1
        w = self._dispatch_weight(task)
        if w is not None:
            self.weight_dispatch[w] = self.weight_dispatch.get(w, 0) + 1
        if task.kind == "kpush" and task.directive:
            self.kpush_dispatched += 1
            self.kpush_done.add(task.directive["key"])
        if task.idea:
            task.idea.status = "running"
            if task.idea in self.queue:
                self.queue.remove(task.idea)
            if task.idea.lesson_id:
                self.dispatched_validation += 1
        self._persist()
        return task

    def undo_dispatch(self, task: TaskUnit) -> None:
        """Undo a dispatch that never really ran (the worker died of rate limiting or a
        gateway 5xx without spending a token).

        Otherwise every such failure would increment the parent's N, lowering its
        freshness through phantom dispatches and inflating the denominators of the class
        rotation and share guards. After undoing, the parent and the kpush dedup key are
        back to their pre-dispatch state. Re-queueing the idea remains the caller's job
        (resetting the status to queued happens in _collect)."""
        for p in task.parents:
            rec = self.lineage.get(p.id)
            if rec is not None and rec.get("N", 0) > 0:
                rec["N"] -= 1
        self.N_total = max(0, self.N_total - 1)
        self.dispatched_total = max(0, self.dispatched_total - 1)
        w = self._dispatch_weight(task)
        if w is not None and self.weight_dispatch.get(w, 0) > 0:
            self.weight_dispatch[w] -= 1
        if task.kind == "kpush" and task.directive:
            self.kpush_dispatched = max(0, self.kpush_dispatched - 1)
            self.kpush_done.discard(task.directive["key"])
        if task.idea and task.idea.lesson_id:
            self.dispatched_validation = max(0, self.dispatched_validation - 1)
        if (self.mode == "fixed_rotation" and task.kind == "auto_refine"
                and task.parents):
            w = self._champion_weight(task.parents[0])
            if w is not None:
                self.rotation_retry.append([w, task.level])
        self._persist()

    def _dispatch_weight(self, task: TaskUnit) -> int | None:
        """Class charged in quota bookkeeping = overall_weight of the primary parent's
        champion (outside the configured classes, or no parent -> not counted)."""
        if not task.parents:
            return None
        w = self._champion_weight(task.parents[0])
        return w if w is not None and w in self.auto_parent_weights else None

    # ------------------------------------------------------------------ #
    # Trade surplus distance for k (kpush)                               #
    # ------------------------------------------------------------------ #
    @staticmethod
    def champion_row(node: Node) -> dict | None:
        ev = node.evaluation
        if ev is None or ev.failure_reason or ev.champion_t is None:
            return None
        return next((row for row in ev.per_t
                     if row.get("t") == ev.champion_t and row.get("scored")), None)

    def kpush_candidates(self) -> list[dict]:
        """Nodes that can currently trigger kpush, sorted by potential/record, descending.

        Conditions: inside the weight domain; champion row d_probe > score_d_cap (surplus
        distance earns nothing); dedup key not yet dispatched; the potential score, i.e.
        credible_S capped only at credible_ratio·sqrt(n) and not at d_cap (the score
        reachable by converting all surplus distance into k with k·d² conserved), is
        strictly above the node's own capped score and >= class record x potential_ratio.
        k·d² conservation is only a heuristic estimate for ranking and triggering; it
        never enters any score."""
        d_cap = float(getattr(self.gm, "d_cap", 0.0) or 0.0)
        if not self.kpush_enabled or d_cap <= 0:
            return []
        ratio = float(getattr(self.gm, "credible_ratio", 0.0) or 0.0)
        records = self.gm.weight_records()
        seen_keys: set[str] = set()
        out = []
        for node in self.gm.evaluated_nodes():
            row = self.champion_row(node)
            if row is None or row.get("duplicate_of"):
                continue
            w = self.gm.champion_weight(node)
            if (w is None or int(w) not in self.auto_parent_weights
                    or not self.gm.in_weight_domain(node)):
                continue
            d, n, k = row.get("d_probe"), row.get("n"), row.get("k")
            if not d or not n or not k or float(d) <= d_cap:
                continue
            key = str(row.get("tanner_canonical_hash") or node.id)
            if key in self.kpush_done or key in seen_keys:
                continue
            capped = self._node_F(node)
            potential = credible_score(row, ratio, 0.0)
            if capped <= 0 or potential <= capped + 1e-9:
                continue            # the sqrt(n) cap already removes the surplus: nothing to trade
            best = (records.get(int(w)) or {}).get("best")
            record = float(best["credible_F"]) if best else 0.0
            if potential < self.kpush_potential_ratio * record:
                continue
            seen_keys.add(key)
            out.append({"node": node, "key": key, "weight": int(w),
                        "n": int(n), "k": int(k), "d_probe": int(d),
                        "credible_F": capped, "potential": potential,
                        "record": record, "d_cap": d_cap,
                        "rank": potential / record if record > 0 else math.inf})
        out.sort(key=lambda c: (-c["rank"], -c["potential"], c["node"].id))
        return out

    def _select_kpush(self) -> TaskUnit | None:
        if not self.kpush_enabled or self.kpush_max_share <= 0:
            return None
        if self.kpush_dispatched >= self.kpush_max_share * max(self.dispatched_total, 10):
            return None
        cands = self.kpush_candidates()
        if not cands:
            return None
        c = cands[0]
        node = c.pop("node")
        c.pop("rank", None)
        return self._dispatch(TaskUnit(kind="kpush", level=self.kpush_level,
                                       parents=[node], idea=None, directive=c))

    # ------------------------------------------------------------------ #
    # Annealing: sampling temperature tau and level mix decay            #
    # geometrically with budget progress, hot -> cold                    #
    # ------------------------------------------------------------------ #
    def _anneal_progress(self) -> float:
        """Fraction of the budget used, in [0,1]: evaluated_count / anneal_horizon
        (realigns itself after resume)."""
        return min(1.0, max(0.0, self.gm.evaluated_count / self.anneal_horizon))

    def _geom(self, hot: float, cold: float) -> float:
        # progress=0 -> hot, =1 -> cold (geometric schedule T(t) = T0·(T1/T0)^(t/Tmax))
        if not self.anneal or hot <= 0 or cold <= 0:
            return cold
        return hot * (cold / hot) ** self._anneal_progress()

    def _cur_tau(self) -> float:
        return max(self._geom(self.tau_start, self.tau), 1e-6)

    def _node_F(self, node: Node) -> float:
        """The scheduler's single quality measure: the credible (capped) F. The raw node.F
        is kept only for auditing and display."""
        return self.gm.credible_F(node)

    def _norm(self, x: float) -> float:
        """Map credible_F to ~[0,1]: log1p(x)/log1p(scale). The log keeps very large
        values from linearly crushing runner-ups; it is a sampling transform, not a
        separate quality measure."""
        scale = max(self._sched_max, 1.0)
        if x <= 0:
            return 0.0
        return math.log1p(x) / math.log1p(scale)

    def _sample_auto_level(self) -> str:
        """Sample one of the four levels from the annealed mix: more L3/L4 (exploration)
        early, more L1/L2 (refinement) late. Interpolated per level by _geom and
        normalised by rng.choices; with annealing off the cold end is used (static mix)."""
        w = [self._geom(h, c)
             for h, c in zip(self.auto_level_hot, self.auto_level_cold)]
        return self.rng.choices(["L1", "L2", "L3", "L4"], weights=w, k=1)[0]

    # ------------------------------------------------------------------ #
    # auto_refine: choose an overall-weight class, then sample by        #
    # quality x family/rate coverage x freshness within it               #
    # ------------------------------------------------------------------ #
    def _sample_auto_parents(self, k: int) -> list[Node]:
        """Sample k **distinct** parents (without replacement) from the protected
        overall-weight classes.

        Each draw first chooses a non-empty overall-weight class from
        ``auto_parent_weights`` (see _next_auto_weight), then a niche within that class,
        then a node. Empty classes are skipped; classes not listed in
        ``auto_parent_weights`` never enter the auto_refine pool.

        Niche weight:
        ``exp((_norm(cf)-max)/temp) * (1 + cov_bonus*sparsity) * freshness``:
          * cf = credible_F stored in elites (no recomputation); _norm applies log1p
            normalisation.
          * subtracting max before exp is the standard guard against overflow.
          * temp = _cur_tau() (annealed: flat when hot, peaked when cold).
          * sparsity = mean(family_sparsity, rate_sparsity), both counted over the MAP
            cells of the current overall-weight class only; the coverage bonus is at
            most ``1+cov_bonus``.
          * freshness = 1/sqrt(1 + dispatches + barren) (lineage N + barren, see
            _freshness/backprop): nodes dispatched repeatedly whose children are mostly
            failures, duplicates or mediocre lose weight faster; producing an elite
            resets barren. Never dispatched (N=0, barren=0) -> 1, so the initial
            distribution is unaffected.

        Each niche has a single sampling seat, so ten tied nodes do not give it ten
        times the probability. Once a niche is chosen, the node is drawn at random by
        freshness among all nodes numerically tied with its best credible_F; when the
        champion is exhausted, barren succession can add one lower-scoring runner-up,
        which keeps its quality discount. The archive itself still keeps one seat per
        niche and stably stores the earliest of tied champions.
        """
        groups = self.gm.niche_groups()
        pool: list[dict] = []
        if self.gm.elites:
            for niche, (nid, cf) in self.gm.elites.items():
                node = self.gm.nodes.get(nid)
                if node is None or (node.evaluation
                                    and node.evaluation.failure_reason):
                    continue
                if len(niche) >= 4 and niche[3] in self.auto_parent_weights:
                    options = [
                        (member, member_cf)
                        for member_cf, member in groups.get(niche, [])
                        if math.isclose(member_cf, cf, rel_tol=_TIE_REL_TOL,
                                        abs_tol=_TIE_ABS_TOL)
                    ]
                    if node.id not in {member.id for member, _ in options}:
                        options.insert(0, (node, cf))
                    pool.append({"niche": niche, "best_cf": cf,
                                 "options": options})

            by_niche = {entry["niche"]: entry for entry in pool}
            for node, cf, niche in self._succession_entries(groups):
                entry = by_niche.get(niche)
                if entry is None:
                    continue
                if node.id not in {member.id for member, _ in entry["options"]}:
                    entry["options"].append((node, cf))
        if not pool:
            fb_by_weight: dict[int, list[dict]] = {
                weight: [] for weight in self.auto_parent_weights}
            for niche, members in groups.items():
                if (not members or len(niche) < 4
                        or niche[3] not in self.auto_parent_weights):
                    continue
                best_cf = members[0][0]
                options = [
                    (node, cf) for cf, node in members
                    if math.isclose(cf, best_cf, rel_tol=_TIE_REL_TOL,
                                    abs_tol=_TIE_ABS_TOL)
                ]
                fb_by_weight[niche[3]].append({
                    "niche": niche, "best_cf": best_cf, "options": options})
            # If the elite archive is unexpectedly empty, give each target overall-weight
            # class its own fallback quota (top 8 per class), so that a global top-24
            # cannot be filled by a single weight.
            pool = [
                entry
                for weight in self.auto_parent_weights
                for entry in sorted(
                    fb_by_weight[weight], key=lambda item: item["best_cf"],
                    reverse=True)[:8]
            ]
        if not pool:
            return []
        temp = self._cur_tau()
        remaining = list(pool)
        chosen: list[Node] = []
        available_nodes = {
            node.id for entry in remaining for node, _cf in entry["options"]}
        for _ in range(min(k, len(available_nodes))):
            weight_counts: dict[int, int] = {}
            for entry in remaining:
                w = entry["niche"][3]
                weight_counts[w] = weight_counts.get(w, 0) + 1
            target_weight = self._next_auto_weight(weight_counts)
            if target_weight is None:
                break
            candidates = [entry for entry in remaining
                          if entry["niche"][3] == target_weight]
            sparsity = self._coverage_sparsity(candidates)
            norms = [self._norm(entry["best_cf"]) for entry in candidates]
            m = max(norms)
            weights = [math.exp((norms[i] - m) / temp)
                       * (1.0 + self.auto_parent_cov_bonus
                          * sparsity[candidates[i]["niche"]])
                       * max(self._freshness(node.id)
                             for node, _cf in candidates[i]["options"])
                       for i in range(len(candidates))]
            picked_niche = self.rng.choices(
                candidates, weights=weights, k=1)[0]

            option_norms = [self._norm(cf)
                            for _node, cf in picked_niche["options"]]
            option_max = max(option_norms)
            option_weights = [
                math.exp((option_norms[i] - option_max) / temp)
                * self._freshness(picked_niche["options"][i][0].id)
                for i in range(len(picked_niche["options"]))
            ]
            picked_node, _picked_cf = self.rng.choices(
                picked_niche["options"], weights=option_weights, k=1)[0]
            chosen.append(picked_node)

            # Without replacement: the node is removed globally, even if bad legacy data
            # put it into several entries. If the niche still has tied nodes or a
            # successor, its current best is recomputed and it can be chosen again when k>1.
            next_remaining = []
            for entry in remaining:
                entry["options"] = [
                    option for option in entry["options"]
                    if option[0].id != picked_node.id
                ]
                if not entry["options"]:
                    continue
                entry["best_cf"] = max(cf for _node, cf in entry["options"])
                next_remaining.append(entry)
            remaining = next_remaining
        return chosen

    def _next_auto_weight(self, weight_counts: dict[int, int]) -> int | None:
        """Choose the next target overall-weight class; ``weight_counts`` = number of
        sampleable niches per class.

        ``auto_weight_floor_eps >= 1``: strict rotation to the next non-empty class, an
        equal share per class, with the cursor persisted across select calls (usable as
        an ablation baseline).

        ``eps in [0,1)``: epsilon floor + sqrt(niche count) weighted sampling:
        ``P(w) = eps/|non-empty classes| + (1-eps)·sqrt(1+N_w) / Σ_v sqrt(1+N_v)``.
        eps gives every non-empty class a hard floor (protects low-weight classes and
        gives new classes such as w9/w10 exposure from the start); the square root makes
        the budget follow each class's frontier size **sublinearly**: classes with more
        cells get more absolute budget, while per-cell exposure still favours small
        classes (e.g. 28 vs 163 niches: ~6x more dispatches per cell for the small class
        under equal rotation, ~2.5x with the square root). Empty classes always have
        probability 0.
        """
        if not self.auto_parent_weights:
            return None
        available = [w for w in self.auto_parent_weights if weight_counts.get(w)]
        if not available:
            return None
        # Per-class quotas: first serve the class with the largest deficit
        # (quota·(total dispatches + 1) − dispatched); ties go by configuration order.
        if self.auto_weight_quota:
            total = sum(self.weight_dispatch.get(w, 0) for w in self.auto_parent_weights)
            deficits = [(self.auto_weight_quota.get(w, 0.0) * (total + 1)
                         - self.weight_dispatch.get(w, 0), -i, w)
                        for i, w in enumerate(self.auto_parent_weights) if w in available]
            best = max(deficits)
            if best[0] > 1e-9:
                return best[2]
        eps = self.auto_weight_floor_eps
        if eps >= 1.0:                       # strict rotation with a persistent cursor
            count = len(self.auto_parent_weights)
            available_set = set(available)
            for offset in range(count):
                idx = (self._auto_weight_cursor + offset) % count
                weight = self.auto_parent_weights[idx]
                if weight in available_set:
                    self._auto_weight_cursor = (idx + 1) % count
                    return weight
            return None
        eps = max(0.0, eps)
        shares = [math.sqrt(1.0 + float(weight_counts[w])) for w in available]
        total = sum(shares)
        probs = [eps / len(available) + (1.0 - eps) * s / total for s in shares]
        return self.rng.choices(available, weights=probs, k=1)[0]

    @staticmethod
    def _coverage_sparsity(entries: list[dict]) -> dict[tuple, float]:
        """Mean of family and rate sparsity within the current overall-weight class,
        counted over MAP cells."""
        niches = {entry["niche"] for entry in entries}
        family_count: dict[object, int] = {}
        rate_count: dict[object, int] = {}
        for niche in niches:
            family_count[niche[0]] = family_count.get(niche[0], 0) + 1
            rate_count[niche[2]] = rate_count.get(niche[2], 0) + 1
        max_family = max(family_count.values(), default=1)
        max_rate = max(rate_count.values(), default=1)
        return {
            niche: (
                (1.0 - family_count[niche[0]] / max_family)
                + (1.0 - rate_count[niche[2]] / max_rate)
            ) / 2.0
            for niche in niches
        }

    def _freshness(self, node_id: str) -> float:
        """Freshness = 1/sqrt(1 + dispatch count N + barren count). N grows by 1 per
        dispatch (discourages repeated selection); barren is booked in backprop from the
        child's outcome (failure or gamma=0 duplicate +2, mediocre +1, elite or beating
        the parent -> reset), so exhausted champions (accumulating consecutive failures)
        are suppressed quickly while elites that still produce diversity are barely
        penalised. Never dispatched -> 1, so the initial sampling distribution is
        unaffected. A state without a barren key counts as 0 (resume compatibility)."""
        rec = self.lineage.get(node_id) or {}
        return 1.0 / math.sqrt(1.0 + rec.get("N", 0) + rec.get("barren", 0))

    def _barren_of(self, node_id: str) -> int:
        return (self.lineage.get(node_id) or {}).get("barren", 0)

    def _succession_entries(self, groups: dict | None = None) -> list[tuple]:
        """Barren succession: for niches whose champion has barren >= threshold, return
        the niche's best available runner-up as an **extra** pool entry (the champion
        stays in the pool; freshness has already pushed it to the floor, so it need not
        be removed).

        Successor conditions (scan the niche's nodes by credible_F, descending, and take
        the first match): not the champion itself; not exhausted itself (barren <
        threshold; a successor that also fails accumulates its own count, and the next
        in line then takes over); cf >= champion x min_cf_ratio (the scan stops once
        below this floor, so weak nodes are not promoted). At most one successor per
        niche. Once the champion is productive again (backprop resets barren) the
        trigger disappears and the pool returns to one seat per niche; there is no new
        persistent state, so resume needs nothing extra. The O(nodes) niche_groups
        bucketing is done only when some niche triggers."""
        if self.succession_barren <= 0 or not self.gm.elites:
            return []
        barren_niches = [
            (niche, nid, cf) for niche, (nid, cf) in self.gm.elites.items()
            if self._barren_of(nid) >= self.succession_barren]
        if not barren_niches:
            return []
        groups = groups if groups is not None else self.gm.niche_groups()
        out: list[tuple] = []
        for niche, elite_id, elite_cf in barren_niches:
            if len(niche) < 4 or niche[3] not in self.auto_parent_weights:
                continue
            floor = self.succession_min_cf_ratio * elite_cf
            for cf, node in groups.get(niche, []):
                if cf < floor:
                    break                       # buckets sorted by cf, descending: the rest is lower
                if node.id == elite_id:
                    continue
                if self._barren_of(node.id) >= self.succession_barren:
                    continue                    # runner-up also exhausted -> try the next in line
                out.append((node, cf, niche))
                break                           # one successor per niche
        return out

    # ------------------------------------------------------------------ #
    # Credit assignment (four dimensions)                                #
    # ------------------------------------------------------------------ #
    def backprop(self, node: Node) -> None:
        # All scheduler comparisons and statistics use the credible (capped) F.
        F = self._node_F(node)
        self._sched_max = max(self._sched_max, F)   # scale of the normalisation denominator

        # 0. Outcome bookkeeping for direct parents (reward-sensitive freshness). Counting
        # dispatches alone cannot tell an exhausted champion from a still-productive
        # elite: a champion dispatched dozens of times whose children are all gamma=0
        # duplicates or worse is not slowed enough by 1/sqrt(1+N). The **direct** parents
        # (not distant ancestors) therefore get a barren count from the child's outcome:
        # productive = the child became the elite of some niche (the native MAP-Elites
        # notion of output: filling a new cell contributes diversity) or its F beat the
        # parent -> reset; otherwise add hard/soft (see the _BARREN_* comment). Consumed by
        # _freshness as 1/sqrt(1+N+barren).
        is_failure = bool(node.evaluation
                          and node.evaluation.failure_reason) or F <= 0
        is_elite = node.id in {nid for nid, _ in self.gm.elites.values()}
        # weight_class_objective: a child is compared with the record of its own
        # overall_weight class as it stood before the child entered. A heavier child
        # counts as productive only if it sets a new class record; beating the parent or
        # filling a new cell by adding weight earns no credit (cross-class credit drives
        # offspring towards higher weights). Children outside the weight domain
        # (gm.record_weights = auto_parent_weights) are archived without credit (and are
        # never chosen as parents or exemplars).
        child_w = record_before = None
        beat_record = out_of_domain = False
        if self.weight_class_objective and not is_failure:
            child_w = self.gm.champion_weight(node)
            out_of_domain = child_w is not None and not self.gm.in_weight_domain(node)
            if child_w is not None and not out_of_domain:
                best = self.gm.weight_records(
                    exclude_ids={node.id}).get(child_w, {}).get("best")
                record_before = best["credible_F"] if best else None
                beat_record = record_before is None or F > record_before + 1e-12
        for pid in node.parent_ids:
            rec = self.lineage.setdefault(
                pid, {"N": 0, "best_desc_F": 0.0, "barren": 0})
            parent = self.gm.nodes.get(pid)
            parent_F = self._node_F(parent) if parent else 0.0
            if self.weight_class_objective:
                parent_w = self.gm.champion_weight(parent) if parent else None
                heavier = (child_w is not None and parent_w is not None
                           and child_w > parent_w)
                productive = not is_failure and not out_of_domain and (
                    beat_record or (not heavier and (is_elite or F > parent_F)))
            else:
                productive = not is_failure and (is_elite or F > parent_F)
            if productive:
                rec["barren"] = 0
            else:
                rec["barren"] = (rec.get("barren", 0)
                                 + (_BARREN_HARD if is_failure else _BARREN_SOFT))

        # 1. Ancestor lineage (walk up the graph and update every parent of multi-parent
        #    nodes: the history is a graph, not a tree)
        seen, frontier = set(), list(node.parent_ids)
        while frontier:
            pid = frontier.pop()
            if pid in seen:
                continue
            seen.add(pid)
            rec = self.lineage.setdefault(pid, {"N": 0, "best_desc_F": 0.0})
            rec["best_desc_F"] = max(rec["best_desc_F"], F)
            parent = self.gm.nodes.get(pid)
            if parent:
                frontier.extend(parent.parent_ids)

        # 2. Mutation level
        if node.mutation_level in self.level_stats:
            s = self.level_stats[node.mutation_level]
            s["mean_F"] = (s["mean_F"] * s["n"] + F) / (s["n"] + 1)
            s["n"] += 1
            s["best_F"] = max(s["best_F"], F)

        # 3. Ideas: record only the outcome ledger and **never** append lesson evidence
        # mechanically. Evidence raises confidence directly, while whether an outcome
        # supports or contradicts a lesson is a semantic judgement: an ablation idea whose
        # child got **worse** actually supports "the ablated axis matters", so splitting
        # by success/failure would book both directions wrongly, and booking every outcome
        # as support is worse still (a failed validation would add +1 support and lift a
        # hypothesis from 0.50 to 0.667, past the injection threshold). Polarity is
        # therefore left entirely to the curator, which sees the completed entries with
        # a lesson_id and their outcomes in ideas_history / progress and fills in
        # evidence / counter_evidence itself.
        if node.idea_id and node.idea_id in self.ideas:
            idea = self.ideas[node.idea_id]
            idea.status = "done"
            # Outcome ledger: backprop has every criterion at hand (is_elite, beat
            # parent, failure reason); they are written into the idea for the digest's
            # ideas_history / progress sections. seq = evaluated_count when this
            # evaluation finished; SINCE_LAST increments filter on it ("completed since
            # the last council").
            niche = next((k for k, (nid, _) in self.gm.elites.items()
                          if nid == node.id), None)
            parent_best = max(
                (self._node_F(self.gm.nodes[pid])
                 for pid in node.parent_ids if pid in self.gm.nodes),
                default=None)
            idea.outcome = {
                "node_id": node.id,
                # The legacy field F also holds credible_F, so older consumers cannot
                # bring raw upper bounds back into lessons/statistics; the raw
                # evaluation value is available only as the explicit raw_F.
                "F": round(F, 6),
                "raw_F": round(node.F, 6),
                "credible_F": round(F, 6),
                "failure_reason": (node.evaluation.failure_reason
                                   if node.evaluation else None),
                "is_elite": is_elite,
                "niche": list(niche) if niche else None,
                "beat_parent": (None if parent_best is None
                                else bool(F > parent_best)),
                "seq": self.gm.evaluated_count,
            }
            if self.weight_class_objective and not is_failure:
                primary = (self.gm.nodes.get(node.parent_ids[0])
                           if node.parent_ids else None)
                idea.outcome.update({
                    "overall_weight": child_w,
                    "parent_overall_weight": (self.gm.champion_weight(primary)
                                              if primary else None),
                    "weight_record_before": (None if record_before is None
                                             else round(record_before, 6)),
                    "beat_weight_record": bool(child_w is not None and beat_record),
                })
                if out_of_domain:
                    idea.outcome["out_of_weight_domain"] = True

        # 4. Concept-tag statistics (the scheduler maintains the tag statistics)
        for tag in node.tags:
            s = self.tag_stats.setdefault(
                tag, {"n": 0, "mean_F": 0.0, "best_F": 0.0})
            s["mean_F"] = (s["mean_F"] * s["n"] + F) / (s["n"] + 1)
            s["n"] += 1
            s["best_F"] = max(s["best_F"], F)
        self._persist()

    def rebuild_score_stats(self, *, persist: bool = True) -> None:
        """Rebuild all quality-dependent scheduler state from the GraphManager's current
        final node states.

        A tightened distance upper bound can lower credible_F and change
        champion_t/K/LP/niche; resume also normalises old tags. Incremental means and
        maxima cannot safely "subtract the old value", so sched_max, level/tag stats,
        lineage.best_desc_F and idea outcomes are all recomputed. N/barren/dispatch
        counts record search history that has already happened and are kept.
        """
        rebuilt_tags: dict[str, dict] = {}
        rebuilt_levels = {
            lv: {"n": 0, "mean_F": 0.0, "best_F": 0.0}
            for lv in ("L1", "L2", "L3", "L4")}
        nodes: list[Node] = []
        seen: set[str] = set()
        order = self.gm.eval_order or list(self.gm.nodes)
        for node_id in order:
            if node_id in seen:
                continue
            seen.add(node_id)
            node = self.gm.nodes.get(node_id)
            if node is None:
                continue
            nodes.append(node)
            F = self._node_F(node)
            level = rebuilt_levels.get(node.mutation_level)
            if level is not None:
                level["mean_F"] = (level["mean_F"] * level["n"] + F) / (level["n"] + 1)
                level["n"] += 1
                level["best_F"] = max(level["best_F"], F)
            for tag in node.tags:
                s = rebuilt_tags.setdefault(
                    tag, {"n": 0, "mean_F": 0.0, "best_F": 0.0})
                s["mean_F"] = (s["mean_F"] * s["n"] + F) / (s["n"] + 1)
                s["n"] += 1
                s["best_F"] = max(s["best_F"], F)

        self._sched_max = max((self._node_F(n) for n in nodes), default=0.0)
        self.level_stats = rebuilt_levels
        self.tag_stats = rebuilt_tags

        # best_desc_F is a score snapshot and must follow distance write-backs; N/barren
        # are process history and stay unchanged.
        for node_id, rec in self.lineage.items():
            own = self.gm.nodes.get(node_id)
            rec["best_desc_F"] = self._node_F(own) if own is not None else 0.0
        for node in nodes:
            F = self._node_F(node)
            ancestors, frontier = set(), list(node.parent_ids)
            while frontier:
                pid = frontier.pop()
                if pid in ancestors:
                    continue
                ancestors.add(pid)
                rec = self.lineage.setdefault(
                    pid, {"N": 0, "best_desc_F": 0.0, "barren": 0})
                rec["best_desc_F"] = max(rec.get("best_desc_F", 0.0), F)
                parent = self.gm.nodes.get(pid)
                if parent is not None:
                    frontier.extend(parent.parent_ids)

        # The idea ledger feeds the lessons; after distance-driven rescoring or niche
        # changes its mechanically decidable fields must be refreshed as well.
        niche_by_node = {}
        for niche, (node_id, _cf) in self.gm.elites.items():
            niche_by_node.setdefault(node_id, niche)
        elite_ids = set(niche_by_node)
        for idea in self.ideas.values():
            if not idea.outcome:
                continue
            node = self.gm.nodes.get(idea.outcome.get("node_id"))
            if node is None:
                continue
            F = self._node_F(node)
            parent_scores = [self._node_F(self.gm.nodes[pid])
                             for pid in node.parent_ids if pid in self.gm.nodes]
            niche = niche_by_node.get(node.id)
            old_judgement = tuple(idea.outcome.get(k) for k in
                                  ("credible_F", "failure_reason", "is_elite",
                                   "niche", "beat_parent"))
            updated = {
                "F": round(F, 6),                   # for older consumers; same as credible_F
                "raw_F": round(node.F, 6),
                "credible_F": round(F, 6),
                "failure_reason": (node.evaluation.failure_reason
                                   if node.evaluation else None),
                "is_elite": node.id in elite_ids,
                "niche": list(niche) if niche else None,
                "beat_parent": (None if not parent_scores
                                else bool(F > max(parent_scores))),
            }
            idea.outcome.update(updated)
            new_judgement = tuple(idea.outcome.get(k) for k in
                                  ("credible_F", "failure_reason", "is_elite",
                                   "niche", "beat_parent"))
            # A distance write-back changed the results the verdict was based on: the old
            # settlement is invalidated and the validation returns to pending.
            if idea.lesson_id and idea.settlement is not None \
                    and old_judgement != new_judgement:
                self.gm.apply_lesson_verdict(
                    idea.lesson_id, node.id, "inconclusive", persist=persist)
                idea.settlement = None
        if persist:
            self._persist()

    def rebuild_tag_stats(self, *, persist: bool = True) -> None:
        """Legacy name kept for compatibility; rebuilds all credible_F-derived state."""
        self.rebuild_score_stats(persist=persist)

    # ------------------------------------------------------------------ #
    # Persistence / restore                                              #
    # ------------------------------------------------------------------ #
    def _persist(self) -> None:
        if not self.run_dir:
            return
        state = {
            "mode": self.mode,
            "queue": [i.id for i in self.queue],
            "ideas": {k: v.to_dict() for k, v in self.ideas.items()},
            "lineage": self.lineage,
            "level_stats": self.level_stats,
            "tag_stats": self.tag_stats,
            "N_total": self.N_total,
            "dispatched_total": self.dispatched_total,
            "rotation_cursor": self.rotation_cursor,
            "rotation_retry": self.rotation_retry,
            "dispatched_validation": self.dispatched_validation,
            "auto_weight_cursor": self._auto_weight_cursor,
            "weight_dispatch": {str(w): c for w, c in self.weight_dispatch.items()},
            "kpush_dispatched": self.kpush_dispatched,
            "kpush_done": sorted(self.kpush_done),
            "sched_max": self._sched_max,       # log1p normalisation scale of credible_F
            # current annealing state (monitoring/debugging only; load ignores it and
            # recomputes the progress from evaluated_count)
            "anneal": {"on": self.anneal,
                       "progress": round(self._anneal_progress(), 4),
                       "tau": round(self._cur_tau(), 4)},
        }
        with open(os.path.join(self.run_dir, "scheduler_state.json"), "w",
                  encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)

    def load(self) -> bool:
        if not self.run_dir:
            return False
        path = os.path.join(self.run_dir, "scheduler_state.json")
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.ideas = {k: Idea.from_dict(v)
                      for k, v in (state.get("ideas") or {}).items()}
        # On restore, put running ideas back into the queue (the previous run was interrupted)
        for idea in self.ideas.values():
            if idea.status == "running":
                idea.status = "queued"
        self.queue = [self.ideas[i] for i in state.get("queue") or []
                      if i in self.ideas and self.ideas[i].status == "queued"]
        for idea in self.ideas.values():
            if idea.status == "queued" and idea not in self.queue:
                self.queue.append(idea)
        self.lineage = state.get("lineage") or {}
        self.level_stats = state.get("level_stats") or self.level_stats
        self.tag_stats = state.get("tag_stats") or {}
        self.N_total = int(state.get("N_total") or 0)
        self.dispatched_total = int(state.get("dispatched_total") or 0)
        self.rotation_cursor = int(state.get("rotation_cursor",
                                             self.dispatched_total) or 0)
        self.rotation_retry = [[int(w), str(level)] for w, level
                               in state.get("rotation_retry") or []]
        self.dispatched_validation = int(state.get("dispatched_validation") or 0)
        if self.auto_parent_weights:
            self._auto_weight_cursor = (
                int(state.get("auto_weight_cursor") or 0)
                % len(self.auto_parent_weights)
            )
        self._sched_max = float(state.get("sched_max") or 0.0)
        self.weight_dispatch = {int(w): int(c) for w, c in
                                (state.get("weight_dispatch") or {}).items()}
        self.kpush_dispatched = int(state.get("kpush_dispatched") or 0)
        self.kpush_done = set(state.get("kpush_done") or [])
        return True
