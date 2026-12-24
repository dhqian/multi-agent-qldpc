"""Graph Manager: the search graph and the MAP-Elites archive.

A code-only component and the sole owner of the full graph. Responsibilities:
  * maintain the search graph (nodes = candidate codes, edges = parent->child
    mutations, edge label = level);
  * MAP-Elites: keep only the best candidate in each niche (quality x diversity);
  * produce digests (a light one for the Curator's solo summary, a full one
    for the expert council);
  * select the top-M controlled contrastive pairs for comparison analysis
    (graph edges are natural contrastive pairs);
  * derive concept tags automatically from specs;
  * persist the lesson library (the Curator writes it; GraphManager only
    stores it);
  * JSONL persistence and recovery.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import time
from collections import deque

from bp_search.models import Evaluation, Idea, Lesson, Node, positive_tier
from bp_search.score_policy import (VERIFIABLE_D_BELOW, choose_credible_champion,
                                    credible_score, overall_weight_of_row,
                                    raw_score, weight_fields_of_row)
from bp_search.spec import (canonical_candidate_hash, canon_family_tag,
                            changed_axes, derive_tags, merge_derived_tags,
                            spec_summary, structural_distance)

# Cap on the digest's ideas_history record: one row (title + tags + outcome) is
# about 165 characters, comparable in total size to the lessons section for a
# few dozen ideas. Full runs reach several hundred ideas, so only the newest are
# kept to prevent linear growth.
IDEAS_HISTORY_CAP = 200
MAP_PROMPT_REPRESENTATIVE_CAP = 80


def worker_note_of(node: Node) -> str:
    """The node's worker exploration notes.

    Legacy records fall back to repair_notes entries prefixed with "worker: "
    (the storage format used before worker_notes became a field), so resumed
    old runs remain readable."""
    if node.worker_notes:
        return node.worker_notes
    return next((s[len("worker: "):] for s in node.repair_notes
                 if s.startswith("worker: ")), "")


class GraphManager:
    def __init__(self, run_dir: str | None = None, credible_ratio: float = 1.3,
                 family_registry=None, d_cap: float = 0.0,
                 record_weights: tuple | None = None):
        self.run_dir = run_dir
        self.family_registry = family_registry
        self.nodes: dict[str, Node] = {}
        self.lessons: dict[str, Lesson] = {}
        self.spec_hashes: dict[str, str] = {}       # hash -> node_id
        self.elites: dict[tuple, tuple[str, float]] = {}   # niche -> (node_id, F)
        self.recent_failures: deque[dict] = deque(maxlen=100)
        self.evaluated_count = 0
        # Evaluation completion order (node_ids in write order): the digest's
        # progress_since_last uses eval_order[since_count:] to get exactly the
        # increment since the last council. len == evaluated_count (appended in
        # write_evaluated / write_rejected / load).
        self.eval_order: list[str] = []
        self.best_F = 0.0
        self.best_node_id: str | None = None
        # d/sqrt(n) credibility threshold applied to all non-exact distances.
        # d_probe is a QDistEvol upper bound; d far above ratio*sqrt(n) is most
        # likely inflated.
        self.credible_ratio = float(credible_ratio)
        # absolute cap on the distance term (config.score_d_cap; 0 = none),
        # applied to exact rows as well
        self.d_cap = float(d_cap or 0.0)
        # overall_weight domain of the weight-class record table (main_loop
        # passes auto_parent_weights); rows outside the domain are not recorded
        self.record_weights = tuple(int(w) for w in (record_weights
                                                     or self.WEIGHT_RECORD_WEIGHTS))
        # Only with a non-default domain (e.g. 6..10) are out-of-domain nodes
        # excluded from parents / exemplars / credit; with the default domain
        # these code paths behave as if there were no domain restriction.
        self.weight_domain_active = self.record_weights != self.WEIGHT_RECORD_WEIGHTS
        if run_dir:
            os.makedirs(run_dir, exist_ok=True)
            os.makedirs(os.path.join(run_dir, "matrices"), exist_ok=True)

    # ------------------------------------------------------------------ #
    # Writes                                                             #
    # ------------------------------------------------------------------ #
    def has_duplicate_spec(self, spec: dict, family_id: str = "") -> str | None:
        return self.spec_hashes.get(canonical_candidate_hash(spec, family_id))

    def write_evaluated(self, node: Node, inspect_info: dict | None = None) -> None:
        node.status = "evaluated"
        self._normalize_champion(node)
        self._finalize_levels(node)
        self._finalize_tags(node, inspect_info)
        self.nodes[node.id] = node
        self.spec_hashes[canonical_candidate_hash(
            node.spec, node.family_id)] = node.id
        self.evaluated_count += 1
        self.eval_order.append(node.id)
        # best / archive / scheduling all use credible_F (inflated d^2 clipped
        # to cap^2), so spurious QDistEvol upper bounds cannot mislead them.
        F = self._credible_F(node)
        if F > self.best_F:
            self.best_F, self.best_node_id = F, node.id
        if node.evaluation and node.evaluation.failure_reason:
            self.recent_failures.append({
                "node_id": node.id, "reason": node.evaluation.failure_reason,
                "level": node.mutation_level, "tags": node.tags,
                "summary": spec_summary(node.spec),
            })
        else:
            self._update_elites(node)
        self._persist_node(node)

    def write_rejected(self, node: Node, failure_reason: str,
                       notes: list[str] | None = None,
                       inspect_info: dict | None = None) -> None:
        node.status = "rejected"
        node.evaluation = Evaluation(F_family=0.0, failure_reason=failure_reason)
        if notes:
            node.repair_notes += [n for n in notes
                                  if n not in node.repair_notes]
        self._finalize_levels(node)
        self._finalize_tags(node, inspect_info)
        self.nodes[node.id] = node
        self.evaluated_count += 1          # slow-loop triggers count processed candidates
        self.eval_order.append(node.id)
        self.recent_failures.append({
            "node_id": node.id, "reason": failure_reason,
            "level": node.mutation_level, "tags": node.tags,
            "summary": spec_summary(node.spec),
            "notes": (notes or [])[:3],
        })
        self._persist_node(node)

    def write_lessons(self, lessons: list[Lesson]) -> None:
        for lesson in lessons:
            self.lessons[lesson.id] = lesson
        known = set(self.lessons)
        for lesson in lessons:
            lesson.supersedes = sorted({lid for lid in lesson.supersedes
                                        if lid in known and lid != lesson.id})
            self._refresh_lesson(lesson)
        self._persist_lessons()

    def _node_roots(self, node_id: str, memo: dict[str, frozenset[str]],
                    visiting: set[str] | None = None) -> frozenset[str]:
        """Set of root nodes a node depends on; used only for conservative independence clustering of lesson evidence."""
        if node_id in memo:
            return memo[node_id]
        node = self.nodes.get(node_id)
        if node is None:
            return frozenset()
        visiting = set(visiting or ())
        if node_id in visiting:            # guard against cycles in a corrupt graph; treat the node as its own root
            return frozenset({node_id})
        visiting.add(node_id)
        parents = [pid for pid in node.parent_ids if pid in self.nodes]
        if not parents:
            roots = frozenset({node_id})
        else:
            merged: set[str] = set()
            for pid in parents:
                merged.update(self._node_roots(pid, memo, visiting))
            roots = frozenset(merged or {node_id})
        memo[node_id] = roots
        return roots

    def _independent_units(self, node_ids: list[str]) -> int:
        """Count dependency groups: evidence sharing any root forms one group, so
        descendants of the same lineage cannot inflate confidence repeatedly."""
        memo: dict[str, frozenset[str]] = {}
        groups: list[set[str]] = []
        for node_id in dict.fromkeys(node_ids):
            roots = set(self._node_roots(node_id, memo))
            if not roots:
                continue
            merged, keep = set(roots), []
            for group in groups:
                if group & merged:
                    merged.update(group)
                else:
                    keep.append(group)
            groups = keep + [merged]
        return len(groups)

    def _refresh_lesson(self, lesson: Lesson) -> None:
        """Validate references, keep support and counter evidence disjoint, and
        recompute confidence/status from independent lineages."""
        counter = {nid for nid in lesson.counter_evidence if nid in self.nodes}
        lesson.counter_evidence = list(dict.fromkeys(
            nid for nid in lesson.counter_evidence if nid in counter))
        lesson.evidence = list(dict.fromkeys(
            nid for nid in lesson.evidence
            if nid in self.nodes and nid not in counter))
        lesson._support_units = self._independent_units(lesson.evidence)
        lesson._counter_units = self._independent_units(lesson.counter_evidence)
        if lesson.status != "anti":
            lesson.status = positive_tier(lesson.confidence)
        lesson.distance_evidence = self._lesson_distance_evidence(lesson)
        support_distance = [
            item for item in lesson.distance_evidence
            if item.get("role") == "support"
        ]
        sources = {str(item.get("distance_source") or "")
                   for item in support_distance}
        sources.discard("")
        distance_evidence_complete = (
            bool(lesson.evidence)
            and len(support_distance) == len(lesson.evidence)
        )
        lesson.distance_source = (
            next(iter(sources))
            if distance_evidence_complete and len(sources) == 1
            else ("mixed" if sources else "")
        )
        lesson.is_exact = distance_evidence_complete and all(
            bool(item.get("is_exact")) for item in support_distance)
        lesson.is_upper_bound = distance_evidence_complete and all(
            bool(item.get("is_upper_bound")) for item in support_distance)
        claims_exact = bool(re.search(
            r"\b(?:exact[-_ ]?(?:distance|confirmed|proven)|"
            r"(?:distance|minimum distance|d\s*[=≤]).{0,32}"
            r"(?:exact|proven|certified)|"
            r"(?:proven|certified).{0,32}(?:distance|d\s*[=≤]))\b|"
            r"精确(?:码距|距离)|(?:码距|距离).{0,16}(?:已证明|精确)|"
            r"已证明.{0,16}(?:码距|距离)",
            lesson.statement or "", flags=re.IGNORECASE))
        lesson.claim_validation = {
            "valid": not claims_exact or lesson.is_exact,
            "claims_exact": claims_exact,
            "has_exact_evidence": lesson.is_exact,
            "distance_evidence_complete": distance_evidence_complete,
            "reason": ("" if not claims_exact or lesson.is_exact else
                       "statement claims exact/proven distance without exact_proven evidence"),
        }

    def _lesson_distance_evidence(self, lesson: Lesson) -> list[dict]:
        """Resolve a lesson's node-id evidence into machine-auditable champion distance sources.

        All fields come from the Node evaluation; same-named fields in the
        Curator's output are never trusted. Historical exact_proven values are
        reported as such; new search results record the QDistEvol budget
        profile and witness status.
        """
        out: list[dict] = []
        for role, ids in (("support", lesson.evidence),
                          ("counter", lesson.counter_evidence)):
            for node_id in ids:
                node = self.nodes.get(node_id)
                ev = node.evaluation if node else None
                if not ev or ev.champion_t is None:
                    continue
                row = next((p for p in ev.per_t
                            if p.get("t") == ev.champion_t and p.get("scored")), None)
                if row is None:
                    continue
                source = str(row.get("d_source") or "")
                is_exact = source == "exact_proven"   # legacy only; the current pipeline never produces it
                item = {
                    "node_id": node_id, "role": role,
                    "t": int(ev.champion_t),
                    "d": row.get("d_probe"),
                    "d_upper": None if is_exact else row.get("d_probe"),
                    "distance_source": source,
                    "is_exact": is_exact,
                    "is_upper_bound": not is_exact,
                }
                verification = row.get("distance_verification")
                if isinstance(verification, dict):
                    item.update({
                        "verification_profile": verification.get("profile"),
                        "verification_status": verification.get("status"),
                        "witness_valid": bool(verification.get("witness_valid")),
                        "iter_count_per_seed": verification.get("iter_count_per_seed"),
                        "gen_count": verification.get("gen_count"),
                        "completed_jobs": verification.get("valid_jobs"),
                        "planned_jobs": verification.get("planned_jobs"),
                        "matrix_hash": verification.get("matrix_hash"),
                    })
                out.append(item)
        return out

    def refresh_lessons(self, *, persist: bool = False) -> None:
        for lesson in self.lessons.values():
            self._refresh_lesson(lesson)
        if persist:
            self._persist_lessons()

    def apply_lesson_verdict(self, lesson_id: str, node_id: str,
                             verdict: str, *, persist: bool = True) -> bool:
        """Apply a three-way validation verdict idempotently; unknown ids or invalid verdicts are rejected."""
        lesson = self.lessons.get(lesson_id)
        if (lesson is None or node_id not in self.nodes
                or verdict not in ("support", "counter", "inconclusive")):
            return False
        lesson.evidence = [nid for nid in lesson.evidence if nid != node_id]
        lesson.counter_evidence = [nid for nid in lesson.counter_evidence
                                   if nid != node_id]
        if verdict == "support":
            lesson.evidence.append(node_id)
        elif verdict == "counter":
            lesson.counter_evidence.append(node_id)
        self._refresh_lesson(lesson)
        if persist:
            self._persist_lessons()
        return True

    def superseded_lesson_ids(self) -> set[str]:
        return {old_id for lesson in self.lessons.values()
                for old_id in lesson.supersedes if old_id in self.lessons}

    @staticmethod
    def _champion_inspect(node: Node) -> dict | None:
        """Return the deterministic inspect summary of the current champion_t row (current format)."""
        ev = node.evaluation
        if not ev or not ev.per_t or ev.champion_t is None:
            return None
        champ = next((p for p in ev.per_t if p.get("t") == ev.champion_t), None)
        summary = champ.get("inspect_summary") if champ else None
        return dict(summary) if isinstance(summary, dict) else None

    def _finalize_family_tag(self, node: Node) -> None:
        """Legacy records: overwrite the family tag from the final spec and, where possible, the LP tag from the champion row.

        Legacy per_t rows lack normal_flags/all_K_trivial, so K cannot be
        re-derived rigorously; they do carry degenerated_to_LP, so the LP tag
        can still be corrected for the current champion_t without guessing.
        """
        family = (f"family:{node.family_id}" if node.family_id
                  else canon_family_tag(node.spec.get("group_family", "")))
        tags = {t for t in node.tags if not t.startswith("family:")} | {family}
        ev = node.evaluation
        champ = (next((p for p in ev.per_t if p.get("t") == ev.champion_t), None)
                 if ev and ev.per_t and ev.champion_t is not None else None)
        if champ is not None and "degenerated_to_LP" in champ:
            tags -= {"degenerate_LP", "beyond_LP"}
            tags.add("degenerate_LP" if champ.get("degenerated_to_LP")
                     else "beyond_LP")
        node.tags = sorted(tags)

    def _finalize_tags(self, node: Node, inspect_info: dict | None) -> None:
        # Evaluated nodes use the summary of the current champion_t; Repair's
        # first probe is only a fallback for rejected nodes / old tests. This
        # makes family/K/LP/shape/stab single authoritative values, and only the
        # semantic part of the Idea's tags is kept.
        champion_info = self._champion_inspect(node)
        derived = derive_tags(
            node.spec, champion_info or inspect_info, family_id=node.family_id)
        node.tags = merge_derived_tags(node.tags, derived)

    def _finalize_levels(self, node: Node) -> None:
        """Classify what the final, repaired result actually changed.

        ``requested_level`` remains scheduler intent.  For every real parent we
        store an edge-local diff, while ``actual_levels`` is their ordered union.
        No mismatch is rejected.
        """
        # Old records/tests did not distinguish requested from actual; leave
        # their historical mutation_level untouched.
        if not node.requested_level and not node.family_id:
            return
        edge_axes: dict[str, list[str]] = {}
        for parent_id in node.parent_ids:
            parent = self.nodes.get(parent_id)
            if parent is None:
                continue
            edge_axes[parent_id] = self._changed_axes_between(parent, node)
        node.edge_changed_axes = edge_axes
        if edge_axes:
            present = {level for axes in edge_axes.values() for level in axes}
            node.actual_levels = [level for level in ("L1", "L2", "L3", "L4")
                                  if level in present]
        elif node.family_created:
            # A parentless first seed initializes L1-L3; the actual structural
            # event is creation of a new host construction.
            node.actual_levels = ["L4"]
        else:
            node.actual_levels = []
        if node.actual_levels:
            node.mutation_level = node.actual_levels[-1]

    @staticmethod
    def _changed_axes_between(parent: Node, child: Node) -> list[str]:
        if parent.family_id or child.family_id:
            return changed_axes(
                parent.spec, child.spec,
                family_id_a=parent.family_id,
                family_id_b=child.family_id)
        return changed_axes(parent.spec, child.spec)

    # ------------------------------------------------------------------ #
    # MAP-Elites                                                         #
    # ------------------------------------------------------------------ #
    @staticmethod
    def niche_key(node: Node) -> tuple | None:
        ev = node.evaluation
        if not ev or not ev.per_t:
            return None
        champ = next((p for p in ev.per_t if p["t"] == ev.champion_t),
                     ev.per_t[0])
        family = next((t for t in node.tags if t.startswith("family:")), "family:?")
        stab = ("K:trivial" if "K:trivial" in node.tags else
                "non_normal_K" if "non_normal_K" in node.tags else
                "normal_K" if "normal_K" in node.tags else
                "mixed_normal_K" if "mixed_normal_K" in node.tags else "?")
        rate = champ["k"] / champ["n"]
        # Five rate bins: [0,.05) [.05,.1) [.1,.15) [.15,.2) [.2,inf) -> labels
        # 0/.05/.10/.15/.20. The +1e-9 guards against floating-point underflow at
        # bin edges (e.g. int(0.15/0.05) = 2); min(..., 4) merges the high-rate
        # tail into .20.
        rate_bin = min(int(rate / 0.05 + 1e-9), 4) * 0.05
        # Overall-weight bins (<6 / 6 / 7 / 8 / 9 / 10) with numeric labels for
        # sorting. Measure: max(max row weight, total column weight of a qubit
        # across Hx/Hz). Low-weight codes are a separate dimension of hardware
        # value (IBM, arXiv:2606.02418, reports envelopes separately per weight),
        # so each feasible weight class keeps its own elites. Weights > 10 are
        # blocked by the max_overall_weight cap; 99 is a fallback. This axis
        # replaces an n axis: with top-k representative selection the champion
        # always sits at the top of the n window, so an n axis no longer
        # discriminates. For legacy runs the weight is recovered only from the
        # correctly computed structural row_wt/col_deg, never from the old
        # stab_weight or col_wt_max fields.
        w = overall_weight_of_row(champ) or 0
        weight_bin = (0 if w <= 0 else 5 if w < 6 else 6 if w <= 6 else 7 if w <= 7
                      else 8 if w <= 8 else 9 if w <= 9
                      else 10 if w <= 10 else 99)
        return (family, stab, round(rate_bin, 2), weight_bin)

    def _update_elites(self, node: Node) -> None:
        key = self.niche_key(node)
        # Niche elites are compared and stored by credible_F (auto_refine samples
        # parents from elite_nodes, so d is clipped here as well).
        cf = self._credible_F(node)
        if key is None or cf <= 0:
            return
        cur = self.elites.get(key)
        if cur is None or cf > cur[1]:
            self.elites[key] = (node.id, cf)

    def _recompute_archive(self) -> None:
        """Rebuild the MAP-Elites archive and best_F/best_node_id from the current state of all nodes.

        Needed because (1) F may decrease after a distance write-back, while the
        incremental `_update_elites` only ever increases (`node.F > cur[1]`) and
        would leave stale elites/best_F; and (2) on --resume, nodes.jsonl is
        append-only and write-backs append new records with the same id, so a
        line-by-line incremental update would keep the high F of old records;
        only a rebuild from the final (last-wins) node states is correct. Cost
        O(number of nodes); triggered only by rare write-backs or a single
        resume."""
        self.elites.clear()
        self.best_F, self.best_node_id = 0.0, None
        for node in self.nodes.values():
            if node.status != "evaluated":
                continue
            if node.evaluation and node.evaluation.failure_reason:
                continue
            self._normalize_champion(node)
            self._update_elites(node)
            cf = self._credible_F(node)
            if cf > self.best_F:
                self.best_F, self.best_node_id = cf, node.id

    def apply_verified_distance(self, node_id: str, t: int, d,
                                d_x=None, d_z=None, *,
                                provenance: str = "in_run") -> bool:
        """Replay a **proven exact distance** already known for a historical seed or an old run.

        This import entry point exists only for backward compatibility; an
        active search never calls a solver to produce new values. Only the
        matching row is changed: d_probe -> d, d_source -> exact_proven;
        S_raw/S_score are recomputed from the scalars stored in the row
        (k_over_n / G_gain; gamma no longer enters the score), then
        F_family/champion_t are recomputed (both the champion and the niche may
        change), followed by `_recompute_archive` and persistence. The
        Scheduler's score/tag/level/lineage snapshots are rebuilt by the main
        loop from the current credible_F after a batch of write-backs.

        Called from the main thread when initializing seeds or importing legacy
        data; returns whether anything changed."""
        node = self.nodes.get(node_id)
        if node is None or not node.evaluation or d is None:
            return False
        ev = node.evaluation
        row = next((p for p in ev.per_t
                    if p.get("t") == int(t) and p.get("scored")), None)
        if row is None:
            return False
        G, kon = row.get("G_gain"), row.get("k_over_n")
        if G is None or kon is None:
            return False                             # not a fully scored row; S cannot be recomputed
        d = int(d)
        row["d_probe"] = d
        row["d_exact"] = d
        row["d_x_exact"] = None if d_x is None else int(d_x)
        row["d_z_exact"] = None if d_z is None else int(d_z)
        row["d_source"] = "exact_proven"
        # d_provenance tells apart the origin of equal d_source labels:
        # seed_inherited = historical value inherited at seeding, in_run =
        # obtained in this run (inherited seed upper bounds carry the same
        # escalated/1m labels as in-run escalation/verification results). A new
        # key; existing consumers are unaffected.
        row["d_provenance"] = str(provenance)
        row["S_raw"] = float(kon) * (d * d) * float(G)
        row["S_score"] = row["S_raw"]                # gamma only flags duplicates, no discount (see evaluator)
        self._normalize_champion(node)
        # Replaying a historical exact value may move the champion to another
        # t; if the row has an inspect summary in the current format, K/LP and
        # the MAP niche are synchronized immediately. Without a summary (legacy
        # records) K cannot be rebuilt rigorously and is kept; LP is still
        # synchronized from the row's degenerated_to_LP, and the family is
        # always refreshed from the final spec.
        if self._champion_inspect(node) is not None:
            self._finalize_tags(node, None)
        else:
            self._finalize_family_tag(node)
        self._recompute_archive()
        self._persist_node(node)
        return True

    def apply_distance_upper_bound(self, node_id: str, t: int, d,
                                   source: str,
                                   verification: dict | None = None, *,
                                   provenance: str = "in_run") -> bool:
        """Write a valid logical-witness upper bound found by high-budget QDistEvol back to the node, monotonically.

        Nothing changes if ``d`` exceeds the existing upper bound; for an equal
        value only the provenance may be upgraded; historical exact_proven
        values are never overwritten. Afterwards the row score, the family
        champion and the MAP archive are recomputed and the lessons' structured
        distance_evidence is refreshed. The Scheduler's derived statistics are
        rebuilt in batch by the main loop.
        """
        node = self.nodes.get(node_id)
        if node is None or not node.evaluation or d is None:
            return False
        ev = node.evaluation
        row = next((p for p in ev.per_t
                    if p.get("t") == int(t) and p.get("scored")), None)
        if row is None or row.get("d_source") == "exact_proven":
            return False
        G, kon = row.get("G_gain"), row.get("k_over_n")
        if G is None or kon is None:
            return False
        d = int(d)
        old_d = row.get("d_probe")
        if old_d is not None and d > int(old_d):
            return False
        ranks = {
            "cheap": 0,
            "qdistevol_upper": 1,
            "qdistevol_upper_escalated": 2,
            "qdistevol_upper_1m_partial": 3,
            "qdistevol_upper_1m": 4,
        }
        old_source = str(row.get("d_source") or "")
        if old_d is not None and d == int(old_d):
            new_rank, old_rank = ranks.get(source, 0), ranks.get(old_source, 0)
            if new_rank < old_rank:
                return False
            if (new_rank == old_rank
                    and row.get("distance_verification") == (verification or {})):
                return False

        row["d_probe"] = d
        row["d_source"] = str(source)
        row["d_provenance"] = str(provenance)   # semantics: see apply_verified_distance
        row["distance_verification"] = dict(verification or {})
        row["S_raw"] = float(kon) * (d * d) * float(G)
        row["S_score"] = row["S_raw"]
        self._normalize_champion(node)
        if self._champion_inspect(node) is not None:
            self._finalize_tags(node, None)
        else:
            self._finalize_family_tag(node)
        self._recompute_archive()
        self.refresh_lessons(persist=False)
        self._persist_node(node)
        self._persist_lessons()
        return True

    # ------------------------------------------------------------------ #
    # Credible distance: the common quality measure for MAP / scheduling /  #
    # contrastive pairs / lessons                                         #
    # ------------------------------------------------------------------ #
    def _d_reliable(self, row: dict) -> bool:
        """Whether the row's d_probe is credible: proven exact, or d <= ratio*sqrt(n)
        (the empirical d = O(sqrt(n)) bound of BB/qLDPC codes)."""
        if row.get("d_source") == "exact_proven":
            return True
        d, n = row.get("d_probe"), row.get("n")
        if not d or not n:
            return False
        return float(d) <= self.credible_ratio * (float(n) ** 0.5)

    def _credible_S(self, row: dict) -> float:
        """Clip d of every non-exact row to ``credible_ratio*sqrt(n)``, regardless
        of budget/provenance; with d_cap > 0 all rows are also clipped to d_cap."""
        return credible_score(row, self.credible_ratio, self.d_cap)

    def _normalize_champion(self, node: Node) -> None:
        """Re-select the champion by credible score and set F_family to that row's raw (audit) score."""
        ev = node.evaluation
        if not ev or not ev.per_t:
            return
        champion = choose_credible_champion(ev.per_t, self.credible_ratio, self.d_cap)
        if champion is None:
            return
        ev.champion_t = champion.get("t")
        ev.F_family = raw_score(champion)

    def _credible_F(self, node: Node) -> float:
        ev = node.evaluation
        if not ev or not ev.per_t:
            return 0.0
        return max((self._credible_S(p) for p in ev.per_t if p.get("scored")),
                   default=0.0)

    def credible_F(self, node: Node) -> float:
        """Public entry point: the node's credibility-capped F (non-credible d^2 -> cap^2).

        The scheduler's exploitation scores and tag statistics use this instead
        of the raw node.F, so that a single inflated upper bound (e.g. d/sqrt(n)
        far above the threshold) cannot monopolize scheduling."""
        return self._credible_F(node)

    # ------------------------------------------------------------------ #
    # Per-weight-class records (weight_class_objective)                  #
    # ------------------------------------------------------------------ #
    # Default domain of overall_weight classes always listed in the record
    # table (per instance: record_weights, the same domain as
    # auto_parent_weights); rows with weights outside the domain are not listed.
    WEIGHT_RECORD_WEIGHTS = (4, 5, 6, 7, 8, 9, 10)

    @staticmethod
    def champion_weight(node: Node) -> int | None:
        """overall_weight of the node's credible champion row; None if failed or without champion."""
        ev = node.evaluation
        if not ev or ev.failure_reason or not ev.per_t or ev.champion_t is None:
            return None
        row = next((p for p in ev.per_t if p.get("t") == ev.champion_t), None)
        return overall_weight_of_row(row) if row else None

    def in_weight_domain(self, node) -> bool:
        """Whether the champion row's overall_weight lies in record_weights (legacy records without a weight, and the default domain, always pass)."""
        if not self.weight_domain_active:
            return True
        w = self.champion_weight(node)
        return w is None or int(w) in self.record_weights

    def weight_records(self, exclude_ids=()) -> dict[int, dict]:
        """Current record of each overall_weight class: {w: {"best": entry, "best_verifiable": entry}}.

        Row-level measure: every scored row of every evaluated node enters the
        class of **its own** overall_weight and is compared by credible_S
        (duplicate rows with gamma = 0 have credible_S = 0 and are skipped);
        best_verifiable is further restricted to d_probe < VERIFIABLE_D_BELOW.
        Classes without codes have entry None. exclude_ids gives the records as
        they were before a given node was added. probe_score calls this from
        the MCP tool thread, so the nodes are snapshotted with list() first."""
        out: dict[int, dict] = {w: {"best": None, "best_verifiable": None}
                                for w in self.record_weights}
        excluded = set(exclude_ids)
        for node in list(self.nodes.values()):
            if node.id in excluded or node.status != "evaluated":
                continue
            ev = node.evaluation
            if not ev or ev.failure_reason or not ev.per_t:
                continue
            for row in ev.per_t:
                if not row.get("scored"):
                    continue
                w = overall_weight_of_row(row)
                if w is None or (self.weight_domain_active and int(w) not in out):
                    continue
                cs = self._credible_S(row)
                if cs <= 0:
                    continue
                slot = out.setdefault(int(w), {"best": None, "best_verifiable": None})
                for key in ("best", "best_verifiable"):
                    if key == "best_verifiable" and not verifiable_row(row):
                        continue
                    cur = slot[key]
                    if cur is None or cs > cur["credible_F"]:
                        slot[key] = _record_entry(node, row, cs)
        return dict(sorted(out.items()))

    def weight_record_table(self, since_count: int | None = None) -> dict:
        """Record table for the digest: per class, the best entry and the best with d_probe < VERIFIABLE_D_BELOW."""
        new_ids = (set(self.eval_order[max(0, int(since_count)):])
                   if since_count is not None else set())
        rows = []
        for w, slot in self.weight_records().items():
            row = {"overall_weight": w,
                   "record": record_view(slot["best"]),
                   f"record_d_lt_{VERIFIABLE_D_BELOW}":
                       record_view(slot["best_verifiable"])}
            if since_count is not None:
                row["record_new_since_last"] = bool(
                    slot["best"] and slot["best"]["node_id"] in new_ids)
            rows.append(row)
        return {
            "note": ("One record per overall_weight class (best credible_S of any archived "
                     f"row with that actual weight; record_d_lt_{VERIFIABLE_D_BELOW} = best "
                     f"with d_probe < {VERIFIABLE_D_BELOW}). Quality is compared WITHIN a "
                     "class. best_F / top_candidates are global and therefore dominated by "
                     "the heaviest class."),
            "rows": rows,
        }

    # ------------------------------------------------------------------ #
    # Queries (parent matching for the Scheduler, etc.)                  #
    # ------------------------------------------------------------------ #
    def evaluated_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.status == "evaluated"]

    def elite_nodes(self) -> list[Node]:
        seen, out = set(), []
        for node_id, _ in sorted(self.elites.values(), key=lambda x: -x[1]):
            if node_id not in seen and node_id in self.nodes:
                seen.add(node_id)
                out.append(self.nodes[node_id])
        return out

    def niche_groups(self) -> dict[tuple, list[tuple[float, Node]]]:
        """Bucket all valid nodes by niche (each bucket sorted by credible_F, descending).

        Used for barren succession: when a niche champion is exhausted (its
        barren count reaches the threshold), the scheduler picks a successor
        among the runners-up of the same niche. The archive itself still holds
        one entry per niche (winner-take-all is unchanged); this is only a
        one-off view for the sampler. Bucket criteria match _update_elites
        (evaluated / no failure / cf > 0 / has a niche). O(number of nodes),
        called only when a succession is triggered (milliseconds for ~600
        nodes)."""
        groups: dict[tuple, list[tuple[float, Node]]] = {}
        for node in self.nodes.values():
            if node.status != "evaluated":
                continue
            if node.evaluation and node.evaluation.failure_reason:
                continue
            key = self.niche_key(node)
            cf = self._credible_F(node)
            if key is None or cf <= 0:
                continue
            groups.setdefault(key, []).append((cf, node))
        for lst in groups.values():
            lst.sort(key=lambda x: -x[0])       # sort by cf only (stable; Nodes are never compared)
        return groups

    # All keys allowed in idea.target_parent_filter. Checked at enqueue time:
    # unknown keys are rejected outright, because silently ignoring a key makes
    # the idea match on incomplete conditions, fail, and wait in the queue for
    # many rounds.
    SUPPORTED_FILTER_KEYS = frozenset({
        "family_id", "group_family", "subgroup_schema", "tags", "score_range",
        "n_such", "node_id", "overall_weight"})

    def match_parents(self, flt: dict, k: int = 1) -> list[Node]:
        """Match parents by idea.target_parent_filter.

        Supports node_id (a specific node seen in the digest), family_id,
        group_family (substring/tag), subgroup_schema, tags (subset),
        score_range (e.g. ">0.3") and overall_weight.

        Filtering and sorting use credible_F (non-credible d^2 capped at
        cap^2), the same measure as best_F / elites / the digest; otherwise a
        code with an inflated QDistEvol upper bound would be preferred as a
        mutation parent through its raw F, bypassing the credibility cap.
        score_range is also matched against the credible score, since that is
        what the LLM sees in the digest."""
        flt = flt or {}
        evaluated = self.evaluated_nodes()
        cf = {n.id: self._credible_F(n) for n in evaluated}
        cands = [n for n in evaluated if cf[n.id] > 0]
        if not cands:
            cands = evaluated
        # nodes outside the overall_weight domain (record_weights) are archived only, never parents
        cands = [n for n in cands if self.in_weight_domain(n)]
        nid = flt.get("node_id")
        if nid:
            cands = [n for n in cands if n.id == str(nid)]
        family_id = flt.get("family_id")
        if family_id:
            cands = [n for n in cands if n.family_id == str(family_id)]
        gf = flt.get("group_family")
        if gf:
            gl = str(gf).lower()
            cands = [n for n in cands
                     if gl in (n.spec.get("group_family", "") or "").lower()
                     or any(gl in t.lower() for t in n.tags)]
        ss = flt.get("subgroup_schema")
        if ss:
            sl = str(ss).lower()
            def stab_blob(n):
                stab = n.spec.get("stabilizers") or {}
                return " ".join(str(stab.get(k, "")) for k in
                                ("mode", "K", "K_A_row", "K_A_col",
                                 "K_B_row", "K_B_col")).lower()
            cands = [n for n in cands if sl in stab_blob(n)]
        want_tags = set(flt.get("tags") or [])
        if want_tags:
            cands = [n for n in cands if want_tags <= set(n.tags)]
        rng = flt.get("score_range")
        if rng:
            cands = [n for n in cands if _score_in_range(cf[n.id], str(rng))]
        if flt.get("overall_weight") is not None:
            want_w = _weight_set(flt["overall_weight"])
            cands = [n for n in cands if self.champion_weight(n) in want_w]
        cands.sort(key=lambda n: cf[n.id], reverse=True)
        return cands[:k]

    def filter_diagnosis(self, flt: dict) -> str:
        """One-line diagnosis of why a target_parent_filter matches nothing.

        Reports how many candidates remain after each condition; the first
        condition that reduces the candidates to 0 is the cause. Written into
        the record of the dropped idea (_idea_row) so that the next researcher
        round sees which key blocked it, not just "dropped"."""
        flt = flt or {}
        evaluated = self.evaluated_nodes()
        cf = {n.id: self._credible_F(n) for n in evaluated}
        cands = [n for n in evaluated if cf[n.id] > 0] or list(evaluated)
        steps: list[str] = []
        unknown = sorted(set(flt) - self.SUPPORTED_FILTER_KEYS)
        if unknown:
            steps.append(f"unknown keys ignored: {unknown}")

        def note(cond: str, remain: int) -> None:
            steps.append(f"{cond} -> {remain}")

        in_dom = [n for n in cands if self.in_weight_domain(n)]
        if len(in_dom) < len(cands):
            cands = in_dom
            note(f"overall_weight domain {list(self.record_weights)}", len(cands))
        nid = flt.get("node_id")
        if nid:
            cands = [n for n in cands if n.id == str(nid)]
            note(f"node_id={nid}", len(cands))
        family_id = flt.get("family_id")
        if family_id and cands:
            cands = [n for n in cands if n.family_id == str(family_id)]
            note(f"family_id={family_id}", len(cands))
        gf = flt.get("group_family")
        if gf and cands:
            gl = str(gf).lower()
            cands = [n for n in cands
                     if gl in (n.spec.get("group_family", "") or "").lower()
                     or any(gl in t.lower() for t in n.tags)]
            note(f"group_family~{gf}", len(cands))
        ss = flt.get("subgroup_schema")
        if ss and cands:
            sl = str(ss).lower()

            def stab_blob(n):
                stab = n.spec.get("stabilizers") or {}
                return " ".join(str(stab.get(k, "")) for k in
                                ("mode", "K", "K_A_row", "K_A_col",
                                 "K_B_row", "K_B_col")).lower()
            cands = [n for n in cands if sl in stab_blob(n)]
            note(f"subgroup_schema~{ss}", len(cands))
        for tag in flt.get("tags") or []:
            if not cands:
                break
            carriers = sum(1 for n in evaluated if tag in n.tags)
            cands = [n for n in cands if tag in set(n.tags)]
            note(f"tag {tag} (carriers {carriers})", len(cands))
        rng = flt.get("score_range")
        if rng and cands:
            cands = [n for n in cands if _score_in_range(cf[n.id], str(rng))]
            note(f"score{rng}", len(cands))
        if flt.get("overall_weight") is not None and cands:
            want_w = _weight_set(flt["overall_weight"])
            cands = [n for n in cands if self.champion_weight(n) in want_w]
            note(f"overall_weight in {sorted(want_w)}", len(cands))
        need = int(flt.get("n_such") or 1)
        if len(cands) < need and steps and not steps[-1].endswith("-> 0"):
            steps.append(f"n_such={need} > matched {len(cands)}")
        return "; ".join(steps) or "empty filter"

    def failed_siblings(self, parents: list[Node], level: str | None = None,
                        limit: int = 5) -> list[dict]:
        """Failed siblings: candidates that share a parent with the given parents and failed evaluation/repair.

        Used for the Worker's [AVOID] negative-feedback block (modelled on the
        negative-feedback block of InternAgent). Only genuine failures are
        collected (non-empty failure_reason: rejection / k=0 / degeneracy / CSS
        failure, etc.), preferring the same level and then the most recent, up
        to limit entries. Called by the main loop on the main thread
        (lock-free design); self.nodes is never iterated in worker threads, to
        avoid races with writes."""
        by_id = {p.id: p for p in parents}
        pid_set = set(by_id)
        if not pid_set:
            return []
        same_level: list[tuple[float, dict]] = []
        other_level: list[tuple[float, dict]] = []
        for n in self.nodes.values():
            ev = n.evaluation
            reason = ev.failure_reason if ev else None
            if not reason:
                continue
            shared = pid_set & set(n.parent_ids)
            if not shared:
                continue
            parent = by_id[next(iter(shared))]
            note = next((s for s in reversed(n.repair_notes)
                         if not s.startswith("worker:")), "")
            brief = {
                "node_id": n.id, "reason": reason, "level": n.mutation_level,
                "changed_axes": self._changed_axes_between(parent, n),
                "summary": spec_summary(n.spec),
                "note": note[:160],
                # the failed node's own exploration notes (why it was expected
                # to work) make the negative feedback easier to interpret
                "worker_note": worker_note_of(n)[:160] or None,
            }
            bucket = same_level if n.mutation_level == level else other_level
            bucket.append((n.created_at, brief))
        same_level.sort(key=lambda x: -x[0])
        other_level.sort(key=lambda x: -x[0])
        return [b for _, b in (same_level + other_level)[:limit]]

    # ------------------------------------------------------------------ #
    # Worker context (cross-niche exemplars + lineage trail)             #
    # ------------------------------------------------------------------ #
    def sample_exemplars(self, rng, k: int = 3, exclude_ids=(),
                         parent_family: str | None = None,
                         max_weight: int | None = None) -> list[dict]:
        """High-scoring cross-niche exemplars: the worker's implicit crossover channel.

        A minimal-dose version of SCE, which inserts four cross-family champions
        into every mutation. A worker otherwise sees only its own parents, so a
        good technique from family A that the curator has not distilled into an
        idea would never reach a family-B worker; the exemplars close this gap.

        Composition: the global credible_F best (any family: "the current best
        approach"), plus the remaining slots sampled without replacement from
        niches of a **family different from the parent's**, with weights
        log1p(credible_F) and no recency term. Sampling is deliberately random:
        a fixed top-k would make every worker copy the same champion and the
        structures would converge; log1p damps the d^2 scale differences and
        preserves cross-family diversity. The same family is used only to fill
        up when the cross-family pool is too small. Each exemplar carries only
        the spec (including local_terms, where the technique lives) and the
        champion row, without generate_src (saves tokens; only parents need
        executable source). exclude_ids excludes the parents themselves; an
        empty archive or k <= 0 gives []. Called on the main thread (lock-free
        design).

        max_weight (with weight_class_objective = the parent's overall_weight):
        the first slot and the sampling pool take only elites whose champion
        weight is <= max_weight, because the global champion always sits in
        the heaviest class and offering it as "the current best approach" would
        push workers towards heavier codes; heavier classes are used only if
        the lighter pool has fewer than k entries. None = no weight limit."""
        if k <= 0 or not self.elites:
            return []
        pool: dict[str, tuple[Node, float, str]] = {}   # nid -> (node, cf, family)
        for niche, (nid, cf) in self.elites.items():
            if nid in exclude_ids:
                continue
            node = self.nodes.get(nid)
            if node is None or (node.evaluation
                                and node.evaluation.failure_reason):
                continue
            if not self.in_weight_domain(node):       # out of domain: archived only, never an exemplar
                continue
            cur = pool.get(nid)
            if cur is None or cf > cur[1]:
                pool[nid] = (node, cf, niche[0])
        if not pool:
            return []
        entries = sorted(pool.values(), key=lambda e: -e[1])
        heavier: list[tuple[Node, float, str]] = []
        if max_weight is not None:
            fits = [(self.champion_weight(e[0]) or 0) <= max_weight for e in entries]
            if any(fits):
                heavier = [e for e, ok in zip(entries, fits) if not ok]
                entries = [e for e, ok in zip(entries, fits) if ok]
        chosen = [entries[0]]                            # credible_F best (within the weight limit)
        rest = entries[1:]
        cross: list[tuple[Node, float, str]] = []
        same: list[tuple[Node, float, str]] = []
        for e in rest:
            (cross if parent_family is None or e[2] != parent_family
             else same).append(e)
        for bucket in (cross, same, heavier):            # cross-family first, then same family, then heavier classes
            while len(chosen) < k and bucket:
                weights = [math.log1p(max(cf, 0.0)) + 1e-6
                           for (_n, cf, _f) in bucket]
                i = rng.choices(range(len(bucket)), weights=weights, k=1)[0]
                chosen.append(bucket.pop(i))
        return [self._exemplar_brief(node, cf, fam)
                for node, cf, fam in chosen[:k]]

    def _exemplar_brief(self, node: Node, cf: float, family: str) -> dict:
        """Compact exemplar view: full spec (where the technique lives) + champion row; no generate_src."""
        return {"id": node.id, "family": family, "credible_F": round(cf, 6),
                "level": node.mutation_level, "spec": node.spec,
                "champion": self._node_brief(node)["champion"]}

    def lineage_trail(self, node: Node, depth: int = 4) -> list[dict]:
        """Oldest-to-newest trail along the primary-parent chain (<= depth edges): the worker's success gradient.

        [AVOID] shows only failures; this shows along which axes F climbed in
        the last few upstream steps. Each item: id / credible_F / level /
        changed_axes relative to the previous generation / delta_F (the last
        three are None for the oldest item; the newest item is the parent
        itself). Without any edge (seed/greenfield origin) the result is []
        (no noise). Called on the main thread (lock-free design)."""
        chain = [node]
        cur = node
        for _ in range(max(0, depth)):
            if not cur.parent_ids:
                break
            parent = self.nodes.get(cur.parent_ids[0])
            if parent is None:
                break
            chain.append(parent)
            cur = parent
        if len(chain) < 2:
            return []
        chain.reverse()                                  # oldest -> newest
        out: list[dict] = []
        prev: tuple[Node, float] | None = None
        for n in chain:
            cf = self._credible_F(n)
            item = {"id": n.id, "credible_F": round(cf, 6),
                    "overall_weight": self.champion_weight(n),
                    "level": None, "changed_axes": None, "delta_F": None,
                    # ancestor's exploration notes, passed on like a baton: what
                    # the upstream worker tried and why, next to the numbers
                    # (delta F / axes), so descendants can follow or avoid it
                    "note": worker_note_of(n)[:300] or None}
            if prev is not None:
                item["level"] = n.mutation_level
                item["changed_axes"] = self._changed_axes_between(prev[0], n)
                item["delta_F"] = round(cf - prev[1], 6)
            out.append(item)
            prev = (n, cf)
        return out

    # ------------------------------------------------------------------ #
    # Digest                                                             #
    # ------------------------------------------------------------------ #
    def _map_prompt_row(self, node_id: str, cf: float) -> dict:
        node = self.nodes.get(node_id)
        ev = node.evaluation if node else None
        champion = (next((row for row in (ev.per_t if ev else [])
                          if row.get("t") == ev.champion_t), None)
                    if ev else None) or {}
        tags = set(node.tags if node else [])
        k_schema = ("K:trivial" if "K:trivial" in tags else
                    "non_normal_K" if "non_normal_K" in tags else
                    "normal_K" if "normal_K" in tags else
                    "mixed_normal_K" if "mixed_normal_K" in tags else "?")
        n, k = champion.get("n"), champion.get("k")
        rate = (float(k) / float(n)) if n and k is not None else 0.0
        rate_bin = min(int(rate / 0.05 + 1e-9), 4) * 0.05
        return {
            "node_id": node_id,
            "credible_F": round(float(cf), 6),
            "family_id": (node.family_id if node else ""),
            "k_schema": k_schema,
            "rate_bin": round(rate_bin, 2),
            # niche_key merges weight < 6 into bin 5 for archive compatibility;
            # the prompt view must show the actual value.
            "overall_weight": overall_weight_of_row(champion),
            "shape": next((tag for tag in sorted(tags)
                           if tag.startswith("shape:")), "?"),
        }

    @staticmethod
    def _map_group_summary(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
        groups: dict[tuple, list[dict]] = {}
        for row in rows:
            key = tuple(row.get(name) for name in keys)
            groups.setdefault(key, []).append(row)
        out = []
        for key, members in sorted(groups.items(), key=lambda item: repr(item[0])):
            scores = sorted(float(row["credible_F"]) for row in members)
            best = max(members, key=lambda row: (float(row["credible_F"]),
                                                  str(row["node_id"])))
            out.append({
                "key": list(key),
                "niches": len(members),
                "best_credible_F": round(scores[-1], 6),
                "median_credible_F": round(float(statistics.median(scores)), 6),
                "best_node_id": best["node_id"],
            })
        return out

    def build_map_prompt_view(self, since_count: int | None = None, *,
                              cap: int = MAP_PROMPT_REPRESENTATIVE_CAP) -> dict:
        """Bounded LLM view of the full MAP; the actual archive ``self.elites`` is not trimmed at all.

        The listed representatives cover the top entries, new elites, actual
        weights, K x rate cells, shapes and families; grouped statistics over
        the whole archive and a per-family frontier keep the niches that are
        not listed individually visible and addressable.
        """
        rows = [self._map_prompt_row(node_id, cf)
                for _niche, (node_id, cf) in sorted(
                    self.elites.items(), key=lambda item: -item[1][1])]
        limit = max(0, int(cap))
        start = max(0, int(since_count or 0))
        recent_ids = set(self.eval_order[start:])
        recent_rows = [row for row in rows if row["node_id"] in recent_ids]

        selected: dict[str, dict] = {}

        def add(row: dict, *, force: bool = False) -> None:
            node_id = str(row["node_id"])
            if node_id in selected:
                return
            # out-of-domain niches are archived only and not listed (a dispatch
            # by node_id would be filtered out by match_parents anyway)
            w = row.get("overall_weight")
            if (self.weight_domain_active and w is not None
                    and int(w) not in self.record_weights):
                return
            if len(selected) >= limit and not force:
                return
            selected[node_id] = dict(row)

        if len(rows) <= limit:
            for row in rows:
                add(row)
        else:
            for row in rows[:15]:
                add(row)
            # At the normal cadence there are <= 50 new elites, which together
            # with the top 15 stay within 80; if the council is delayed, the
            # representative budget is exceeded temporarily rather than
            # dropping new elites, so the synthesis never misses this round's
            # increment.
            for row in recent_rows:
                add(row, force=True)

            for weight in (self.record_weights if self.weight_domain_active
                           else range(4, 11)):
                candidates = [row for row in rows
                              if row.get("overall_weight") == weight]
                diverse = []
                seen_cells = set()
                for row in candidates:
                    cell = (row.get("k_schema"), row.get("rate_bin"))
                    if cell not in seen_cells:
                        seen_cells.add(cell)
                        diverse.append(row)
                for row in (diverse + [row for row in candidates
                                        if row not in diverse])[:3]:
                    add(row)

            by_k_rate = {}
            by_shape = {}
            by_family = {}
            for row in rows:
                by_k_rate.setdefault((row.get("k_schema"), row.get("rate_bin")), row)
                by_shape.setdefault(row.get("shape"), row)
                by_family.setdefault(row.get("family_id"), row)
            for row in by_k_rate.values():
                add(row)
            for row in by_shape.values():
                add(row)
            represented_families = {row.get("family_id")
                                    for row in selected.values()}
            unseen = [row for family, row in by_family.items()
                      if family not in represented_families]
            for row in unseen[:10]:
                add(row)
            for row in rows:
                add(row)

        family_groups: dict[str, list[dict]] = {}
        for row in rows:
            family_groups.setdefault(str(row.get("family_id") or ""), []).append(row)
        family_frontier_rows = []
        for family_id, members in family_groups.items():
            best = max(members, key=lambda row: (float(row["credible_F"]),
                                                  str(row["node_id"])))
            family_frontier_rows.append([
                family_id, len(members), best["credible_F"], best["node_id"],
                sorted({row.get("overall_weight") for row in members
                        if row.get("overall_weight") is not None}),
                sorted({str(row.get("k_schema")) for row in members}),
            ])
        family_frontier_rows.sort(key=lambda row: (-float(row[2]), row[0]))

        summary = {
            "total_niches": len(rows),
            "unique_nodes": len({row["node_id"] for row in rows}),
            "unique_families": len(family_groups),
            "representatives_shown": len(selected),
            "new_elites_total": len(recent_rows),
            "new_elites_shown": sum(
                row["node_id"] in selected for row in recent_rows),
            "by_actual_weight": self._map_group_summary(rows, ("overall_weight",)),
            "by_k_schema": self._map_group_summary(rows, ("k_schema",)),
            "by_rate_bin": self._map_group_summary(rows, ("rate_bin",)),
            "by_k_rate": self._map_group_summary(rows, ("k_schema", "rate_bin")),
            "by_shape": self._map_group_summary(rows, ("shape",)),
        }
        return {
            "representatives": list(selected.values()),
            "summary": summary,
            "family_frontier": {
                "columns": ["family_id", "map_niche_count", "best_credible_F",
                            "best_node_id", "overall_weights", "k_schemas"],
                "rows": family_frontier_rows,
            },
        }

    def build_digest(self, light: bool = True, tag_stats: dict | None = None,
                     queue: list[Idea] | None = None,
                     level_stats: dict | None = None,
                     ideas: list[Idea] | None = None,
                     since_count: int | None = None,
                     prev_best_F: float | None = None,
                     weight_records: bool = False) -> dict:
        top_n = 5 if light else 12
        # Examples are ranked by credible F (not raw F), so the LLM learns from
        # credible winners and is not misled by codes with inflated QDistEvol
        # upper bounds. The archive (elites), best_F and scheduling use
        # credible_F as well.
        evaluated = sorted((n for n in self.evaluated_nodes()
                            if not (n.evaluation and n.evaluation.failure_reason)),
                           key=self._credible_F, reverse=True)
        top = [self._node_brief(n) for n in evaluated[:top_n]]

        fail_groups: dict[str, list[dict]] = {}
        for f in self.recent_failures:
            fail_groups.setdefault(f["reason"], []).append(f)
        failures = {reason: {"count": len(items), "examples": items[-3:]}
                    for reason, items in fail_groups.items()}

        digest = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "evaluated_count": self.evaluated_count,
            "score_metric": "credible_F",
            "best_F": round(self.best_F, 6),
            "best_credible_F": round(self.best_F, 6),
            **({"score_d_cap": self.d_cap} if self.d_cap > 0 else {}),
            "top_candidates": top,
            "recent_failures": failures,
            "tag_stats": _round_stats(tag_stats or {}),
            "task_queue": [{"id": i.id, "title": i.title, "level": i.level,
                            "priority": i.priority}
                           for i in (queue or []) if i.status == "queued"][:20],
            "lessons": {
                status: [{"id": l.id, "statement": l.statement,
                          "confidence": round(l.confidence, 3),
                          "evidence_n": len(set(l.evidence)),
                          "counter_n": len(set(l.counter_evidence)),
                          "independent_evidence_n": l._support_units,
                          "independent_counter_n": l._counter_units,
                          "supersedes": l.supersedes,
                          "active": l.id not in self.superseded_lesson_ids(),
                          "tags": l.tags}
                         for l in self.lessons.values() if l.status == status]
                for status in ("confirmed", "leaning", "hypothesis", "anti")
            },
            "coverage_gaps": self._coverage_gaps(),
        }
        if not self.match_parents({}, k=1):
            # cold start (no seeds): the Scheduler dispatches every idea parentless
            digest["cold_start"] = (
                "No evaluated node can serve as a parent yet: every idea is dispatched "
                "parentless (greenfield) and must build its group family and components "
                "from scratch; target_parent_filter is ignored until the archive has "
                "evaluated codes.")
        # weight_class_objective: per-class record table (top_candidates is
        # global and would be filled by the heaviest class)
        if weight_records:
            digest["weight_records"] = self.weight_record_table(since_count)
        # Full idea record (newest first, capped against linear growth): tells
        # the LLM which prescriptions have been tried and how they ended.
        # Otherwise the mediocre outcomes of done ideas fall into the blind spot
        # between top_N and recent_failures, and the same proposal is reopened
        # again and again.
        if ideas is not None:
            hist = sorted(ideas, key=lambda i: i.created_at, reverse=True)
            digest["ideas_history"] = [_idea_row(i)
                                       for i in hist[:IDEAS_HISTORY_CAP]]
        # Increment since the last summary/council: the digest becomes "state +
        # what happened since the last meeting" instead of a pure state
        # snapshot, breaking the loop "state unchanged -> same prescription
        # reopened indefinitely".
        if since_count is not None:
            digest["progress_since_last"] = self._progress_since(
                since_count, prev_best_F, ideas or [])
        if not light:
            digest["map_archive"] = self.build_map_prompt_view(since_count)
            digest["level_stats"] = level_stats or {}
        return digest

    def _progress_since(self, since_count: int, prev_best_F: float | None,
                        ideas: list[Idea]) -> dict:
        """Progress since the last meeting.

        since_count = evaluated_count at the last meeting; eval_order[since_count:]
        are all candidates processed since then. Output: increment count /
        best_F change / new elites / completed ideas with outcomes / new
        failures by reason. Ideas are filtered by outcome.seq (the completion
        sequence number recorded at backprop)."""
        new_ids = self.eval_order[max(0, int(since_count)):]
        new_set = set(new_ids)
        new_elites = [
            {"niche": list(k), "node_id": nid,
             "F": round(cf, 6), "credible_F": round(cf, 6)}
            for k, (nid, cf) in sorted(self.elites.items(),
                                       key=lambda x: -x[1][1])
            if nid in new_set][:10]
        fail_counts: dict[str, int] = {}
        for nid in new_ids:
            node = self.nodes.get(nid)
            reason = (node.evaluation.failure_reason
                      if node and node.evaluation else None)
            if reason:
                fail_counts[reason] = fail_counts.get(reason, 0) + 1
        done = [i for i in ideas
                if i.outcome and i.outcome.get("seq", 0) > since_count]
        done.sort(key=lambda i: -i.outcome.get("seq", 0))
        return {
            "evaluated_delta": len(new_ids),
            "best_F": {
                "prev": (round(prev_best_F, 6)
                         if prev_best_F is not None else None),
                "now": round(self.best_F, 6),
                "improved": (prev_best_F is not None
                             and self.best_F > prev_best_F + 1e-12),
            },
            "new_elites": new_elites,
            "ideas_completed": [_idea_row(i) for i in done[:20]],
            "new_failures": fail_counts,
        }

    def _node_brief(self, node: Node) -> dict:
        ev = node.evaluation
        champ = None
        if ev and ev.per_t:
            champ = next((p for p in ev.per_t if p["t"] == ev.champion_t),
                         ev.per_t[0])
        champ_brief = None
        if champ:
            champ_brief = {k: champ.get(k) for k in
                           ("t", "n", "k", "k_over_n", "d_probe", "G_gain",
                            "gamma_novelty", "coset_count_D")}
            champ_brief.update(weight_fields_of_row(champ))
            # distance credibility + structural fingerprint: lets the LLM learn
            # from credible winners and reason about the girth/4-cycles and
            # decomposability of Hx and Hz separately, not only about scalar scores
            champ_brief["d_source"] = champ.get("d_source")
            champ_brief["d_reliable"] = self._d_reliable(champ)
            champ_brief["structural"] = champ.get("structural")
        return {
            "id": node.id,
            "credible_F": round(self._credible_F(node), 6),
            "raw_F": round(node.F, 6),
            "level": node.mutation_level, "task_kind": node.task_kind,
            "tags": node.tags, "parents": node.parent_ids,
            "spec_summary": spec_summary(node.spec),
            "champion": champ_brief,
            # the creator's exploration notes: when looking at top candidates
            # the researcher/curator can read how the code was made (what was
            # tried, why this form won)
            "note": worker_note_of(node)[:200] or None,
        }

    def _coverage_gaps(self) -> list[str]:
        """MAP-Elites cells not yet explored (conceptual hints, not exhaustive)."""
        families = {k[0] for k in self.elites}
        stabs = {"K:trivial", "non_normal_K"}
        seen = {(k[0], k[1]) for k in self.elites}
        gaps = [f"{fam} + {st} has no archive entry yet"
                for fam in sorted(families) for st in sorted(stabs)
                if (fam, st) not in seen]
        if not self.elites:
            gaps.append("archive is empty")
        return gaps[:10]

    # ------------------------------------------------------------------ #
    # Contrastive pairs                                                  #
    # ------------------------------------------------------------------ #
    def top_contrastive_pairs(self, M: int = 15) -> list[dict]:
        """Select the most informative parent-child pairs.

        Information = credible_F difference / structural difference; edges that
        can provide targeted evidence for unsettled lessons are up-weighted. A
        few "invariance" pairs (large structural difference, almost the same
        result -> pruning lessons) are also kept."""
        # Unsettled = positive lessons not yet confirmed (hypothesis/leaning)
        # plus confirmed lessons that have accumulated counterexamples
        # (contested). These most need further contrasts to settle or refute
        # them, so edges matching their tags are up-weighted.
        hypo_tags: set[str] = set()
        for lesson in self.lessons.values():
            if lesson.status in ("hypothesis", "leaning") or (
                    lesson.status == "confirmed" and lesson.counter_evidence):
                hypo_tags |= set(lesson.tags)

        scored: list[tuple[float, dict]] = []
        invariant: list[tuple[float, dict]] = []
        for child in self.evaluated_nodes():
            for pid in child.parent_ids:
                parent = self.nodes.get(pid)
                if parent is None or parent.status != "evaluated":
                    continue
                axes = self._changed_axes_between(parent, child)
                dist = max(1, len(axes))
                parent_cf = self._credible_F(parent)
                child_cf = self._credible_F(child)
                delta = child_cf - parent_cf
                pair = {
                    "parent": self._node_brief(parent),
                    "child": self._node_brief(child),
                    "edge_level": child.mutation_level,
                    "changed_axes": axes,
                    # delta_F is kept for prompt compatibility but now means only
                    # the credible_F difference; raw_delta_F is for auditing the
                    # bias caused by distance upper bounds and is not used for
                    # ranking or lessons.
                    "delta_F": round(delta, 6),
                    "delta_credible_F": round(delta, 6),
                    "raw_delta_F": round(child.F - parent.F, 6),
                    "type": "difference",
                }
                info = abs(delta) / dist
                if hypo_tags & (set(parent.tags) | set(child.tags)):
                    info *= 1.5           # targeted evidence
                base = max(parent_cf, child_cf)
                if dist >= 2 and abs(delta) < 0.05 * max(base, 0.05):
                    inv_pair = dict(pair, type="invariance")
                    invariant.append((dist - abs(delta), inv_pair))
                scored.append((info, pair))

        scored.sort(key=lambda x: -x[0])
        invariant.sort(key=lambda x: -x[0])
        n_inv = max(1, M // 5) if invariant else 0
        picked = [p for _, p in scored[: M - n_inv]]
        chosen_ids = {(p["parent"]["id"], p["child"]["id"]) for p in picked}
        for _, p in invariant:
            if len(picked) >= M:
                break
            if (p["parent"]["id"], p["child"]["id"]) not in chosen_ids:
                picked.append(p)
        return picked

    # ------------------------------------------------------------------ #
    # Persistence / recovery                                             #
    # ------------------------------------------------------------------ #
    def _persist_node(self, node: Node) -> None:
        if not self.run_dir:
            return
        path = os.path.join(self.run_dir, "nodes.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(node.to_dict(), ensure_ascii=False) + "\n")

    def _persist_lessons(self) -> None:
        if not self.run_dir:
            return
        path = os.path.join(self.run_dir, "lessons.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump([l.to_dict() for l in self.lessons.values()], f,
                      ensure_ascii=False, indent=1)

    def load(self) -> int:
        """Restore from run_dir (--resume). Returns the number of restored node records."""
        if not self.run_dir:
            return 0
        path = os.path.join(self.run_dir, "nodes.jsonl")
        count = 0
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    node = Node.from_dict(json.loads(line))
                    self._normalize_champion(node)
                    # Normalize structure tags before a last-wins record enters
                    # the graph. Current records have per-t inspect summaries
                    # and are rebuilt fully from the champion; for legacy
                    # records the family is made unique and LP is corrected from
                    # the champion row's degenerated_to_LP (the old format did
                    # not store per-t K, which must not be guessed).
                    if self._champion_inspect(node) is not None:
                        self._finalize_tags(node, None)
                    else:
                        self._finalize_family_tag(node)
                    is_new = node.id not in self.nodes   # write-backs append records with the same id (last-wins)
                    self.nodes[node.id] = node
                    self.spec_hashes[canonical_candidate_hash(
                        node.spec, node.family_id)] = node.id
                    if is_new:                           # count distinct node_ids so write-back rows do not inflate the count
                        self.evaluated_count += 1
                        self.eval_order.append(node.id)  # the file is append-only, i.e. in time order
                    reason = (node.evaluation.failure_reason
                              if node.evaluation else None)
                    # Rebuild the failure profile (deque(maxlen=100) keeps only
                    # the latest 100); otherwise recent_failures would be empty
                    # for the first curator/council rounds after --resume and
                    # the digest would be degraded.
                    if is_new and (reason or node.status == "rejected"):
                        self.recent_failures.append({
                            "node_id": node.id, "reason": reason or "rejected",
                            "level": node.mutation_level, "tags": node.tags,
                            "summary": spec_summary(node.spec),
                        })
                    count += 1
        # Rebuild elites/best_F once from the final node states: nodes.jsonl is
        # append-only and write-backs append new records with the same id, so
        # an incremental, increase-only _update_elites would keep stale high F
        # values of old records; only a full rebuild after last-wins is correct
        # (see _recompute_archive). Harmless no-op for an empty graph.
        self._recompute_archive()
        lp = os.path.join(self.run_dir, "lessons.json")
        if os.path.exists(lp):
            with open(lp, "r", encoding="utf-8") as f:
                for d in json.load(f):
                    lesson = Lesson.from_dict(d)
                    self.lessons[lesson.id] = lesson
        self.refresh_lessons()
        return count


def _idea_row(idea: Idea) -> dict:
    """One row of ideas_history / ideas_completed: status/level/title/tags + a one-line outcome.

    Only the title is included, not the full proposal (enough to recognize
    duplicate intents; the full text costs about 5x the tokens and invites
    copying old proposals). Validation/ablation entries also carry lesson_id:
    backprop does not judge polarity mechanically; for a pending validation
    the Curator outputs a three-way settlement and the framework then writes
    evidence / counter_evidence atomically."""
    res = None
    if idea.outcome:
        o = idea.outcome
        if o.get("failure_reason"):
            res = f"{o.get('node_id')} failed:{o['failure_reason']}"
        else:
            verdict = ("promoted to elite" if o.get("is_elite")
                       else "beat parent" if o.get("beat_parent")
                       else "mediocre (neither elite nor beat parent)")
            cw = o.get("overall_weight")       # present only in weight_class_objective outcomes
            if cw is not None:
                pw = o.get("parent_overall_weight")
                move = f"w{pw}→w{cw}" if pw is not None and pw != cw else f"w{cw}"
                if o.get("out_of_weight_domain"):
                    verdict = (f"w{cw} is outside the overall_weight domain "
                               "(archived, no credit, never a parent)")
                elif o.get("beat_weight_record"):
                    verdict = (f"new w{cw} record"
                               + ("; promoted to elite" if o.get("is_elite") else ""))
                elif o.get("weight_record_before") is not None:
                    verdict += f"; below w{cw} record {o['weight_record_before']}"
                verdict = f"[{move}] {verdict}"
            res = (f"{o.get('node_id')} "
                   f"credible_F={o.get('credible_F', o.get('F', 0))} {verdict}")
    elif idea.status == "dropped":
        # drop_reason is the primary cause (match-miss diagnosis /
        # measurement-only guard / enqueue rejection); without it, fall back to
        # the generic match-miss text.
        res = "dropped: " + (idea.drop_reason
                             or f"no parent matched (misses={idea.match_misses})")
    row = {"status": idea.status, "level": idea.level, "title": idea.title,
           "tags": idea.tags, "result": res}
    if idea.lesson_id:                       # most rows have none; included only when set, to save tokens
        row["lesson_id"] = idea.lesson_id
    return row


def verifiable_row(row: dict) -> bool:
    """d_probe (an upper bound) is below VERIFIABLE_D_BELOW, so the true d is
    smaller still and an exact distance verification is feasible later."""
    d = row.get("d_probe")
    return d is not None and float(d) < VERIFIABLE_D_BELOW


def _record_entry(node: Node, row: dict, cs: float) -> dict:
    return {"node_id": node.id, "t": row.get("t"), "n": row.get("n"),
            "k": row.get("k"), "d_probe": row.get("d_probe"),
            "credible_F": float(cs)}


def record_view(entry: dict | None) -> dict | None:
    """External view of a record entry (credible_F rounded to 6 digits)."""
    if entry is None:
        return None
    return {**entry, "credible_F": round(entry["credible_F"], 6)}


def _weight_set(value) -> set[int]:
    """Parse target_parent_filter.overall_weight: an int / list of ints / "8,9"; invalid input gives an empty set (no match)."""
    items = value if isinstance(value, (list, tuple, set)) else str(value).split(",")
    out: set[int] = set()
    for item in items:
        try:
            out.add(int(str(item).strip()))
        except ValueError:
            continue
    return out


def _score_in_range(F: float, rng: str) -> bool:
    rng = rng.strip().replace(" ", "")
    try:
        if rng.startswith(">="):
            return F >= float(rng[2:])
        if rng.startswith(">"):
            return F > float(rng[1:])
        if rng.startswith("<="):
            return F <= float(rng[2:])
        if rng.startswith("<"):
            return F < float(rng[1:])
        if "-" in rng:
            lo, hi = rng.split("-", 1)
            return float(lo) <= F <= float(hi)
    except ValueError:
        return True
    return True


def _round_stats(stats: dict) -> dict:
    out = {}
    for tag, s in sorted(stats.items(), key=lambda kv: -kv[1].get("n", 0))[:25]:
        out[tag] = {"n": s.get("n", 0),
                    "mean_F": round(s.get("mean_F", 0.0), 6),
                    "best_F": round(s.get("best_F", 0.0), 6),
                    "mean_credible_F": round(s.get("mean_F", 0.0), 6),
                    "best_credible_F": round(s.get("best_F", 0.0), 6)}
    return out
