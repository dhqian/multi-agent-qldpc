"""Evaluator: the fixed, LLM-free "examiner".

Hard rule: it looks only at the generated H_X, H_Z (the npz files produced by the sandbox)
and never reads the recipe's textual description.

Code-family evaluation:
  1. adaptive t scan: a geometric ladder locates the block-length window, then t is sampled
     with a stride inside the window (n(t) is monotone for all target families; building
     groups in pure Python is expensive, so a linear scan over every t is unaffordable; at
     most max_window_ts values of t are taken inside the window);
  2. for the sampled t, generate the matrices in the sandbox and filter for validity
     (CSS, k>0, LDPC overall-weight cap, per-t degeneracy guard for require_beyond_LP);
  3. pick K_rate representative codes by the complementary max-k / max-rate / next-max-k
     rule and run the full scoring on them;
  4. choose the champion by the uniform credible score; record the raw per_t details +
     Tanner fingerprints.

Two scoring backends:
  * full  — qec_score.score_css_code: BP+OSD Monte Carlo gain G, QDistEvol distance
            (needs ldpc + codedistance, see environment.yml)
  * cheap — S = k/n, d=1, G=1 (no heavy dependencies; only for tests/smoke runs; scores
            are not comparable with full)

γ is used only for deduplication: SearchRun computes the BLISS canonical signature of every
candidate; an exact duplicate gets γ=0 and S=0 (rejected), a non-duplicate gets γ=1, which
is not multiplied into the score (S_score=S_raw). Approximate WL fingerprints are not used
on the search hot path.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
from dataclasses import dataclass

from bp_search.models import Evaluation, Node
from bp_search.sandbox import Sandbox, load_matrices
from bp_search.score_policy import choose_credible_champion, raw_score
from bp_search.spec import get_constraints


@dataclass
class EvalSettings:
    n_window: tuple[int, int] = (200, 1000)
    t_min: int = 2
    t_max: int = 500
    K_rate: int = 3
    scoring_backend: str = "full"          # full | cheap
    max_window_ts: int = 12                # maximum number of t evaluated inside the window
    max_probe_errors: int = 4              # consecutive build failures allowed before the window is found
    fingerprint_M: int = 128
    fingerprint_r_max: int = 3
    fingerprint_seed: int = 0
    structural_girth_node_cap: int = 4000  # (n+m) cap for the igraph girth of each Hx/Hz Tanner graph
    store_matrices: bool = True
    # Automatic distance escalation: when d/√n exceeds credible_ratio, re-run QDistEvol with
    # the heavy verify_cfg budget inside the scoring subprocess and recompute S. No escalation
    # if verify_cfg is None, credible_ratio <= 0 or escalate_incredible_distance is False.
    escalate_incredible_distance: bool = False
    verify_cfg: object = None              # qec_score.Config of the heavy QDistEvol run
    credible_ratio: float = 0.0            # d/√n plausibility threshold (matches credible_d_sqrt_n_ratio)
    d_cap: float = 0.0                     # absolute cap on the distance term (matches score_d_cap; 0 = none; affects only champion choice/F)


class Evaluator:
    def __init__(self, settings: EvalSettings, sandbox: Sandbox,
                 eval_cfg=None, archive=None, matrices_dir: str | None = None,
                 score_pool=None, family_registry=None):
        """eval_cfg: qec_score.Config (required for the full backend);
        archive: qec_score.dedup.DedupSet (exact BLISS deduplication archive, γ ∈ {0,1};
        shared by both backends; None = no deduplication, e.g. for a probe evaluator);
        score_pool: bp_search.score_pool.ScorePool (parallel scoring for the full backend;
        None = serial, in-process)."""
        self.s = settings
        self.sandbox = sandbox
        self.eval_cfg = eval_cfg
        self.archive = archive
        self.matrices_dir = matrices_dir
        self.score_pool = score_pool
        self.family_registry = family_registry
        self._archive_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    def run(self, node: Node, repair_probes: list[dict] | None = None,
            valid_t_hint: list[int] | None = None, *,
            family_src: str | None = None,
            components_src: str | None = None,
            must_score_ts: list[int] | None = None) -> Evaluation:
        """must_score_ts: values of t that must get a full scoring slot (anchors of the
        historical distance evidence carried by seeds). They are forced into the sampling
        window and the representatives (without taking regular K_rate slots); otherwise a
        historical proven/10^6 upper bound would be silently lost whenever that t happened
        not to be sampled or chosen as a representative."""
        ev = Evaluation()
        cons = get_constraints(node.spec)
        probe_cache = {p["t"]: p for p in (repair_probes or []) if p.get("ok")}
        program_src, program_kwargs = self._program(
            node, family_src=family_src, components_src=components_src)
        must_ts = sorted({int(t) for t in (must_score_ts or [])})

        window_ts = self._scan_window(
            node, valid_t_hint, probe_cache, ev,
            program_src=program_src, program_kwargs=program_kwargs,
            must_ts=must_ts)
        if not window_ts:
            ev.failure_reason = self._dominant_failure(ev.attempts, "no_valid_t")
            return ev

        # ---- generation + validity filter ---------------------------------- #
        # Matrices must survive until scoring ends: when they are not kept, they still go
        # to the evaluator's own temporary directory first
        ts = [t for t, _ in window_ts]
        persist = bool(self.s.store_matrices and self.matrices_dir)
        if persist:
            keep_dir = os.path.join(self.matrices_dir, node.id)
        else:
            keep_dir = tempfile.mkdtemp(prefix=f"bp_eval_{node.id}_")
        try:
            gen = self.sandbox.generate(
                program_src, ts, keep_dir=keep_dir, **program_kwargs)
            return self._filter_and_score(node, window_ts, gen, cons, ev,
                                          must_ts=must_ts)
        finally:
            if not persist:
                shutil.rmtree(keep_dir, ignore_errors=True)

    def _filter_and_score(self, node: Node, window_ts, gen, cons,
                          ev: Evaluation, *,
                          must_ts: list[int] | None = None) -> Evaluation:
        valid: list[dict] = []
        for (t, info), rep in zip(window_ts, gen):
            if not rep.get("ok"):
                ev.attempts.append({"t": t, "reason": "generate_error",
                                    "detail": str(rep.get("error", ""))[:300]})
                continue
            if not rep["css_ok"]:
                ev.attempts.append({"t": t, "reason": "css_fail"})
                continue
            # per-t degeneracy guard: some families degenerate only at some t (e.g. the group is abelian for small t)
            if cons["require_beyond_LP"] and info.get("degenerate_LP"):
                ev.attempts.append({"t": t, "reason": "degenerate_LP"})
                continue
            if rep["k"] <= 0:
                ev.attempts.append({"t": t, "reason": "k=0", "n": rep["n"]})
                continue
            overall_weight = rep.get(
                "overall_weight",
                max(rep["row_wt_max"], rep["col_wt_max"]))
            if overall_weight > cons["max_overall_weight"]:
                ev.attempts.append({
                    "t": t, "reason": "ldpc_violation", "n": rep["n"],
                    "row_wt": rep["row_wt_max"],
                    "total_col_wt": rep["col_wt_max"],
                    "overall_weight": overall_weight,
                    "weight_cap": cons["max_overall_weight"]})
                continue
            valid.append({"t": t, "inspect": info, "report": rep})

        if not valid:
            ev.failure_reason = self._dominant_failure(ev.attempts, "no_valid_t")
            return ev

        # ---- complementary representatives: max-k / max-rate / next-max-k -- #
        # Still only K_rate codes get the full scoring, but the high-rate end gets at least
        # one slot of its own, so the representatives do not all crowd at the largest n.
        # Ties in max-k prefer smaller n (higher rate; later proofs/re-checks are cheaper).
        chosen = self._choose_representatives(valid, self.s.K_rate)
        chosen_ts = {item["t"] for item in chosen}
        # Seed evidence anchors always get a scoring slot (extra slots, regular representatives unaffected).
        for item in valid:
            if item["t"] in (must_ts or ()) and item["t"] not in chosen_ts:
                chosen.append(item)
                chosen_ts.add(item["t"])
        for per_t in self._score_chosen(node, chosen):
            ev.per_t.append(per_t)
        for item in valid:
            if item["t"] in chosen_ts:
                continue
            ev.per_t.append(self._cheap_row(item["t"], item["report"],
                                            item["inspect"], scored=False))

        champion = choose_credible_champion(ev.per_t, self.s.credible_ratio, self.s.d_cap)
        if champion is None:
            ev.F_family = 0.0
            ev.champion_t = chosen[0]["t"] if chosen else None
        else:
            # F_family keeps the champion's raw score for auditing; MAP/scheduling always read the credible score.
            ev.F_family = raw_score(champion)
            ev.champion_t = champion.get("t")
        ev.failure_reason = None
        return ev

    @staticmethod
    def _choose_representatives(valid: list[dict], k_rate: int) -> list[dict]:
        """Complementary representative selection that does not increase the number of full scorings.

        Order: largest k, then largest k/n among the rest, then largest k among the rest;
        for K_rate > 3 the remaining slots are filled by largest k. Ties in k always prefer
        smaller n.
        """
        remaining = list(valid)
        chosen: list[dict] = []

        def pop_best(by_rate: bool = False) -> None:
            if not remaining:
                return

            def key(item: dict) -> tuple:
                rep = item["report"]
                n, k = int(rep["n"]), int(rep["k"])
                rate = k / n
                if by_rate:
                    return (rate, k, -n, -int(item["t"]))
                return (k, -n, rate, -int(item["t"]))

            idx = max(range(len(remaining)), key=lambda i: key(remaining[i]))
            chosen.append(remaining.pop(idx))

        limit = max(0, min(int(k_rate), len(remaining)))
        if limit >= 1:
            pop_best(by_rate=False)
        if limit >= 2:
            pop_best(by_rate=True)
        while len(chosen) < limit:
            pop_best(by_rate=False)
        return chosen

    # ------------------------------------------------------------------ #
    # adaptive t scan                                                    #
    # ------------------------------------------------------------------ #
    def _scan_window(self, node: Node, valid_t_hint: list[int] | None,
                     probe_cache: dict[int, dict],
                     ev: Evaluation, *, program_src: str | None,
                     program_kwargs: dict,
                     must_ts: list[int] | None = None
                     ) -> list[tuple[int, dict]]:
        n_min, n_max = self.s.n_window
        domain = self._domain(valid_t_hint)
        if not domain:
            return []

        consecutive_errors = 0

        def probe(ts: list[int]) -> None:
            need = [t for t in ts if t not in probe_cache]
            if need:
                for t, info in zip(
                        need,
                        self.sandbox.inspect(
                            program_src, need, **program_kwargs)):
                    probe_cache[t] = info

        def n_of(t: int) -> int | None:
            nonlocal consecutive_errors
            probe([t])
            info = probe_cache[t]
            if not info.get("ok"):
                consecutive_errors += 1
                ev.attempts.append({"t": t, "reason": "generate_error",
                                    "detail": str(info.get("error", ""))[:200]})
                return None
            consecutive_errors = 0
            return int(info["n"])

        # Phase 1: geometric steps along the domain index to locate the window / overshoot point
        below_idx = None          # last index with n < n_min
        in_idx = None             # first index with n inside the window
        above_idx = None          # first index with n > n_max
        idx = 0
        while idx < len(domain):
            n = n_of(domain[idx])
            if n is None:
                if consecutive_errors >= self.s.max_probe_errors:
                    return []
                idx += 1
                continue
            if n > n_max:
                above_idx = idx
                break
            if n >= n_min:
                in_idx = idx
                break
            below_idx = idx
            idx = max(idx + 1, idx * 2 + 1)
        if in_idx is None and above_idx is not None and below_idx is not None:
            # the geometric step jumped over the window: back-fill by bisection
            lo, hi = below_idx, above_idx
            while hi - lo > 1:
                mid = (lo + hi) // 2
                n = n_of(domain[mid])
                if n is None:
                    break
                if n < n_min:
                    lo = mid
                elif n > n_max:
                    hi = mid
                else:
                    in_idx = mid
                    break
        if in_idx is None:
            for t, info in sorted(probe_cache.items()):
                if info.get("ok") and not (n_min <= info["n"] <= n_max):
                    ev.attempts.append({"t": t, "reason": "n_out_of_window",
                                        "n": info["n"]})
            return []

        # Phase 2: sample with a stride from in_idx until leaving the window (end point extrapolated from n ∝ t)
        t_lo = domain[in_idx]
        n_lo = probe_cache[t_lo]["n"]
        t_hi_est = min(domain[-1], max(t_lo, int(t_lo * n_max / max(n_lo, 1))))
        hi_idx_est = min(len(domain) - 1,
                         next((i for i in range(in_idx, len(domain))
                               if domain[i] >= t_hi_est), len(domain) - 1))
        span = max(1, hi_idx_est - in_idx)
        stride = max(1, span // max(1, self.s.max_window_ts - 1))
        sample_idx = list(range(in_idx, hi_idx_est + 1, stride))[: self.s.max_window_ts]
        probe([domain[i] for i in sample_idx])

        window: list[tuple[int, dict]] = []
        for i in sample_idx:
            t = domain[i]
            info = probe_cache.get(t) or {}
            if not info.get("ok"):
                ev.attempts.append({"t": t, "reason": "generate_error",
                                    "detail": str(info.get("error", ""))[:200]})
                continue
            if n_min <= info["n"] <= n_max:
                window.append((t, info))
            else:
                ev.attempts.append({"t": t, "reason": "n_out_of_window",
                                    "n": info["n"]})
        # also include in-window t that are already in the cache (e.g. Repair probes)
        for t, info in sorted(probe_cache.items()):
            if info.get("ok") and n_min <= info["n"] <= n_max \
                    and all(t != w for w, _ in window) and t in domain:
                window.append((t, info))
        # seed evidence anchors must be sampled, otherwise the distance write-back finds no scored row.
        must = [t for t in (must_ts or []) if t in domain]
        probe(must)
        for t in must:
            info = probe_cache.get(t) or {}
            if info.get("ok") and n_min <= info["n"] <= n_max \
                    and all(t != w for w, _ in window):
                window.append((t, info))
        window.sort()
        if len(window) <= self.s.max_window_ts:
            return window
        # above the sampling cap only regular points are trimmed; anchors are never cut.
        must_set = set(must)
        keep = [w for w in window if w[0] in must_set]
        rest = [w for w in window if w[0] not in must_set]
        return sorted(keep + rest[: max(0, self.s.max_window_ts - len(keep))])

    def _program(self, node: Node, *, family_src: str | None = None,
                 components_src: str | None = None
                 ) -> tuple[str | None, dict]:
        """Resolve either the split (family + components) program or a single-module build(t)."""
        if family_src is not None or components_src is not None:
            if not family_src or not components_src:
                raise ValueError(
                    "split candidate requires family_src and components_src")
            return None, {
                "family_src": family_src,
                "components_src": components_src,
            }
        if node.build_components_src:
            if self.family_registry is None:
                raise ValueError(
                    f"node {node.id} uses family_id but evaluator has no registry")
            family = self.family_registry.require(node.family_id)
            return None, {
                "family_src": family.build_group_src,
                "components_src": node.build_components_src,
            }
        if not node.generate_src:
            raise ValueError(f"node {node.id} has no executable candidate source")
        return node.generate_src, {}

    def _domain(self, valid_t_hint: list[int] | None) -> list[int]:
        if valid_t_hint:
            ts = sorted({int(t) for t in valid_t_hint
                         if self.s.t_min <= int(t) <= self.s.t_max})
            if ts:
                return ts
        return list(range(self.s.t_min, self.s.t_max + 1))

    # ------------------------------------------------------------------ #
    # scoring                                                            #
    # ------------------------------------------------------------------ #
    # Scoring: prepare (main process reads matrices) -> heavy computation (pool in parallel /
    # in-process) -> finalize (main process applies γ in order)
    def _score_chosen(self, node: Node, chosen: list[dict]) -> list[dict]:
        """Score the K chosen representative codes; returns per_t rows in the same order and length as chosen.

        Full backend with a process pool: **exact BLISS deduplication is first done in order
        in the main process** (`archive.classify_and_add`, recording the canonical hash /
        duplicate_of). γ==0 (exact duplicate) always implies S=0 (rejected as a duplicate), so
        it **short-circuits without sending d/G to the pool** (saving the most expensive part,
        QDistEvol + BP-OSD); only representatives with γ>0 have d/G computed in parallel in the
        pool and are finalised back in the main process. γ depends only on the matrices + the
        archive, not on d/G, and computing it up front preserves the archive insertion order
        (resume replay relies on that order).
        Otherwise (cheap backend / no pool): one by one in-process (_score_one, also with the
        γ short-circuit first).
        """
        if self.s.scoring_backend != "full" or self.score_pool is None:
            return [self._score_one(node, item) for item in chosen]

        vcfg, ratio = self._escalation_params()
        prepared = [self._prepare_score(node, item) for item in chosen]
        for p in prepared:                               # main process computes γ + fingerprint + add, in order
            p["gamma"] = self._novelty_and_add(p)
        jobs, idx = [], []
        for i, p in enumerate(prepared):
            # missing matrices are not sent to the pool; γ==0 exact duplicate -> S=0, skip the expensive d/G
            if p["Hx"] is not None and p["gamma"] is not None and p["gamma"] > 0.0:
                jobs.append((p["npz"], self.eval_cfg, p["name"], vcfg, ratio))
                idx.append(i)
        results = self.score_pool.map(jobs)
        res_by_i = {i: results[k] for k, i in enumerate(idx)}
        return [self._finalize_score(p, res_by_i.get(i))
                for i, p in enumerate(prepared)]

    def _novelty_and_add(self, prepared: dict) -> float | None:
        """Exact BLISS deduplication and structural analysis, in order, in the main process.

        The canonical signature is computed for every candidate; duplicates short-circuit
        before entering the d/G process pool. SearchRun's gamma is therefore only 0/1, and no
        approximate WL fingerprint is computed.
        """
        Hx, Hz, row = prepared["Hx"], prepared["Hz"], prepared["row"]
        if Hx is None:
            return None
        row["tanner_fingerprint"] = None
        row["tanner_canonical_hash"] = None
        row["duplicate_of"] = None
        row["structural"] = self._structural(Hx, Hz)
        gamma = 1.0
        if self.archive is not None:
            with self._archive_lock:
                if not hasattr(self.archive, "classify_and_add"):
                    raise TypeError(
                        "Evaluator search archive must provide exact BLISS "
                        "classify_and_add(); WL-only archives are unsupported")
                result = self.archive.classify_and_add(
                    Hx, Hz, name=prepared["name"])
                gamma = 1.0 if result["is_new"] else 0.0
                row["tanner_canonical_hash"] = result["canonical_hash"]
                row["duplicate_of"] = result["duplicate_of"]
        return gamma

    def _escalation_params(self):
        """(verify_cfg, credible_ratio); returns (None, 0.0) when disabled, so the escalation helper short-circuits."""
        if (self.s.escalate_incredible_distance and self.s.verify_cfg is not None
                and self.s.credible_ratio and self.s.credible_ratio > 0):
            return self.s.verify_cfg, float(self.s.credible_ratio)
        return None, 0.0

    def _score_one(self, node: Node, item: dict) -> dict:
        """In-process scoring (cheap backend / no pool / fallback); shares finalize with the pool path.
        γ is computed first here too: an exact duplicate (γ==0) gets S=0 directly and score_css_code is not run (saves d/G)."""
        p = self._prepare_score(node, item)
        p["gamma"] = self._novelty_and_add(p)
        result = None
        skip = p["gamma"] is not None and p["gamma"] <= 0.0   # γ==0 -> skip d/G
        if p["Hx"] is not None and not skip and self.s.scoring_backend == "full":
            from qec_score.scoring import score_css_code
            result = score_css_code(p["Hx"], p["Hz"], cfg=self.eval_cfg,
                                    name=p["name"], verbose=False, archive=None)
            vcfg, ratio = self._escalation_params()
            if vcfg is not None:               # no-pool path: escalation runs in this (main) process and holds the GIL
                from bp_search.distance_escalation import maybe_escalate_distance
                result = maybe_escalate_distance(p["Hx"], p["Hz"], result, vcfg, ratio)
        return self._finalize_score(p, result)

    def _prepare_score(self, node: Node, item: dict) -> dict:
        """Main-process side: build the base row + read the matrices (needed both by the pool and by the main-process fingerprint/gamma step)."""
        t, rep, info = item["t"], item["report"], item["inspect"]
        row = self._cheap_row(t, rep, info, scored=True)
        Hx = Hz = None
        if rep.get("npz"):
            try:
                Hx, Hz = load_matrices(rep["npz"])
            except Exception:
                Hx = Hz = None
        return {"row": row, "rep": rep, "npz": rep.get("npz"),
                "Hx": Hx, "Hz": Hz, "name": f"{node.id}_t{t}"}

    def _finalize_score(self, prepared: dict, result: dict | None) -> dict:
        """Main-process side: fix S after deduplication, using the γ precomputed by _novelty_and_add (prepared["gamma"]).

        γ is used only for deduplication: γ==0 (exact duplicate) -> S=0 short-circuit (result
        is None; the code was not sent to the pool and d/G was skipped); for γ>0,
        **S_score = S_raw and γ is not multiplied into the score** (it is only recorded in
        gamma_novelty for the digest/analysis). Fingerprint/structure/archive.add were already
        done in order in _novelty_and_add.
        result: output of score_css_code (archive=None -> S_raw); None = not sent to the pool
        (missing matrices or γ==0).
        """
        row, rep = prepared["row"], prepared["rep"]
        if prepared["Hx"] is None:
            row["S_score"] = 0.0
            row["score_status"] = "matrices_missing"
            return row
        gamma = prepared.get("gamma")
        gamma = 1.0 if gamma is None else float(gamma)
        if gamma <= 0.0:                        # exact duplicate: S=0, d/G not computed
            row.update({"d_probe": None, "G_gain": None, "gamma_novelty": 0.0,
                        "S_score": 0.0, "S_raw": 0.0, "d_source": "skipped_gamma0"})
            row["score_status"] = "skipped_gamma0"
            return row

        if self.s.scoring_backend == "full":
            if not result or result.get("status") != "ok":
                row["S_score"] = 0.0
                row["score_status"] = (result or {}).get("status") or "error"
                return row
            S_raw = float(result.get("S_raw") or 0.0)
            d_probe, G = result.get("d_probe"), result.get("G")
        else:  # cheap: S_raw = k/n, d=1, G=1 (tests/smoke runs only)
            S_raw = rep["k"] / rep["n"]
            d_probe, G = 1, 1.0

        # d_source records where d_probe comes from, for the digest's credibility check:
        # full = QDistEvol upper bound; seeds may replay an existing exact_proven value after
        # evaluation; cheap = fake smoke-run distance; after escalation it is
        # qdistevol_upper_escalated (an upper bound tightened with the heavy budget, more
        # trustworthy than a plain upper bound).
        escalated = bool(result.get("d_escalated")) if (
            self.s.scoring_backend == "full" and result) else False
        d_src = ("cheap" if self.s.scoring_backend != "full"
                 else "qdistevol_upper_escalated" if escalated else "qdistevol_upper")
        # γ semantics: deduplication only (γ==0 exact duplicate -> S=0, rejected); it is **not**
        # multiplied into the score. With S = γ·S_raw, a refined offspring (fingerprint close to
        # its parent -> γ<1) could not displace the parent in the archive even when its d/G
        # genuinely improved, which would defeat the scheduler's late-stage L1/L2 refinement.
        # γ is still recorded in gamma_novelty.
        row.update({"d_probe": d_probe, "G_gain": G, "gamma_novelty": gamma,
                    "S_score": S_raw, "S_raw": S_raw, "d_source": d_src})
        if escalated:
            row["d_probe_pre_escalation"] = result.get("d_probe_pre_escalation")
        return row

    def _cheap_row(self, t: int, rep: dict, info: dict, scored: bool) -> dict:
        return {
            "t": t, "n": rep["n"], "k": rep["k"],
            "k_over_n": round(rep["k"] / rep["n"], 6),
            "d_probe": None, "G_gain": None, "gamma_novelty": None,
            "S_score": 0.0,
            "row_wt_max": rep["row_wt_max"], "col_wt_max": rep["col_wt_max"],
            "overall_weight": rep.get(
                "overall_weight",
                max(rep["row_wt_max"], rep["col_wt_max"])),
            "coset_count_D": info.get("coset_count_D"),
            "css_ok": rep["css_ok"], "ldpc_ok": True,
            "degenerated_to_LP": bool(info.get("degenerate_LP")),
            # Persist only the group-theoretic summary needed to rebuild tags. GraphManager must
            # take K/LP from the row of the current champion_t, not from Repair's first probe t;
            # this also follows the row when a distance write-back changes the champion.
            # Large fields such as local_terms_canonical are not stored.
            "inspect_summary": {
                "t": int(t),
                "abelian": bool(info.get("abelian")),
                "normal_flags": dict(info.get("normal_flags") or {}),
                "stab_sizes": dict(info.get("stab_sizes") or {}),
                "all_K_trivial": bool(info.get("all_K_trivial")),
                "degenerate_LP": bool(info.get("degenerate_LP")),
            },
            "scored": scored,
            "tanner_fingerprint": None,
            "tanner_canonical_hash": None,
            "duplicate_of": None,
            "structural": None,       # structural fingerprint; filled only for scored rows (in _novelty_and_add)
            "d_source": None,         # source of d_probe; scored rows get qdistevol_upper/cheap
        }

    def _structural(self, Hx, Hz) -> dict | None:
        """Structural fingerprint of the CSS sectors (girth_hx/hz, 4-cycles, degrees, decomposability) for the LLMs' structural reasoning.
        Delegates to construction.structural_report, wrapped in a try: structural analysis must never interrupt evaluation."""
        try:
            from bp_search.construction import structural_report
            return structural_report(
                Hx, Hz, girth_node_cap=self.s.structural_girth_node_cap)
        except Exception:                            # noqa: BLE001
            return None

    @staticmethod
    def _dominant_failure(attempts: list[dict], fallback: str) -> str:
        # semantic priority: reasons showing that "the recipe itself is wrong" come before "the window does not fit"
        priority = ["generate_error", "css_fail", "k=0", "ldpc_violation",
                    "degenerate_LP"]
        counts: dict[str, int] = {}
        for a in attempts:
            counts[a["reason"]] = counts.get(a["reason"], 0) + 1
        for reason in priority:
            if counts.get(reason):
                return reason
        return fallback


def make_archive(eval_cfg=None, settings: EvalSettings | None = None):
    """SearchRun exact-dedup archive.

    The search policy uses gamma only as a duplicate gate, so every candidate
    goes directly through BLISS.  ``qec_score.novelty.Archive`` remains
    available to standalone callers that explicitly want soft WL novelty.
    """
    from qec_score.dedup import DedupSet
    return DedupSet()
