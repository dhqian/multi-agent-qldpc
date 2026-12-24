"""Event-driven main loop.

The search runs continuously rather than in discrete rounds:

  Fast loop (parallel worker pipeline):
    Scheduler.select -> Worker(LLM) -> Repair -> Evaluator -> write-back + credit backprop
    -- worker threads only do work without shared writes (LLM calls, sandbox,
       scoring); every GM/Scheduler state change happens on the main thread
       (lock-free design).

  Slow loop (triggered by the number of processed candidates, two tiers):
    * Curator solo summary: every curator_every candidates (frequent, cheap)
    * Researcher council: every council_every candidates, or after
      council_stall consecutive failures
      -- the expert stage runs in a background thread so that it does not
         block the fast loop;
         synthesize and all state write-back stay on the main thread (the
         lock-free design is unchanged).
"""
from __future__ import annotations

import json
import os
import queue as queue_mod
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

from bp_search.config import SearchConfig, load_eval_config
from bp_search.evaluator import EvalSettings, Evaluator, make_archive
from bp_search.family_registry import (FamilyRegistry, FamilyRegistryError,
                                       GroupFamily, family_from_draft)
from bp_search.graph_manager import GraphManager
from bp_search.llm.client import LLMError, RateLimitError, make_client
from bp_search.llm.council import CouncilQuorumError, ResearcherCouncil
from bp_search.llm.curator import Curator
from bp_search.llm.worker import Worker
from bp_search.models import (CONF_LEANING, PRIOR_SEED_HELD, Evaluation, Lesson,
                              Node, TaskUnit, VerificationRequest, positive_tier)
from bp_search.qdist_verification import (PROFILE_NAME, build_candidate_pool,
                                          build_candidate_window,
                                          failed_verification_notes,
                                          locate_matrix_artifact, matrix_hash,
                                          prepare_request, qdist_cli_path,
                                          run_request,
                                          verification_failure_stats)
from bp_search.repair import Repair, RepairResult
from bp_search.sandbox import Sandbox, load_matrices
from bp_search.scheduler import Scheduler
from bp_search.seeds import (initial_families, initial_seeds,
                             seed_distance_matrix_hashes,
                             seed_must_score_ts,
                             seed_proven_distances,
                             seed_verified_upper_bounds)
from bp_search.spec import keep_semantic_tags


@dataclass
class JobResult:
    task: TaskUnit
    node: Node | None                 # None when the worker failed
    repair: RepairResult | None
    evaluation: Evaluation | None
    inspect_info: dict | None
    family: GroupFamily | None = None
    error: str | None = None
    rate_limited: bool = False        # worker failed due to rate limiting/overload (feeds the circuit breaker)
    call_id: str | None = None


# Tool names of the researcher's online literature search (mounted under their
# server key -> mcp__<server>__*). Researcher only -- the curator/worker
# TOOL_GROUPS never contain these literature MCP tools (when
# agent_builtin_tools=true and agent_builtin_web=true, roles with built-in
# tools additionally get Claude Code's built-in WebSearch/WebFetch).
#
# arxiv-mcp-server (free, arXiv only): excludes semantic_search/reindex (need
# the extra [pro] dependency) and watch_topic/check_alerts (cross-session
# subscriptions, not useful for one-off searches).
RESEARCHER_ARXIV_TOOLS = ("mcp__arxiv__search_papers", "mcp__arxiv__get_abstract",
                          "mcp__arxiv__download_paper", "mcp__arxiv__read_paper",
                          "mcp__arxiv__list_papers", "mcp__arxiv__citation_graph")
# Exa hosted MCP: three search tools plus the unified Exa Agent deep-research entry point.
RESEARCHER_EXA_TOOLS = ("mcp__exa__web_search_exa", "mcp__exa__web_search_advanced_exa",
                        "mcp__exa__web_fetch_exa", "mcp__exa__agent_run")


def build_researcher_web_config(cfg: SearchConfig, agent_path: bool,
                                exa_api_key: str = ""):
    """cfg -> ({server_name: server_config}, list of researcher web tool names).

    Pure assembly without importing the SDK (an external server is just a
    dict). Returns a configuration only on the real agent path
    (agent_path = llm_client is None). Two independent, additive sources:
      * arxiv-mcp-server (stdio, free) -- controlled by researcher_web_enabled;
      * Exa hosted MCP (http, needs exa_api_key) -- mounted only when
        researcher_exa_enabled is set and the key is non-empty.
    Kept as a module-level function so it can be unit-tested without the SDK."""
    servers: dict = {}
    tools: list = []
    if not agent_path:
        return servers, tools
    if cfg.researcher_web_enabled:
        args = list(cfg.arxiv_mcp_args or [])
        if cfg.arxiv_storage_path:
            args = ["--storage-path", cfg.arxiv_storage_path] + args
        servers["arxiv"] = {"type": "stdio", "command": cfg.arxiv_mcp_command,
                            "args": args}
        tools += list(RESEARCHER_ARXIV_TOOLS)
    if cfg.researcher_exa_enabled and exa_api_key:
        sep = "&" if "?" in cfg.exa_mcp_url else "?"
        url = cfg.exa_mcp_url + (f"{sep}tools={cfg.exa_tools}" if cfg.exa_tools else "")
        servers["exa"] = {"type": "http", "url": url,
                          "headers": {"x-api-key": exa_api_key}}
        tools += list(RESEARCHER_EXA_TOOLS)
    return servers, tools


def build_role_mcp_server_config(*, worker_qec_server=None,
                                 analysis_qec_server=None,
                                 researcher_web_servers=None) -> dict[str, dict]:
    """Build the minimal per-role MCP server sets; a pure function so tool
    visibility can be audited offline.

    Both qec servers are named ``qec``, but the Worker variant only contains
    draft self-check tools and the analysis variant only contains targeted
    read/measurement tools for existing candidates. Web servers only ever go
    into the Researcher profile.
    """
    web = dict(researcher_web_servers or {})
    if "qec" in web:
        raise ValueError("researcher web MCP servers must not use reserved name 'qec'")
    worker = ({"qec": worker_qec_server}
              if worker_qec_server is not None else {})
    analysis = ({"qec": analysis_qec_server}
                if analysis_qec_server is not None else {})
    researcher = dict(web)
    researcher.update(analysis)
    return {
        "worker": worker,
        "curator": dict(analysis),
        "researcher": researcher,
        "none": {},
    }


class SearchRun:
    def __init__(self, cfg: SearchConfig, run_dir: str,
                 llm_client=None, resume: bool = False):
        self.cfg = cfg
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self._log_file = open(os.path.join(run_dir, "events.log"), "a",
                              encoding="utf-8")
        self._run_completion: dict = {
            "status": "running", "normal_completion": False,
        }

        with open(os.path.join(run_dir, "search_config.json"), "w",
                  encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=1)

        # ---- Deterministic components ----
        self.sandbox = Sandbox(timeout_s=cfg.sandbox_timeout_s,
                               mem_mb=cfg.sandbox_mem_mb,
                               group_order_cap=cfg.group_order_cap)
        self.family_registry = FamilyRegistry(run_dir)
        # A non-default auto_parent_weights (e.g. 6..10) is an explicit weight
        # domain that is written into every role's prompt; with the default
        # domain this is None and the prompts omit it.
        _dom = tuple(int(w) for w in (cfg.auto_parent_weights or ()))
        self.weight_domain = (_dom if _dom and _dom != GraphManager.WEIGHT_RECORD_WEIGHTS
                              else None)
        self.gm = GraphManager(
            run_dir=run_dir,
            credible_ratio=cfg.credible_d_sqrt_n_ratio,
            family_registry=self.family_registry,
            d_cap=cfg.score_d_cap,
            record_weights=tuple(cfg.auto_parent_weights or ()) or None)
        self.scheduler = Scheduler(
            self.gm, softmax_tau=cfg.softmax_tau,
            anneal=cfg.anneal, softmax_tau_start=cfg.softmax_tau_start,
            anneal_horizon=(cfg.anneal_horizon or cfg.max_candidates),
            validation_budget=cfg.validation_budget,
            idea_match_patience=cfg.idea_match_patience,
            auto_parent_weights=cfg.auto_parent_weights,
            auto_weight_floor_eps=cfg.auto_weight_floor_eps,
            auto_parent_cov_bonus=cfg.auto_parent_cov_bonus,
            auto_level_hot=cfg.auto_level_hot,
            auto_level_cold=cfg.auto_level_cold,
            sched_normalize_F=cfg.sched_normalize_F,
            succession_barren=cfg.succession_barren,
            succession_min_cf_ratio=cfg.succession_min_cf_ratio,
            rng_seed=cfg.rng_seed, run_dir=run_dir,
            mode=(cfg.simple_scheduler if cfg.experiment_mode == "simple"
                  else "adaptive"),
            weight_class_objective=cfg.weight_class_objective,
            auto_weight_quota=cfg.auto_weight_quota,
            kpush_enabled=cfg.kpush_enabled,
            kpush_max_share=cfg.kpush_max_share,
            kpush_potential_ratio=cfg.kpush_potential_ratio,
            kpush_level=cfg.kpush_level)
        self.repair = Repair(self.sandbox, t_min=cfg.t_min, t_max=cfg.t_max)

        eval_cfg = None
        if cfg.scoring_backend == "full":
            eval_cfg = load_eval_config(cfg.eval_config_path)
        # Single source of the overall-weight cap: max_overall_weight in
        # config.toml (authoritative; defined as max(max row weight, total
        # column weight of one qubit across Hx and Hz); overrides the spec
        # default; Repair/Evaluator/skills/Worker/MAP-Elites all use this value).
        if eval_cfg is not None:
            from bp_search import spec as spec_mod
            spec_mod.set_overall_weight_cap(eval_cfg.max_overall_weight)
            self.log(f"overall weight cap <- config.toml max_overall_weight = "
                     f"{eval_cfg.max_overall_weight or 'disabled'}")
        # Initial seed set (config.seeds_set; defaults to the "public" set).
        from bp_search import seeds as _seeds_mod
        _seeds_mod.set_seeds_set(cfg.seeds_set)
        self.log(f"seed set = {cfg.seeds_set or 'public'}")
        # Single source of the beyond-LP guard: require_beyond_lp in the search
        # config (overrides per-spec values).
        from bp_search import spec as _spec_mod
        _spec_mod.set_require_beyond_lp(cfg.require_beyond_lp)
        self.log(f"require_beyond_LP (global, overrides per-spec) = {cfg.require_beyond_lp}"
                 + ("" if cfg.require_beyond_lp else " (fully open: LP/abelian codes are evaluated too)"))
        # QDistEvol cfg for automatic escalation (10^5 iterations; still an upper
        # bound, neither verification nor exact). Used only inside ScorePool
        # subprocesses for rows exceeding the credibility threshold; not exposed
        # to the Researcher/Curator.
        escalation_cfg = None
        if eval_cfg is not None:
            import dataclasses
            escalation_cfg = dataclasses.replace(
                eval_cfg,
                cd_qdistevol_iters=cfg.escalation_qdistevol_iters,
                cd_qdistevol_gencount=cfg.escalation_qdistevol_gencount)
        settings = EvalSettings(
            n_window=tuple(cfg.n_window), t_min=cfg.t_min, t_max=cfg.t_max,
            K_rate=cfg.K_rate, scoring_backend=cfg.scoring_backend,
            structural_girth_node_cap=cfg.structural_girth_node_cap,
            escalate_incredible_distance=cfg.escalate_incredible_distance,
            verify_cfg=escalation_cfg,
            credible_ratio=cfg.credible_d_sqrt_n_ratio,
            d_cap=cfg.score_d_cap)
        archive = make_archive(eval_cfg=eval_cfg, settings=settings)
        # Full backend: a persistent scoring process pool so the K representative
        # codes of one node are scored in parallel (QDistEvol is GIL-holding
        # numba, so threads do not help). The cheap backend is too light to need
        # a pool. Creating the pool warms up the numba compilation once.
        self.score_pool = None
        if cfg.scoring_backend == "full" and cfg.score_parallelism > 1:
            from bp_search.score_pool import ScorePool
            self.score_pool = ScorePool(cfg.score_parallelism)
            self.log(f"scoring process pool: {self.score_pool.workers} workers "
                     f"({self.score_pool.start_method})")
        self.evaluator = Evaluator(
            settings, self.sandbox, eval_cfg=eval_cfg, archive=archive,
            matrices_dir=os.path.join(run_dir, "matrices"),
            score_pool=self.score_pool, family_registry=self.family_registry)

        # ---- In-session probe evaluator (free exploration by the worker) ----
        # Same Evaluator/credible_F/distance-escalation formulas as the real
        # evaluation, except archive=None (gamma has a stateful side effect:
        # draft fingerprints would pollute the dedup archive, so the final
        # submission could be judged gamma=0 against its own drafts) and no
        # matrices are stored. Shares the scoring process pool (queueing for the
        # pool gives natural back-pressure and keeps process isolation). Only
        # used by the worker to compare variants; submissions still go through
        # the real evaluation, so the trust boundary is unchanged. No call
        # quota: exploration is bounded mainly by the worker wall clock
        # (worker_wall_timeout_s), with turns/budget as a backstop.
        probe_evaluator = None
        if cfg.worker_probe_enabled:
            import dataclasses as _dc
            probe_evaluator = Evaluator(
                _dc.replace(settings, store_matrices=False),
                self.sandbox, eval_cfg=eval_cfg, archive=None,
                matrices_dir=None, score_pool=self.score_pool,
                family_registry=self.family_registry)

        # ---- Read-only candidate analysis / measurement tools (bp_search/agent_tools.py) ----
        # They only return existing-candidate context and deterministic
        # measurements, never a menu of "what to try"; measurements reuse
        # self.sandbox (each Sandbox.run uses its own temporary directory and
        # subprocess, so it is re-entrant and safe to share across threads).
        # Mounted only on the real agent path (no mock client injected) with
        # skills_enabled; with skills_enabled=false or a missing SDK the roles
        # run without tools.
        worker_qec_server = analysis_qec_server = None
        tool_groups = {}
        if cfg.skills_enabled and llm_client is None:
            try:
                from bp_search.agent_tools import build_qec_server, TOOL_GROUPS
                tool_groups = {k: list(v) for k, v in TOOL_GROUPS.items()}
                if probe_evaluator is None:      # in-session exploration disabled -> drop from whitelist
                    tool_groups["worker"] = [t for t in tool_groups["worker"]
                                             if not t.endswith("probe_score")]
                worker_qec_server = build_qec_server(
                    self.gm, self.sandbox, eval_cfg,
                    probe_evaluator=probe_evaluator,
                    enabled_tools=tool_groups.get("worker") or [],
                    dedup_archive=self.evaluator.archive,
                    dedup_lock=self.evaluator._archive_lock,
                    weight_objective=cfg.weight_class_objective)
                analysis_tools = set(tool_groups.get("researcher") or [])
                analysis_tools.update(tool_groups.get("curator") or [])
                analysis_qec_server = build_qec_server(
                    self.gm, self.sandbox, eval_cfg,
                    probe_evaluator=probe_evaluator,
                    enabled_tools=analysis_tools)
            except Exception as e:                  # noqa: BLE001 (e.g. SDK missing)
                worker_qec_server = analysis_qec_server = None
                tool_groups = {}
                self.log(f"measurement skills disabled: {type(e).__name__}: {e}")

        # ---- Online literature tools (off-the-shelf external MCP servers; researcher only) ----
        # The researcher is the only role with literature MCP servers. With
        # agent_builtin_tools=false the curator/worker are fully offline; with
        # agent_builtin_tools=true the roles in agent_builtin_roles also get
        # built-in tools, which include WebSearch/WebFetch only when
        # agent_builtin_web=true.
        # arxiv-mcp-server (stdio, free) + Exa hosted MCP
        # (http, needs the EXA_API_KEY environment variable; includes the Exa
        # Agent deep-research tool).
        # Not mounted on the non-agent path, when the respective switch is off,
        # or when the Exa key is missing.
        exa_api_key = os.environ.get("EXA_API_KEY", "")
        web_servers, researcher_web_tools = build_researcher_web_config(
            cfg, agent_path=llm_client is None, exa_api_key=exa_api_key)
        if cfg.researcher_exa_enabled and llm_client is None and not exa_api_key:
            self.log("[warn] researcher_exa_enabled=true but EXA_API_KEY is not set: "
                     "Exa literature tools not mounted (arxiv still active)")

        # ---- LLM components ----
        llm_log = os.path.join(run_dir, "llm_calls.jsonl")
        # The only backend is claude_agent (a real tool-using agent). The
        # researcher/curator read/measure graph candidates by node_id; the worker
        # self-checks drafts with check_build (allowed_tools is a per-role whitelist).
        self.llm = llm_client or make_client(
            cfg.llm_provider, log_path=llm_log, full_log=cfg.llm_log_full,
            max_attempts=cfg.agent_max_attempts,
            retry_backoff_s=cfg.agent_retry_backoff_s,
            ratelimit_backoff_s=cfg.agent_ratelimit_backoff_s,
            wall_timeout_s=cfg.agent_wall_timeout_s,
            transcript=cfg.llm_transcript,
            builtin_tools=cfg.agent_builtin_tools,
            builtin_roles=cfg.agent_builtin_roles,
            builtin_web=cfg.agent_builtin_web)
        if cfg.agent_builtin_tools and llm_client is None:
            roles = "/".join(cfg.agent_builtin_roles) or "all roles"
            web = "/WebSearch/WebFetch" if cfg.agent_builtin_web else " (offline: no web tools, Bash without network)"
            self.log(f"built-in tools enabled for {roles} (agent_builtin_tools=true): "
                     f"Bash/Read/Write/Edit/Glob/Grep/NotebookEdit{web}; "
                     "cwd=<run_dir>/agent_workspace/<call_id>/")
        # Researcher whitelist = offline measurement tools + online literature
        # tools (at the MCP level the curator/worker never get literature MCP
        # tools; for built-in WebSearch/WebFetch see above).
        researcher_tools = list(tool_groups.get("researcher") or []) + researcher_web_tools
        role_mcp_servers = build_role_mcp_server_config(
            worker_qec_server=worker_qec_server,
            analysis_qec_server=analysis_qec_server,
            researcher_web_servers=web_servers)
        if hasattr(self.llm, "set_role_mcp_servers"):
            self.llm.set_role_mcp_servers(role_mcp_servers)
            self.log(f"MCP tools isolated per role: worker={tool_groups.get('worker')}, "
                     f"curator={tool_groups.get('curator')}, "
                     f"researcher={researcher_tools}, settle=[]")
        worker_tools = tool_groups.get("worker") or []
        # Whether probing is actually available is decided by the whitelist (with
        # skills off or the SDK missing the tool is not mounted, so the prompt
        # must not describe the exploration protocol); the worker-specific wall
        # clock is only relaxed when exploration is enabled.
        probe_active = any(t.endswith("probe_score") for t in worker_tools)
        self.worker = Worker(self.llm, cfg.worker_model,
                             allowed_tools=worker_tools,
                             max_turns=cfg.worker_max_turns,
                             max_budget_usd=cfg.worker_max_budget_usd,
                             effort=cfg.worker_effort,
                             probe_enabled=probe_active,
                             credible_ratio=cfg.credible_d_sqrt_n_ratio,
                             d_cap=cfg.score_d_cap,
                             weight_domain=self.weight_domain,
                             wall_timeout_s=(cfg.worker_wall_timeout_s
                                             if cfg.worker_wall_timeout_s > 0
                                             else None),
                             weight_class_objective=cfg.weight_class_objective)
        self.curator = Curator(self.llm, cfg.curator_model,
                               max_ideas_synthesize=cfg.council_keep,
                               max_verifications=cfg.qdist_verification_requests_per_curator,
                               allowed_tools=tool_groups.get("curator"),
                               max_turns=cfg.curator_max_turns,
                               max_budget_usd=cfg.curator_max_budget_usd,
                               effort=cfg.curator_effort,
                               weight_class_objective=cfg.weight_class_objective,
                               d_cap=cfg.score_d_cap,
                               weight_domain=self.weight_domain)
        self.council = ResearcherCouncil(
            self.llm, cfg.researcher_model,
            max_ideas_total=cfg.council_max_ideas,
            parallel=cfg.council_parallel,
            allowed_tools=researcher_tools,
            max_turns=cfg.researcher_max_turns,
            max_budget_usd=cfg.researcher_max_budget_usd,
            effort=cfg.researcher_effort,
            weight_class_objective=cfg.weight_class_objective,
            d_cap=cfg.score_d_cap,
            weight_domain=self.weight_domain)

        # ---- Trigger counters ----
        self._last_curator_at = 0
        self._last_council_at = 0
        self._best_at_last_council = 0.0   # feeds progress.best_F.prev of the council digest
        self._best_at_last_curator = 0.0   # feeds progress.best_F.prev of the curator digest
        self._consecutive_failures = 0        # feeds the council stall trigger (no progress; includes rejections/F=0)
        self._consecutive_rate_limited = 0    # feeds the circuit breaker (consecutive rate-limit failures only; reset by any agent success)
        self._council_ratelimit_pending = False  # last council failed entirely due to rate limits -> relaunch once the API recovers
        self._council_fail_streak = 0     # consecutive whole-council non-rate-limit failures (quorum/exception); relaunch while <= cap
        # Asynchronous council: the expert stage runs in a background thread and
        # its results come back through a queue to the main thread (one council at a time).
        self._council_results: queue_mod.SimpleQueue = queue_mod.SimpleQueue()
        self._council_thread: threading.Thread | None = None
        self._idle_councils = 0           # consecutive councils launched because no task was dispatchable; reset on dispatch

        if resume:
            n = self.gm.load()
            self._restore_exact_dedup_archive()
            self.scheduler.load()
            # GraphManager.load has already normalised nodes by final spec /
            # champion_t; every Scheduler score snapshot must be rebuilt from the
            # current credible_F rather than reusing stale family/K/LP/F values.
            self.scheduler.rebuild_score_stats()
            self._last_curator_at = self.gm.evaluated_count
            self._last_council_at = self.gm.evaluated_count
            self._best_at_last_council = self.gm.best_F
            self._best_at_last_curator = self.gm.best_F
            self.log(f"resume: restored {n} nodes, best_F={self.gm.best_F:.4f}")
        elif cfg.seed_lessons_path:        # fresh run: inject seed lessons (priors); not re-injected on resume
            self._load_seed_lessons(cfg.seed_lessons_path)

        # ---- Million-iteration QDistEvol verification requested by the Curator (separate from ordinary Workers) ----
        self._verification_path = os.path.join(run_dir, "qdist_verification_requests.json")
        self._verification_decisions_path = os.path.join(
            run_dir, "qdist_verification_decisions.jsonl")
        self._verification_requests: dict[str, VerificationRequest] = {}
        self._verification_queue: queue_mod.SimpleQueue | None = None
        self._verification_results: queue_mod.SimpleQueue | None = None
        self._verification_lock = threading.RLock()
        self._verification_threads: list[threading.Thread] = []
        self._verification_stop = threading.Event()
        self._verification_infra_strikes = 0     # consecutive instant infrastructure failures (across requests)
        self._verification_channel_down = False  # channel breaker: pause consumption, warn, keep queued requests for resume
        if cfg.qdist_verification_enabled and cfg.scoring_backend == "full":
            # Startup self-check: the CLI script must be present, so that
            # infrastructure problems fail loudly at startup / first failure
            # instead of being retried quietly.
            if not qdist_cli_path().exists():
                self._verification_channel_down = True
                self.log(f"[warn] QDist verification CLI missing: {qdist_cli_path()}; "
                         "channel breaker tripped; a formal one-shot run will be invalid")
            self._verification_queue = queue_mod.SimpleQueue()
            self._verification_results = queue_mod.SimpleQueue()
            self._load_verification_requests()
            parallel_requests = max(
                1, int(cfg.qdist_verification_parallel_requests))
            for i in range(parallel_requests):
                thread = threading.Thread(
                    target=self._verification_worker, daemon=True,
                    name=f"bp-qdist-verify-{i + 1}")
                thread.start()
                self._verification_threads.append(thread)
            self.log("QDistEvol top-budget verification enabled: "
                      f"{cfg.qdist_verification_iter_count} iter/job, "
                      f"components={list(cfg.qdist_verification_components)}, "
                      f"seeds={list(cfg.qdist_verification_seeds)}, "
                      f"{parallel_requests} requests × "
                      f"{cfg.qdist_verification_max_workers} workers; "
                      f"ordinary ScorePool={cfg.score_parallelism}, "
                      f"heavy cap={cfg.score_parallelism + parallel_requests * cfg.qdist_verification_max_workers}")

    def _restore_exact_dedup_archive(self) -> None:
        """Rebuild the BLISS archive from persisted scored matrices on resume."""
        archive = getattr(self.evaluator, "archive", None)
        if archive is None or not hasattr(archive, "classify_and_add"):
            return
        matrices_dir = os.path.join(self.run_dir, "matrices")
        loaded = missing = duplicates = 0
        for node_id in self.gm.eval_order:
            node = self.gm.nodes.get(node_id)
            if node is None or node.evaluation is None:
                continue
            for row in node.evaluation.per_t:
                if not row.get("scored"):
                    continue
                # Rows whose matrices were already missing at scoring time
                # (score_status=matrices_missing) never entered the archive, so
                # skip them on replay too -- they must not make the resume look
                # like an incomplete archive.
                if row.get("score_status") == "matrices_missing":
                    continue
                t = int(row.get("t") or 0)
                artifact = locate_matrix_artifact(matrices_dir, node_id, t)
                if artifact is None:
                    missing += 1
                    continue
                try:
                    Hx, Hz = load_matrices(str(artifact))
                except (OSError, ValueError, KeyError):
                    missing += 1
                    continue
                # BLISS/canonicalization failures are fatal: silently resuming
                # with an incomplete exact archive would violate the dedup
                # guarantee and could admit old duplicates as new candidates.
                result = archive.classify_and_add(
                    Hx, Hz, name=f"{node_id}_t{t}")
                loaded += 1
                duplicates += int(not result["is_new"])
        self.log(
            f"resume: restored {loaded} BLISS exact-dedup archive entries "
            f"(unique={len(archive)}, duplicates={duplicates}, missing={missing})")
        if missing:
            raise RuntimeError(
                "cannot resume with exact BLISS dedup: "
                f"{missing} scored matrix artifact(s) are missing or unreadable")

    def _load_seed_lessons(self, path: str) -> None:
        """Load seed lessons from JSON ([{statement, status, tags}, ...]) and
        inject them into the graph. They are in memory immediately, so the first
        digest already carries the confirmed priors that shape proposals.
        Relative paths are resolved against the repository root. A load failure
        is a fatal protocol error in a formal one-shot run; informal searches
        only warn."""
        from bp_search.run_manifest import resolve_seed_lessons_path

        resolved = resolve_seed_lessons_path(path)
        try:
            with open(resolved, encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, list) or not all(isinstance(d, dict) for d in raw):
                raise ValueError("seed lessons must be a JSON list of objects")
            lessons = [Lesson.from_dict(d) for d in raw if isinstance(d, dict)]
        except (OSError, ValueError) as e:
            message = f"seed lessons {resolved} failed to load ({e})"
            if getattr(getattr(self, "cfg", None), "formal_one_shot", False):
                raise RuntimeError(message) from e
            self.log(f"[warn] {message}; skipped")
            return
        # Hand-written seeds have no node evidence, so a prior pseudo-evidence
        # term supplies their confidence: confirmed/anti get PRIOR_SEED_HELD
        # (-> conf 0.90, injected as usual), hypothesis gets 0 (-> 0.50, shapes
        # the Curator only and is not injected into workers). Real
        # counterexamples can still erode a confirmed seed. The positive tier is
        # derived from the confidence including the prior.
        for l in lessons:
            declared = l.status                # declared status stored by from_dict
            l.prior = PRIOR_SEED_HELD if declared in ("confirmed", "anti") else 0.0
            if declared != "anti":
                l.status = positive_tier(l.confidence)
        if lessons:
            self.gm.write_lessons(lessons)
            n_conf = sum(1 for l in lessons if l.status == "confirmed")
            self.log(f"injected {len(lessons)} seed lessons (confirmed={n_conf}) from {resolved}")

    # ------------------------------------------------------------------ #
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        try:                               # a GBK console on Windows raises UnicodeEncodeError
            print(line, flush=True)        # on non-GBK characters from LLM output (arrows,
        except UnicodeEncodeError:         # math symbols, emoji); fall back -- logging never stops the search
            enc = sys.stdout.encoding or "utf-8"
            print(line.encode(enc, "replace").decode(enc, "replace"), flush=True)
        self._log_file.write(line + "\n")  # the file is always UTF-8 and keeps the real characters for debugging
        self._log_file.flush()

    # ------------------------------------------------------------------ #
    # Seeding (once at t=0; same pipeline as ordinary candidates)          #
    # ------------------------------------------------------------------ #
    def seed(self) -> None:
        if any(n.task_kind == "seed" for n in self.gm.nodes.values()):
            return                     # seeds already present on resume
        for family in initial_families():
            validation = self.repair.validate_family(family)
            if not validation.passed:
                raise RuntimeError(
                    f"initial family {family.canonical_name!r} is invalid: "
                    f"{validation.notes[:2]}")
            family.validation = {
                "passed": True,
                "probes": validation.probes,
                "notes": validation.notes,
            }
            self.family_registry.register(family)
        for node in initial_seeds(self.cfg.n_window):
            self.log(f"seed: {node.id}")
            if node.build_components_src:
                family = self.family_registry.require(node.family_id)
                repair = self.repair.check(
                    node.spec, family_src=family.build_group_src,
                    components_src=node.build_components_src)
            else:
                repair = self.repair.check(
                    node.spec, node.generate_src, allow_fixed_matrix=True)
            node.spec = repair.spec
            node.repair_notes += repair.notes
            info = repair.probes[0] if repair.probes else None
            if not repair.passed:
                self.log(f"seed {node.id} rejected by Repair: "
                         f"{repair.failure_reason} {repair.notes[:2]}")
                self.gm.write_rejected(node, repair.failure_reason or
                                       "repair_reject", repair.notes, info)
                continue
            # t values carrying historical distance evidence are forced into the
            # scored set; otherwise the write-back would find no scored row.
            carried_ts = seed_must_score_ts(node.id)
            node.evaluation = self.evaluator.run(
                node, repair_probes=repair.probes,
                valid_t_hint=repair.valid_t_hint,
                must_score_ts=carried_ts)
            self.gm.write_evaluated(node, inspect_info=info)
            if (node.family_id and node.evaluation
                    and not node.evaluation.failure_reason):
                self.family_registry.mark_active(node.family_id)
            self._verify_seed_distance_hashes(node)
            for t, d in seed_proven_distances(node.id).items():
                if self.gm.apply_verified_distance(
                        node.id, t, d, provenance="seed_inherited"):
                    self.log(f"seed {node.id}: applied proven distance t={t}, d={d}")
                else:
                    self._warn_seed_distance_not_applied(node, t, d, "proven")
            for t, record in seed_verified_upper_bounds(node.id).items():
                source = str(record.get("source") or "qdistevol_upper_1m")
                if self.gm.apply_distance_upper_bound(
                        node.id, t, record.get("d"), source,
                        record.get("verification") or {},
                        provenance="seed_inherited"):
                    self.log(
                        f"seed {node.id}: applied historical QDist upper bound "
                        f"t={t}, d<={record.get('d')} ({source})")
                else:
                    self._warn_seed_distance_not_applied(
                        node, t, record.get("d"), source)
            self.scheduler.backprop(node)
            self.log(f"seed {node.id}: F={node.F:.5f} "
                     f"(reason={node.evaluation.failure_reason})")

    def _verify_seed_distance_hashes(self, node: Node) -> None:
        """Fail the fresh run if inherited distance evidence targets another matrix."""
        expected = seed_distance_matrix_hashes(node.id)
        if not expected:
            return
        matrices_dir = os.path.join(self.run_dir, "matrices")
        for t, expected_hash in expected.items():
            artifact = locate_matrix_artifact(matrices_dir, node.id, t)
            if artifact is None:
                raise RuntimeError(
                    f"seed {node.id}: missing matrix artifact for carried "
                    f"distance evidence at t={t}"
                )
            actual_hash = matrix_hash(artifact)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"seed {node.id}: matrix hash mismatch for carried "
                    f"distance evidence at t={t}: expected {expected_hash}, "
                    f"got {actual_hash}"
                )

    def _warn_seed_distance_not_applied(self, node: Node, t, d, kind) -> None:
        """When a seed's carried historical distance was not written back,
        distinguish benign from lost evidence. An equal or looser historical
        value rejected by the monotonicity rule is normal and stays silent; a
        missing scored row (t not sampled / not a representative, evaluation
        failed) means the evidence was lost and must be reported."""
        ev = node.evaluation
        row = next((p for p in (ev.per_t if ev else [])
                    if p.get("t") == int(t) and p.get("scored")), None)
        if row is None:
            self.log(f"[warn] seed {node.id}: carried {kind} distance d={d} "
                     f"at t={t} has no scored row — evidence NOT anchored")
        elif row.get("G_gain") is None or row.get("k_over_n") is None:
            # The write-back entry points (apply_verified_distance /
            # apply_distance_upper_bound) reject rows whose G_gain/k_over_n is
            # None (S cannot be recomputed). Such rows are scored but failed
            # scoring (error/skipped_gamma0/matrices_missing) and have
            # d_probe=None, so neither of the other branches fires; without
            # this branch inherited evidence for audited anchors would vanish
            # silently at startup. Warn loudly.
            self.log(f"[warn] seed {node.id}: carried {kind} distance d={d} "
                     f"at t={t} hit an unscoreable anchor row "
                     f"(score_status={row.get('score_status')!r}) — "
                     f"evidence NOT applied")
        elif (d is not None and row.get("d_probe") is not None
                and int(d) < int(row["d_probe"])):
            self.log(f"[warn] seed {node.id}: carried {kind} distance d={d} "
                     f"at t={t} rejected though current d_probe="
                     f"{row['d_probe']} is looser")

    def _worker_feedback(self, task: TaskUnit):
        """Prepare positive/negative feedback for one worker task from the
        current GM state (main thread):
        confirmed positive lessons + anti lessons + failed siblings of the same
        parents ([AVOID])
        + cross-niche exemplars ([EXEMPLARS], implicit crossover, so the worker
        is not purely parent-local)
        + the lineage success trail ([LINEAGE], the axes along which F climbed).
        Collected on the main thread so worker threads never iterate GM
        collections while they are being written (lock-free design).

        The injection threshold uses confidence (the source of truth) rather
        than the status label: evidence is written only by the Curator
        (backprop does not append mechanically; see step 3 of
        scheduler.backprop), so status and confidence should agree, but reading
        confidence directly stays robust to any future evidence-writing path.
        confidence >= CONF_LEANING selects positive lessons (confirmed +
        leaning); status only separates the positive and anti polarities.
        Positive lessons are sorted by decreasing confidence."""
        superseded = self.gm.superseded_lesson_ids()
        confirmed = sorted(
            (l for l in self.gm.lessons.values()
             if l.id not in superseded and l.status != "anti"
             and l.confidence >= CONF_LEANING
             and (l.prior > 0 or l.claim_validation.get("valid", True))),
            key=lambda l: l.confidence, reverse=True)
        anti = [l for l in self.gm.lessons.values()
                if l.id not in superseded and l.status == "anti"
                and l.confidence >= CONF_LEANING
                and (l.prior > 0 or l.claim_validation.get("valid", True))]
        siblings = self.gm.failed_siblings(task.parents, task.level)
        parent_family = None
        if task.parents:
            parent_family = next((t for t in task.parents[0].tags
                                  if t.startswith("family:")), None)
        # Under the weight-class objective, exemplars are restricted to champion
        # weight <= the parent's, so that exemplars do not pull children towards
        # heavier weight classes.
        max_weight = (self.gm.champion_weight(task.parents[0])
                      if task.parents and getattr(self.cfg, "weight_class_objective", False)
                      else None)
        exemplars = self.gm.sample_exemplars(
            self.scheduler.rng, k=self.cfg.worker_exemplars_k,
            exclude_ids={p.id for p in task.parents},
            parent_family=parent_family, max_weight=max_weight)
        lineage = (self.gm.lineage_trail(task.parents[0],
                                         depth=self.cfg.worker_lineage_depth)
                   if task.parents and self.cfg.worker_lineage_depth > 0 else [])
        # The family registry is the only source of truth for L4 families; give
        # the Worker the full id/H(t)/domain instead of inferring names from
        # node free text.
        registry = getattr(self, "family_registry", None)
        family_registry = (
            registry.summaries(self._family_node_counts())
            if registry is not None else [])
        # The normal agent path uses a lightweight full catalogue plus
        # get_family to fetch source on demand. If tools are off or the backend
        # does not support tools, inline every builder so the Worker can still
        # reuse any non-parent family exactly, rather than guessing the
        # G.index representation from display metadata.
        worker_tools = list(
            getattr(getattr(self, "worker", None), "allowed_tools", []) or [])
        family_lookup_available = any(
            str(tool).endswith("__get_family") for tool in worker_tools)
        if registry is not None and not family_lookup_available:
            for summary in family_registry:
                family = registry.get(summary.get("family_id"))
                if family is not None:
                    summary["build_group_src"] = family.build_group_src
        parent_family_detail = None
        if (registry is not None and task.parents
                and task.parents[0].family_id):
            family = registry.get(task.parents[0].family_id)
            if family is not None:
                parent_family_detail = family.to_dict()
        return (confirmed, anti, siblings, exemplars, lineage,
                family_registry, parent_family_detail)

    def _weight_view(self, task: TaskUnit) -> dict | None:
        """Data for [WEIGHT_RECORDS] (collected on the main thread): per-class
        records plus the primary parent's class. None when the flag is off."""
        if not getattr(self.cfg, "weight_class_objective", False):
            return None
        view = {"rows": self.gm.weight_record_table()["rows"]}
        if task.parents:
            view["parent_weight"] = self.gm.champion_weight(task.parents[0])
            view["parent_credible_F"] = self.gm.credible_F(task.parents[0])
            prow = Scheduler.champion_row(task.parents[0])
            if prow:
                view["parent_row"] = {key: prow.get(key)
                                      for key in ("n", "k", "d_probe", "d_source")}
        if self.gm.weight_domain_active:
            view["domain_min"] = min(self.gm.record_weights)
        if self.gm.d_cap > 0:           # the k-target table (k/n needed per class to beat the record) only applies with a distance cap
            view["d_cap"] = self.gm.d_cap
            view["credible_ratio"] = self.gm.credible_ratio
        return view

    def _family_node_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for node in self.gm.nodes.values():
            if node.family_id:
                counts[node.family_id] = counts.get(node.family_id, 0) + 1
        return counts

    # ------------------------------------------------------------------ #
    # Full pipeline in a worker thread (never touches GM/Scheduler state;  #
    # positive/negative feedback is prepared by the main thread)          #
    # ------------------------------------------------------------------ #
    def _job(self, task: TaskUnit, confirmed, anti, siblings,
             exemplars, lineage, family_registry=None,
             parent_family_detail=None, weight_view=None) -> JobResult:
        try:
            extra = {"weight_view": weight_view} if weight_view is not None else {}
            out = self.worker.generate(task, confirmed, anti, siblings,
                                       exemplars, lineage,
                                       family_registry=family_registry,
                                       parent_family_detail=parent_family_detail,
                                       **extra)
        except LLMError as e:
            return JobResult(task, None, None, None, None,
                             error=f"worker: {e}",
                             rate_limited=isinstance(e, RateLimitError),
                             call_id=getattr(self.llm, "last_call_id", None))
        except Exception:
            return JobResult(task, None, None, None, None,
                             error="worker: " + traceback.format_exc(limit=4),
                             call_id=getattr(self.llm, "last_call_id", None))

        node = None
        try:
            pending_family = None
            family_src = None
            components_src = out.build_components_src
            family_id = ""
            family_created = False
            spec = dict(out.spec)
            family_notes: list[str] = []

            if out.family_action:
                action_kind = out.family_action["kind"]
                if action_kind == "reuse":
                    family = self.family_registry.require(
                        str(out.family_action["family_id"]))
                    family_id = family.family_id
                    family_src = family.build_group_src
                else:
                    family = family_from_draft(
                        out.family_action["draft"],
                        call_id=out.call_id, idea_id=task.idea_id)
                    exact_existing = self.family_registry.get(family.family_id)
                    if exact_existing is not None:
                        family = exact_existing
                        family_id = family.family_id
                        family_src = family.build_group_src
                        family_notes.append(
                            "create request exactly matched an existing "
                            f"builder; reused {family.family_id}")
                    else:
                        existing_name = self.family_registry.find_by_name(
                            family.canonical_name)
                        if (existing_name is not None
                                and existing_name.builder_digest
                                != family.builder_digest):
                            repair = RepairResult(
                                passed=False,
                                failure_reason="family_name_conflict",
                                notes=[
                                    f"family name {family.canonical_name!r} "
                                    f"already belongs to "
                                    f"{existing_name.family_id}"
                                ],
                                spec=spec)
                            node = Node(
                                parent_ids=[p.id for p in task.parents],
                                requested_level=task.level,
                                mutation_level=task.level,
                                task_kind=task.kind, idea_id=task.idea_id,
                                family_id=family.family_id,
                                family_created=True,
                                spec=spec,
                                build_components_src=components_src,
                                llm_call_id=out.call_id)
                            return JobResult(
                                task, node, repair, None, None)
                        validation = self.repair.validate_family(family)
                        family.validation = {
                            "passed": validation.passed,
                            "probes": validation.probes,
                            "notes": validation.notes,
                        }
                        if not validation.passed:
                            repair = RepairResult(
                                passed=False,
                                failure_reason="invalid_family_builder",
                                notes=validation.notes, spec=spec)
                            node = Node(
                                parent_ids=[p.id for p in task.parents],
                                requested_level=task.level,
                                mutation_level=task.level,
                                task_kind=task.kind, idea_id=task.idea_id,
                                family_id=family.family_id,
                                family_created=True,
                                spec=spec,
                                build_components_src=components_src,
                                llm_call_id=out.call_id)
                            return JobResult(
                                task, node, repair, None, None)
                        pending_family = family
                        family_id = family.family_id
                        family_src = family.build_group_src
                        family_created = True

                # Human-readable mirror only; Worker prose never controls identity.
                if spec.get("group_family") not in (None, family.display_name):
                    family_notes.append(
                        "spec.group_family ignored and overwritten from family registry")
                spec["group_family"] = family.display_name

            node = Node(
                parent_ids=[p.id for p in task.parents],
                requested_level=task.level,
                mutation_level=task.level,
                task_kind=task.kind,
                idea_id=task.idea_id,
                # Idea tags are still shown to the Worker in full; the Node keeps
                # only research-semantic tags (folding/literature, ...).
                # family/K/LP/shape/stab must be derived from the final spec +
                # champion inspection.
                tags=keep_semantic_tags(task.idea.tags if task.idea else []),
                family_id=family_id,
                family_created=family_created,
                spec=spec,
                build_components_src=components_src,
                generate_src=out.generate_src,
                llm_call_id=out.call_id)
            # Exploration notes are a first-class field (passed down the
            # lineage, included in digests, summarised by the Curator).
            # Truncated to avoid bloat; not stored in repair_notes (older data
            # with a "worker: " prefix is handled by a fallback on the read side).
            node.worker_notes = (out.notes or "").strip()[:500]
            node.repair_notes += family_notes

            dup_of = self.gm.has_duplicate_spec(
                node.spec, node.family_id)  # read-only, acceptable without a lock
            if dup_of:
                repair = RepairResult(
                    passed=False, failure_reason="repair_reject",
                    notes=[f"spec is an exact duplicate of {dup_of}"], spec=node.spec)
                return JobResult(
                    task, node, repair, None, None, family=pending_family)
            if node.build_components_src:
                repair = self.repair.check(
                    node.spec, family_src=family_src,
                    components_src=node.build_components_src)
            else:
                repair = self.repair.check(node.spec, node.generate_src)
            node.spec = repair.spec
            node.repair_notes += repair.notes
            info = repair.probes[0] if repair.probes else None
            if not repair.passed:
                return JobResult(
                    task, node, repair, None, info, family=pending_family)
            if pending_family is not None:
                evaluation = self.evaluator.run(
                    node, repair_probes=repair.probes,
                    valid_t_hint=repair.valid_t_hint,
                    family_src=pending_family.build_group_src,
                    components_src=node.build_components_src)
            else:
                evaluation = self.evaluator.run(
                    node, repair_probes=repair.probes,
                    valid_t_hint=repair.valid_t_hint)
            return JobResult(
                task, node, repair, evaluation, info, family=pending_family)
        except FamilyRegistryError as exc:
            return JobResult(
                task, node, None, None, None,
                error=f"family: {exc}")
        except Exception:
            return JobResult(task, node, None, None, None,
                             error="pipeline: " + traceback.format_exc(limit=4))

    # ------------------------------------------------------------------ #
    # Write-back (main thread)                                            #
    # ------------------------------------------------------------------ #
    def _collect(self, result: JobResult) -> None:
        task = result.task
        if result.error or result.node is None:
            self.log(f"task failed ({task.kind}/{task.level}): "
                     f"{(result.error or '')[:300]} [full text in failures.jsonl]")
            self._persist_failure(result)
            if result.rate_limited:
                # Rate limit / gateway 5xx: the task never ran. Undo the
                # dispatch bookkeeping (parent N, weight-class/kpush counters),
                # do not charge the idea a match_miss and do not count a
                # "consecutive failure" (otherwise, while the API is down, the
                # stall council would inevitably be launched into the outage
                # and fail entirely); only feed the circuit breaker.
                self.scheduler.undo_dispatch(task)
                self._consecutive_rate_limited += 1
                if task.idea is not None:
                    task.idea.status = "queued"
                    self.scheduler.enqueue([task.idea])
                return
            if task.idea is not None:      # put the idea back in the queue (match_misses eventually drops it)
                task.idea.match_misses += 1
                if task.idea.match_misses > self.scheduler.idea_match_patience:
                    # An idea that matches a parent (or is greenfield) never
                    # reaches the drop branch in select, so drop it here;
                    # otherwise an idea the worker always fails on would be
                    # re-dispatched forever.
                    task.idea.status = "dropped"
                    task.idea.drop_reason = (
                        f"worker failed {task.idea.match_misses} times")
                else:
                    task.idea.status = "queued"
                self.scheduler.enqueue([task.idea])   # dropped ideas are only recorded, not queued
            self._consecutive_failures += 1
            return

        node = result.node
        if result.family is not None:
            try:
                registered, created = self.family_registry.register(result.family)
            except FamilyRegistryError as exc:
                notes = [str(exc)]
                self.gm.write_rejected(
                    node, "family_name_conflict", notes, result.inspect_info)
                self.scheduler.backprop(node)
                self._consecutive_failures += 1
                self.log(f"rejected {node.id}: {exc}")
                return
            # Exact builder duplicates converge on the already registered
            # canonical record; names/descriptions remain registry-owned.
            node.family_id = registered.family_id
            node.family_created = bool(created)
            node.spec["group_family"] = registered.display_name

        if result.evaluation is None:      # rejected by Repair
            reason = (result.repair.failure_reason
                      if result.repair else "repair_reject")
            notes = result.repair.notes if result.repair else []
            self.gm.write_rejected(node, reason, notes, result.inspect_info)
            self.scheduler.backprop(node)
            self._consecutive_failures += 1
            self._consecutive_rate_limited = 0   # the agent produced output (only Repair rejected it) -> API healthy
            self.log(f"rejected {node.id} ({task.kind}/{task.level}): {reason}")
            return

        node.evaluation = result.evaluation
        self.gm.write_evaluated(node, inspect_info=result.inspect_info)
        if (node.family_id and node.evaluation
                and not node.evaluation.failure_reason):
            self.family_registry.mark_active(node.family_id)
        self.scheduler.backprop(node)
        self._consecutive_rate_limited = 0       # successful evaluation -> API healthy, reset the breaker count
        if node.F > 0:
            self._consecutive_failures = 0
        else:
            self._consecutive_failures += 1
        self.log(f"evaluated {node.id} ({task.kind}/{task.level}) "
                 f"F={node.F:.5f} reason={node.evaluation.failure_reason} "
                 f"best={self.gm.best_F:.5f}")

    def _persist_failure(self, result: JobResult) -> None:
        """Record the full context of a worker/pipeline failure that produced no
        evaluable node. Written to a separate failures.jsonl, not nodes.jsonl:
        it does not count towards evaluated_count or deduplication and only
        preserves spec/source/error for debugging."""
        task = result.task
        node = result.node
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "task_id": task.id,
            "call_id": (result.call_id or (node.llm_call_id if node else None)),
            "kind": task.kind, "level": task.level,
            "parent_ids": [p.id for p in task.parents],
            "idea": ({"id": task.idea.id, "title": task.idea.title}
                     if task.idea else None),
            "error": result.error,
            "spec": node.spec if node else None,
            "family_id": node.family_id if node else None,
            "family_draft": (result.family.to_dict()
                             if result.family else None),
            "build_components_src": (
                node.build_components_src if node else None),
            "generate_src": node.generate_src if node else None,
        }
        try:
            with open(os.path.join(self.run_dir, "failures.jsonl"), "a",
                      encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception:                  # logging never interrupts the search
            pass

    # ------------------------------------------------------------------ #
    # Slow loop                                                          #
    # ------------------------------------------------------------------ #
    def _maybe_slow_loops(self) -> None:
        # First drain background QDist verification results; the write-back
        # rebuilds the archive so this slow-loop tick uses the latest upper bounds.
        self._drain_verification_results()
        self._retry_due_verification_failures()
        # Expert packages from a background council are also consumed on the
        # main thread (synthesize + all state write-back).
        self._drain_council_results()
        count = self.gm.evaluated_count

        if count - self._last_curator_at >= self.cfg.curator_every:
            since = self._last_curator_at      # evaluated_count at the previous summary
            self._last_curator_at = count
            if self.cfg.experiment_mode == "simple":
                self._run_simple_verification_checkpoint()
            else:
                self._run_curator(since)

        if self.cfg.experiment_mode == "simple":
            if self.run_dir:
                self._write_summary()
            return

        council_busy = (self._council_thread is not None
                        and self._council_thread.is_alive())
        stalled = self._consecutive_failures >= self.cfg.council_stall
        if council_busy:
            pass                    # one council at a time: no new one until the in-flight expert stage lands
        elif (count - self._last_council_at >= self.cfg.council_every
                or (stalled and count > self._last_council_at)):
            why = ("periodic" if count - self._last_council_at
                   >= self.cfg.council_every else "stall")
            since = self._last_council_at      # evaluated_count at the previous council
            self._last_council_at = count
            self._consecutive_failures = 0
            self._launch_council(why, since)
        elif (self._council_ratelimit_pending
                and self._consecutive_rate_limited == 0
                and count > self._last_council_at
                and self._load_pending_council() is None):
            # Rate-limit relaunch: the previous council died entirely of rate
            # limiting (not even an expert package was obtained). Once the API
            # has recovered (breaker count reset) and at least one candidate has
            # been processed (a worker success = genuine recovery), relaunch
            # immediately instead of waiting for the next period (otherwise
            # stall councils can all be swallowed by rate limits, leaving long
            # stretches of the run without a council).
            # With a pending package the full council is not relaunched; the
            # curator tick only redoes synthesize.
            self._council_ratelimit_pending = False
            since = self._last_council_at
            self._last_council_at = count
            self._launch_council("rate-limit relaunch", since)

        # Periodically persist summary.json so that the MAP-Elites archive can be
        # inspected while the run is in progress. Rewritten every slow-loop tick
        # (tens of KB, cheap); the atomic replace never exposes a partial file.
        if self.run_dir:
            self._write_summary()

    def _run_simple_verification_checkpoint(self) -> None:
        """One deterministic high-budget request at each simplified checkpoint."""
        pool = self._verification_candidate_pool()
        selected: list[VerificationRequest] = []
        if pool:
            top = min(
                pool,
                key=lambda item: (-float(item.get("credible_F") or 0.0),
                                  str(item.get("node_id") or ""),
                                  int(item.get("t") or 0)))
            selected = [VerificationRequest(
                node_id=str(top["node_id"]), t=int(top["t"]),
                reason="fixed simplified-system checkpoint: highest credible_F",
                source="simple_checkpoint")]
        accepted, rejected = self._enqueue_verification_requests(
            selected, allowed_candidates=pool,
            curator_mode="simple_fixed_checkpoint")
        self._audit_verification_decision(
            "simple_fixed_checkpoint", pool, selected, accepted, rejected)

    # ------------------------------------------------------------------ #
    # Circuit breaker: consecutive rate-limit failures -> exponential       #
    # cool-down instead of hammering an API that is already rate-limited   #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _cooldown_delay(strikes: int, threshold: int,
                        base: float, cap: float) -> float:
        """Pure function: number of consecutive rate-limit failures -> sleep
        time in seconds. Returns 0 (no cool-down) below the threshold or when
        threshold <= 0. At or above the threshold the delay grows as
        base * 2**(strikes - threshold), capped at cap. Unit-testable offline."""
        if threshold <= 0 or strikes < threshold:
            return 0.0
        over = strikes - threshold          # 0, 1, 2, ...: each extra failure doubles the cool-down
        return min(float(cap), float(base) * (2.0 ** over))

    def _maybe_circuit_break(self) -> None:
        """Sleep for a cool-down (exponential, capped) once consecutive
        rate-limit failures reach the threshold. Any agent success resets the
        count and lifts the breaker. This prevents a run from idling for hours
        by firing doomed tasks at an API that is already rate-limited."""
        delay = self._cooldown_delay(
            self._consecutive_rate_limited, self.cfg.circuit_breaker_threshold,
            self.cfg.circuit_breaker_cooldown_s,
            self.cfg.circuit_breaker_cooldown_max_s)
        if delay <= 0:
            return
        self.log(f"circuit breaker: {self._consecutive_rate_limited} consecutive "
                 f"rate-limit failures, cooling down {delay:.0f}s "
                 f"(threshold {self.cfg.circuit_breaker_threshold}; any success lifts it)")
        time.sleep(delay)

    # ------------------------------------------------------------------ #
    # Curator -> dedicated million-iteration QDistEvol verification       #
    # ------------------------------------------------------------------ #
    def _verification_candidate_pool(self) -> list[dict]:
        if self._verification_queue is None:
            return []
        with self._verification_lock:
            requests = list(self._verification_requests.values())
        return build_candidate_pool(
            self.gm, self.scheduler, requests,
            os.path.join(self.run_dir, "matrices"),
            high_freq_parent_top_k=(
                self.cfg.qdist_verification_high_freq_parent_top_k),
            evaluated_count=self.gm.evaluated_count,
            max_attempts=self.cfg.qdist_verification_max_attempts,
            failure_cooldown=self.cfg.qdist_verification_failure_cooldown)

    def _verification_prompt_candidates(
            self, since_count: int = 0,
            recommendations: list[dict] | None = None
            ) -> tuple[list[dict], list[dict]]:
        """Return the full eligible pool and this call's rotating 60-item
        whitelist shown to the LLM.

        Council Stage A recommendations that are still eligible at synthesis
        time are merged into the current window, so a node/t the experts just
        recommended does not disappear only because the asynchronously
        advancing graph rotated the window.
        """
        full_pool = self._verification_candidate_pool()
        rotation = (self.gm.evaluated_count
                    // max(1, int(self.cfg.curator_every)))
        window = build_candidate_window(
            full_pool, self.gm, since_count=since_count,
            rotation_index=rotation)
        shown = {(str(row.get("node_id") or ""), int(row.get("t") or 0))
                 for row in window}
        by_key = {(str(row.get("node_id") or ""), int(row.get("t") or 0)): row
                  for row in full_pool}
        for rec in recommendations or []:
            try:
                key = (str(rec.get("node_id") or ""), int(rec.get("t") or 0))
            except (AttributeError, TypeError, ValueError):
                continue
            if key in shown or key not in by_key:
                continue
            carried = build_candidate_window([by_key[key]], self.gm, cap=1)[0]
            carried["window_reasons"] = ["researcher_recommendation_carryover"]
            window.append(carried)
            shown.add(key)
        return full_pool, window

    def _verification_failure_notes(self) -> list[dict]:
        """List of pairs removed from the pool after repeated failures
        (injected as digest.verification_failures; empty = not injected, saving
        tokens)."""
        if self._verification_queue is None:
            return []
        with self._verification_lock:
            requests = list(self._verification_requests.values())
        return failed_verification_notes(
            requests, self.cfg.qdist_verification_max_attempts)

    def _persist_verification_requests(self) -> None:
        with self._verification_lock:
            tmp = self._verification_path + ".tmp"
            payload = {
                "profile": PROFILE_NAME,
                "requests": [
                    r.to_dict() for r in self._verification_requests.values()
                ],
            }
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self._verification_path)

    def _audit_verification_decision(
            self, mode: str, prompt_window: list[dict],
            selected: list[VerificationRequest],
            accepted: int, backend_rejected: list[str], *,
            eligible_pool_size: int | None = None,
            recommendations: list[dict] | None = None,
            recommendation_rejections: list[dict] | None = None) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "evaluated_count": self.gm.evaluated_count,
            "curator_mode": mode,
            "eligible_pool_size": int(eligible_pool_size
                                      if eligible_pool_size is not None
                                      else len(prompt_window)),
            "prompt_window_size": len(prompt_window),
            "prompt_window": prompt_window,
            "researcher_recommendations": recommendations or [],
            "researcher_recommendations_rejected": (
                recommendation_rejections or []),
            "curator_selected": [
                {"node_id": req.node_id, "t": req.t, "reason": req.reason}
                for req in selected
            ],
            "accepted": int(accepted),
            "backend_rejected": backend_rejected,
        }
        try:
            with open(self._verification_decisions_path, "a",
                      encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            self.log(f"QDist verification: decision audit write failed: {exc}")

    def _load_verification_requests(self) -> None:
        if not os.path.exists(self._verification_path):
            return
        try:
            with open(self._verification_path, encoding="utf-8") as f:
                raw = json.load(f)
            records = raw.get("requests") if isinstance(raw, dict) else raw
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.log(f"QDist verification: request ledger unreadable, restore skipped: {exc}")
            return
        with self._verification_lock:
            for item in records or []:
                if not isinstance(item, dict):
                    continue
                req = VerificationRequest.from_dict(item)
                self._verification_requests[req.id] = req
                if req.status in ("queued", "running", "partial"):
                    # If the previous process was interrupted, the runner resumes
                    # from its component/seed checkpoints.
                    req.status = "queued"
                    req.updated_at = time.time()
                    self._verification_queue.put(req.id)
        self._persist_verification_requests()

    def _enqueue_verification_requests(
            self, requests: list[VerificationRequest], *,
            allowed_candidates: list[dict] | None = None,
            curator_mode: str = "",
            recommendations: list[dict] | None = None
            ) -> tuple[int, list[str]]:
        if not requests:
            return 0, []
        if self._verification_queue is None:
            return 0, ["QDist verification runner is disabled"]
        limit = max(0, int(self.cfg.qdist_verification_requests_per_curator))
        allowed = {
            (str(item.get("node_id") or ""), int(item.get("t") or 0)): item
            for item in (allowed_candidates or [])
            if item.get("node_id") and item.get("t")
        }
        recommendation_map = {
            (str(item.get("node_id") or ""), int(item.get("t") or 0)):
                list(item.get("recommendations") or [])
            for item in (recommendations or [])
            if item.get("node_id") and item.get("t")
        }
        accepted, rejected = 0, []
        for index, req in enumerate(requests):
            if index >= limit:
                rejected.append(
                    f"{req.node_id} t={req.t}: per-curator cap={limit}")
                continue
            key = (str(req.node_id), int(req.t))
            if allowed_candidates is not None and key not in allowed:
                rejected.append(
                    f"{req.node_id} t={req.t}: outside current-call prompt whitelist")
                continue
            node = self.gm.nodes.get(req.node_id)
            ev = node.evaluation if node else None
            row = (next((p for p in ev.per_t
                         if p.get("t") == int(req.t) and p.get("scored")), None)
                   if ev else None)
            if row is None:
                rejected.append(f"{req.node_id} t={req.t}: no scored row")
                continue
            if row.get("d_source") in ("exact_proven", "qdistevol_upper_1m"):
                rejected.append(
                    f"{req.node_id} t={req.t}: distance source "
                    f"{row.get('d_source')}")
                continue
            with self._verification_lock:
                duplicate = next((
                    old for old in self._verification_requests.values()
                    if old.node_id == req.node_id and old.t == req.t
                    and old.profile == PROFILE_NAME
                    and old.status in ("queued", "running", "complete", "partial")
                ), None)
            if duplicate is not None:
                rejected.append(
                    f"{req.node_id} t={req.t}: already {duplicate.status} ({duplicate.id})")
                continue
            try:
                prepare_request(req, self.run_dir,
                                os.path.join(self.run_dir, "matrices"))
            except Exception as exc:  # noqa: BLE001
                rejected.append(f"{req.node_id} t={req.t}: {exc}")
                continue
            req.profile = PROFILE_NAME
            req.status = "queued"
            req.curator_mode = str(curator_mode)
            candidate = allowed.get(key) or {}
            req.candidate_roles = list(candidate.get("roles") or [])
            req.researcher_recommendations = [
                dict(item) for item in recommendation_map.get(key, [])
                if isinstance(item, dict)
            ]
            req.updated_at = time.time()
            with self._verification_lock:
                self._verification_requests[req.id] = req
            self._verification_queue.put(req.id)
            accepted += 1
        self._persist_verification_requests()
        return accepted, rejected

    def _verification_worker(self) -> None:
        """Consume code-level requests; several such threads run in parallel
        and each runner script starts its own QDist pool internally."""
        stop = getattr(self, "_verification_stop", None)
        while stop is None or not stop.is_set():
            try:
                request_id = self._verification_queue.get(timeout=0.5)
            except queue_mod.Empty:
                continue
            if self._verification_channel_down:
                # Channel breaker: do not consume and do not burn failure
                # attempts; put the request back. A formal one-shot run is
                # marked as not normally completed in the completion summary.
                self._verification_queue.put(request_id)
                if stop is None:
                    time.sleep(1.0)
                else:
                    stop.wait(1.0)
                continue
            with self._verification_lock:
                req = self._verification_requests.get(request_id)
                if req is None or req.status != "queued":
                    continue
                req.status = "running"
                req.updated_at = time.time()
                self._persist_verification_requests()
            try:
                result = run_request(req, self.cfg, self.run_dir)
            except Exception as exc:  # noqa: BLE001
                result = {"status": "failed",
                          "error": f"{type(exc).__name__}: {exc}"[:2000]}
            self._verification_results.put((request_id, result))

    def _retry_due_verification_failures(self, *, force: bool = False) -> int:
        """Retry failed pairs after cooldown; final draining may waive the cooldown.

        Each retry is a new auditable request record.  A pair becomes terminal
        after one complete/partial result or ``max_attempts`` failed records.
        """
        if self._verification_queue is None or self._verification_channel_down:
            return 0
        max_attempts = int(self.cfg.qdist_verification_max_attempts or 0)
        if max_attempts <= 0:
            return 0
        with self._verification_lock:
            requests = list(self._verification_requests.values())
        stats = verification_failure_stats(requests)
        retried = 0
        for key, stat in sorted(stats.items()):
            if int(stat.get("attempts") or 0) >= max_attempts:
                continue
            same = [req for req in requests
                    if (req.node_id, int(req.t)) == key
                    and req.profile == PROFILE_NAME]
            if any(req.status in ("queued", "running", "complete", "partial")
                   for req in same):
                continue
            last_failed = max(
                (req for req in same if req.status == "failed"),
                key=lambda req: req.updated_at, default=None)
            if last_failed is None:
                continue
            failed_at = stat.get("last_failed_at_count")
            due = (force or failed_at is None
                   or self.gm.evaluated_count - int(failed_at)
                   >= int(self.cfg.qdist_verification_failure_cooldown or 0))
            if not due:
                continue
            retry = VerificationRequest(
                node_id=last_failed.node_id, t=last_failed.t,
                reason=(f"automatic retry {int(stat['attempts']) + 1}/"
                        f"{max_attempts}: {last_failed.reason}"),
                source=f"{last_failed.source}_retry")
            accepted, rejected = self._enqueue_verification_requests(
                [retry], curator_mode=last_failed.curator_mode)
            if accepted:
                retried += 1
                self.log(
                    f"QDist verification auto-retry: {retry.node_id} t={retry.t} "
                    f"attempt={int(stat['attempts']) + 1}/{max_attempts}")
            elif rejected:
                self.log(f"[warn] QDist verification auto-retry not enqueued: {rejected[0]}")
        return retried

    def _verification_completion_state(self) -> dict:
        with self._verification_lock:
            requests = list(self._verification_requests.values())
        max_attempts = int(self.cfg.qdist_verification_max_attempts or 0)
        stats = verification_failure_stats(requests)
        pairs = sorted({(req.node_id, int(req.t)) for req in requests})
        pending: list[dict] = []
        terminal = 0
        for node_id, t in pairs:
            same = [req for req in requests
                    if req.node_id == node_id and int(req.t) == t]
            statuses = [req.status for req in same]
            failures = int((stats.get((node_id, t)) or {}).get("attempts") or 0)
            done = (any(status in ("complete", "partial") for status in statuses)
                    or (max_attempts > 0 and failures >= max_attempts))
            if done:
                terminal += 1
            else:
                pending.append({"node_id": node_id, "t": t,
                                "statuses": statuses,
                                "failed_attempts": failures})
        return {
            "pair_count": len(pairs), "terminal_pair_count": terminal,
            "all_terminal": terminal == len(pairs), "pending_pairs": pending,
            "channel_down": bool(self._verification_channel_down),
        }

    def _finalize_verification_queue(self) -> dict:
        """Wait until every accepted pair reaches a declared terminal state."""
        if self._verification_queue is None:
            return self._verification_completion_state()
        last_notice = 0.0
        while True:
            self._drain_verification_results()
            self._retry_due_verification_failures(force=True)
            state = self._verification_completion_state()
            if state["all_terminal"] or state["channel_down"]:
                break
            if self._verification_threads and not any(
                    thread.is_alive() for thread in self._verification_threads):
                self._verification_channel_down = True
                self.log("[error] QDist verification workers all exited before "
                         "the accepted request queue reached terminal states")
                break
            now = time.time()
            if now - last_notice >= 30.0:
                self.log("shutdown: waiting for the top-budget verification queue "
                         f"to drain; {len(state['pending_pairs'])} candidate pairs "
                         "not yet terminal")
                last_notice = now
            time.sleep(0.5)
        self._verification_stop.set()
        for thread in self._verification_threads:
            thread.join(timeout=2.0)
        self._drain_verification_results()
        return self._verification_completion_state()

    def _drain_verification_results(self) -> None:
        """Monotonically write back completed QDist upper bounds on the main
        thread and rebuild the Scheduler's derived statistics."""
        q = self._verification_results
        if q is None:
            return
        applied = 0
        while True:
            try:
                request_id, result = q.get_nowait()
            except queue_mod.Empty:
                break
            with self._verification_lock:
                req = self._verification_requests.get(request_id)
            if req is None:
                continue
            with self._verification_lock:
                req.status = str(result.get("status") or "failed")
                req.updated_at = time.time()
                req.result = dict(result)
                req.error = str(result.get("error") or "")[:2000]
                if req.status == "failed":
                    req.failed_at_count = self.gm.evaluated_count
            if req.status == "failed":
                self._note_verification_failure(req, result)
            else:
                self._verification_infra_strikes = 0
                if self._verification_channel_down:
                    self._verification_channel_down = False
                    self.log("QDist verification channel recovered (a request succeeded)")
            d_upper = result.get("d_upper")
            changed = False
            if (req.status in ("complete", "partial")
                    and d_upper is not None and result.get("witness_valid")):
                source = ("qdistevol_upper_1m" if req.status == "complete"
                          else "qdistevol_upper_1m_partial")
                metadata = {
                    key: result.get(key) for key in (
                        "profile", "status", "matrix_hash", "witness_valid",
                        "iter_count_per_seed", "gen_count", "valid_jobs",
                        "planned_jobs", "components", "seeds", "result_path")
                }
                metadata["request_id"] = request_id
                try:
                    changed = self.gm.apply_distance_upper_bound(
                        req.node_id, req.t, d_upper, source, metadata)
                except Exception:  # noqa: BLE001
                    with self._verification_lock:
                        req.status = "failed"
                        req.error = traceback.format_exc(limit=4)[:2000]
                        req.failed_at_count = self.gm.evaluated_count
            req.result["writeback_applied"] = bool(changed)
            applied += int(changed)
            self.log(
                f"QDist verification {req.status}: {req.node_id} t={req.t} "
                f"d_upper={d_upper} writeback={'yes' if changed else 'no'}")
        if applied:
            self.scheduler.rebuild_score_stats()
            self.log(f"QDist verification wrote back {applied} bound(s) -> "
                     f"best={self.gm.best_F:.5f} ({self.gm.best_node_id})")
        self._persist_verification_requests()

    # Signatures of "infrastructure" failures: matrix not in place / runner
    # exited without producing result.json. Failing to find a tighter upper
    # bound numerically is not one of them (that is complete/partial plus a
    # rejected monotone write-back).
    _VERIFICATION_INFRA_MARKERS = ("matrix artifact missing",
                                   "qdist runner exit=",
                                   "matrix hash changed")

    def _note_verification_failure(self, req: VerificationRequest,
                                   result: dict) -> None:
        """Failure handling: an explicit warning when a pair leaves the pool
        after repeated failures, plus a channel-level breaker (prevents the
        channel from silently spinning on infrastructure failures)."""
        max_attempts = int(self.cfg.qdist_verification_max_attempts or 0)
        if max_attempts:
            with self._verification_lock:
                stats = verification_failure_stats(
                    list(self._verification_requests.values()))
            key = (str(req.node_id), int(req.t))
            attempts = (stats.get(key) or {}).get("attempts", 0)
            if attempts == max_attempts:
                self.log(f"[warn] QDist verification {req.node_id} t={req.t} "
                         f"failed {attempts} times in a row: removed from the "
                         "eligible pool, listed in digest.verification_failures "
                         f"(last error: {req.error[:160]})")
        breaker = int(self.cfg.qdist_verification_infra_breaker or 0)
        if breaker <= 0:
            return
        error = str(result.get("error") or "")
        elapsed = float(result.get("elapsed_seconds") or 0.0)
        infra = (any(marker in error
                     for marker in self._VERIFICATION_INFRA_MARKERS)
                 and elapsed < 60.0)
        if not infra:
            self._verification_infra_strikes = 0
            return
        self._verification_infra_strikes += 1
        if (not self._verification_channel_down
                and self._verification_infra_strikes >= breaker):
            self._verification_channel_down = True
            self.log(f"[warn] QDist verification channel breaker tripped: "
                     f"{self._verification_infra_strikes} consecutive instant "
                     f"infrastructure failures (last error: {error[:200]}). "
                     "Consumption paused; after fixing the runner/paths, a formal "
                     "one-shot run must be rerun in a fresh directory")

    def _run_curator(self, since_count: int = 0) -> None:
        # First finish a pending package left by the previous council (own
        # try/except, does not affect this summary).
        self._maybe_finish_pending_council()
        self.log(f"slow loop: curator solo summary @ {self.gm.evaluated_count}")
        try:
            digest = self.gm.build_digest(
                light=True, tag_stats=self.scheduler.tag_stats,
                queue=self.scheduler.queue,
                level_stats=self.scheduler.level_stats,
                ideas=list(self.scheduler.ideas.values()),
                since_count=since_count,
                prev_best_F=self._best_at_last_curator,
                weight_records=self.cfg.weight_class_objective)
            digest["family_registry"] = self.family_registry.summaries(
                self._family_node_counts())
            full_verification_pool, verification_window = (
                self._verification_prompt_candidates(since_count))
            digest["verification_candidates"] = verification_window
            digest["verification_pool_summary"] = {
                "eligible_total": len(full_verification_pool),
                "shown_this_call": len(verification_window),
                "policy": "stratified rotating prompt window",
            }
            failure_notes = self._verification_failure_notes()
            if failure_notes:
                digest["verification_failures"] = failure_notes
            pairs = self.gm.top_contrastive_pairs(self.cfg.contrastive_M)
            notes = self._collect_worker_notes(since_count)
            pending = self.scheduler.pending_validations()
            lessons, ideas, settlements = self.curator.summarize(
                digest, pairs, self.gm.lessons, worker_notes=notes,
                pending_validations=pending)
            verification_requests = self.curator.take_verification_requests()
            if lessons:
                self.gm.write_lessons(lessons)
            if ideas:
                rejected = self.scheduler.enqueue(ideas)
                for r in rejected:
                    self.log(f"curator: rejected idea {r.id} "
                             f"({r.drop_reason or 'invalid lesson_id'})")
                for i in ideas:              # ideas dropped by the measurement-only guard
                    if i.status == "dropped":
                        self.log(f"curator: idea recorded as dropped "
                                 f"{i.title[:60]!r} ({i.drop_reason})")
            n_verify, verify_rejected = self._enqueue_verification_requests(
                verification_requests,
                allowed_candidates=verification_window,
                curator_mode="solo")
            for reason in verify_rejected:
                self.log(f"curator: rejected verification ({reason})")
            self._audit_verification_decision(
                "solo", verification_window, verification_requests,
                n_verify, verify_rejected,
                eligible_pool_size=len(full_verification_pool))
            settled = self._apply_settlements(settlements)
            n_queued = sum(1 for i in ideas if i.status == "queued")
            self.log(f"curator: +{len(lessons)} lessons, +{n_queued} ideas, "
                     f"+{n_verify} verifications, settled={settled}/{len(pending)}")
        except LLMError as e:
            self.log(f"curator failed: {e}")
        except Exception:                  # slow-loop errors never stop the search; keep the full traceback for debugging
            self.log("curator raised (round skipped, search continues):\n"
                     + traceback.format_exc())
        finally:
            self._drain_verification_results()
            # As for the council: the summary counts as held whether or not it
            # succeeded, so the progress baseline advances.
            self._best_at_last_curator = self.gm.best_F

    def _collect_worker_notes(self, since_count: int) -> list[dict]:
        """Nodes with exploration notes since the previous summary (at most 40,
        newest last). These first-hand records of in-session trial and error are
        the Curator's third input besides the digest and contrastive pairs:
        patterns recurring across notes can be distilled into hypothesis
        lessons. Each entry carries the measured result next to the
        self-report, so notes cannot overstate outcomes."""
        from bp_search.graph_manager import worker_note_of
        out: list[dict] = []
        for nid in self.gm.eval_order[max(0, int(since_count)):]:
            node = self.gm.nodes.get(nid)
            if node is None:
                continue
            note = worker_note_of(node)
            if not note:
                continue
            out.append({
                "node_id": nid, "level": node.mutation_level,
                "credible_F": round(self.gm.credible_F(node), 4),
                "failure_reason": (node.evaluation.failure_reason
                                   if node.evaluation else None),
                "tags": node.tags[:6], "note": note[:400],
            })
        return out[-40:]

    def _apply_settlements(self, settlements: list[dict]) -> int:
        applied = 0
        for settlement in settlements:
            if self.scheduler.record_settlement(settlement):
                applied += 1
        return applied

    def _settle_pending_validations(self) -> None:
        """Forced settlement at the end of the run: up to three semantic
        settlement attempts; anything still unsettled is explicitly recorded as
        inconclusive."""
        for attempt in range(1, 4):
            pending = self.scheduler.pending_validations()
            if not pending:
                return
            try:
                settlements = self.curator.settle(pending)
            except Exception:              # one LLM error at the end must not lose the whole run
                self.log(f"final validation settlement attempt {attempt} raised:\n"
                         + traceback.format_exc(limit=4))
                settlements = []
            applied = self._apply_settlements(settlements)
            self.log(f"final validation settlement {attempt}/3: "
                     f"settled={applied}/{len(pending)}")

        # After three attempts nothing may stay silently pending; without a
        # reliable semantic verdict close it as inconclusive so the evidence is
        # not polluted.
        pending = self.scheduler.pending_validations()
        for item in pending:
            self.scheduler.record_settlement({
                "idea_id": item["idea_id"], "lesson_id": item["lesson_id"],
                "verdict": "inconclusive",
                "reason": "curator settlement missing after 3 final attempts",
            })
        if pending:
            self.log(f"final validation: {len(pending)} undecided, "
                     "explicitly recorded as inconclusive")

    # ------------------------------------------------------------------ #
    # Council resilience: the expert package is checkpointed to disk first; #
    # a synthesize failure does not discard the whole council (the next   #
    # curator tick redoes it); rate-limit failures are relaunched          #
    # automatically once the API recovers.                                #
    # Asynchronous: the expert stage (3 proposals + cross-critique, most   #
    # of a council's wall time) runs in a background thread while the fast #
    # loop keeps dispatching/collecting; synthesize and state write-back   #
    # stay entirely on the main thread.                                   #
    # ------------------------------------------------------------------ #
    _COUNCIL_SYNTH_MAX_ATTEMPTS = 2
    # Cap on relaunches after whole-council failures that are not rate limits
    # (insufficient quorum / expert-stage exception): if a proxy reports an
    # outage with an error text that does not match the rate-limit signature
    # (e.g. a 503), the run is still not starved of ideas; beyond the cap stop
    # burning calls.
    _COUNCIL_FAIL_RETRIES = 1

    def _council_pending_path(self) -> str:
        return os.path.join(self.run_dir, "council_pending_package.json")

    def _save_pending_council(self, payload: dict) -> None:
        tmp = self._council_pending_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self._council_pending_path())

    def _load_pending_council(self) -> dict | None:
        path = self._council_pending_path()
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def _clear_pending_council(self) -> None:
        try:
            os.remove(self._council_pending_path())
        except OSError:
            pass

    def _council_context(
            self, since_count: int,
            recommendations: list[dict] | None = None
            ) -> tuple[dict, list[dict]]:
        """Digest + eligible verification pool shared by a council and its
        deferred synthesis (built locally, no LLM call)."""
        digest = self.gm.build_digest(
            light=False, tag_stats=self.scheduler.tag_stats,
            queue=self.scheduler.queue,
            level_stats=self.scheduler.level_stats,
            ideas=list(self.scheduler.ideas.values()),
            since_count=since_count,
            prev_best_F=self._best_at_last_council,
            weight_records=self.cfg.weight_class_objective)
        digest["family_registry"] = self.family_registry.summaries(
            self._family_node_counts())
        full_verification_pool, verification_window = (
            self._verification_prompt_candidates(
                since_count, recommendations=recommendations))
        digest["verification_candidates"] = verification_window
        digest["verification_pool_summary"] = {
            "eligible_total": len(full_verification_pool),
            "shown_this_call": len(verification_window),
            "policy": "stratified rotating prompt window",
        }
        failure_notes = self._verification_failure_notes()
        if failure_notes:
            digest["verification_failures"] = failure_notes
        return digest, verification_window

    def _apply_council_synthesis(self, package: dict, digest: dict,
                                 verification_pool: list[dict]) -> None:
        """package -> synthesize -> store lessons/ideas/verifications (shared by
        a council and its deferred synthesis)."""
        ideas, lessons = self.curator.synthesize(package, digest,
                                                 self.gm.lessons)
        verification_requests = self.curator.take_verification_requests()
        if lessons:
            self.gm.write_lessons(lessons)
        if ideas:
            rejected = self.scheduler.enqueue(ideas)
            for r in rejected:
                self.log(f"council: rejected idea {r.id} "
                         f"({r.drop_reason or 'invalid lesson_id'})")
            for i in ideas:              # ideas dropped by the measurement-only guard
                if i.status == "dropped":
                    self.log(f"council: idea recorded as dropped "
                             f"{i.title[:60]!r} ({i.drop_reason})")
        n_verify, verify_rejected = self._enqueue_verification_requests(
            verification_requests,
            allowed_candidates=verification_pool,
            curator_mode="council",
            recommendations=package.get("verification_recommendations"))
        for reason in verify_rejected:
            self.log(f"council: rejected verification ({reason})")
        self._audit_verification_decision(
            "council", verification_pool, verification_requests,
            n_verify, verify_rejected,
            eligible_pool_size=int(
                (digest.get("verification_pool_summary") or {}).get(
                    "eligible_total") or len(verification_pool)),
            recommendations=package.get("verification_recommendations"),
            recommendation_rejections=package.get(
                "verification_recommendations_rejected"))
        n_props = sum(len(v) for v in package["proposals"].values())
        n_queued = sum(1 for i in ideas if i.status == "queued")
        self.log(f"council: {n_props} proposals -> kept {n_queued} ideas, "
                 f"{len(lessons)} lessons updated, +{n_verify} verifications")

    def _maybe_finish_pending_council(self) -> None:
        """The previous council's expert package is on disk but synthesize
        failed: redo it at a curator tick without relaunching the full council,
        so the three expert calls already paid for are not wasted (e.g. when
        synthesize hits its budget, the experts' output would otherwise be
        discarded). After the attempt cap the package is archived and
        abandoned; never retried indefinitely."""
        pending = self._load_pending_council()
        if not pending or not isinstance(pending.get("package"), dict):
            return
        attempts = int(pending.get("synthesize_attempts") or 0)
        if attempts >= self._COUNCIL_SYNTH_MAX_ATTEMPTS:
            path = self._council_pending_path()
            try:
                os.replace(path, path + ".abandoned")
            except OSError:
                self._clear_pending_council()
            self.log(f"council: pending package still failing after {attempts} "
                     f"attempts, archived and abandoned ({path}.abandoned)")
            return
        # Record the attempt before trying: even if this attempt crashes the
        # process, a restart will not retry the same package forever.
        pending["synthesize_attempts"] = attempts + 1
        self._save_pending_council(pending)
        self.log(f"council: redoing synthesize of the previous council (attempt "
                 f"{attempts + 1}/{self._COUNCIL_SYNTH_MAX_ATTEMPTS}, package @ "
                 f"{pending.get('created_count')})")
        try:
            digest, verification_pool = self._council_context(
                int(pending.get("created_count") or 0),
                recommendations=pending["package"].get(
                    "verification_recommendations"))
            self._apply_council_synthesis(
                pending["package"], digest, verification_pool)
            self._clear_pending_council()
            self._council_ratelimit_pending = False   # this council is complete now; no relaunch needed
        except LLMError as e:
            self.log(f"council: synthesize redo failed: {e}")
        except Exception:
            self.log("council: synthesize redo raised (search continues):\n"
                     + traceback.format_exc())

    def _launch_council(self, why: str, since_count: int = 0) -> None:
        """Launch a council: the main thread only does the LLM-free part
        (building the digest snapshot) and hands the expert stage to a
        background thread. The cadence is consumed at launch (a failed council
        also counts as held, matching the synchronous semantics); the digest is
        deep-copied through a JSON round trip so the background thread never
        touches live GM/Scheduler objects -- the lock-free design is unchanged."""
        self.log(f"slow loop: expert council ({why}) @ {self.gm.evaluated_count}"
                 " (expert stage in the background, fast loop continues)")
        try:
            digest, _pool = self._council_context(since_count)
            # Deep-copy isolation: the digest may reference objects the main
            # thread keeps modifying; the background thread only gets plain data.
            digest = json.loads(json.dumps(digest, ensure_ascii=False, default=str))
        except Exception:                  # slow-loop errors never stop the search; keep the full traceback for debugging
            self.log("council digest build raised (round skipped, search continues):\n"
                     + traceback.format_exc())
            self._best_at_last_council = self.gm.best_F
            return
        # The digest is frozen (progress uses the old baseline), so advance the
        # baseline now -- even for a council that later fails; otherwise the
        # next council would report a spurious gain against a stale prev_best_F.
        self._best_at_last_council = self.gm.best_F

        def _expert_stage() -> None:
            try:
                package = self.council.run(digest)
                self._council_results.put((why, since_count, "ok", package))
            except RateLimitError as e:
                self._council_results.put((why, since_count, "rate_limited", str(e)))
            except CouncilQuorumError as e:
                status = "rate_limited" if e.rate_limited else "quorum"
                self._council_results.put((why, since_count, status, str(e)))
            except Exception:              # the background thread never crashes the process; the traceback goes back via the queue
                self._council_results.put(
                    (why, since_count, "error", traceback.format_exc(limit=6)))

        self._council_thread = threading.Thread(
            target=_expert_stage, daemon=True, name="bp-council")
        self._council_thread.start()

    def _drain_council_results(self) -> None:
        """Consume expert packages from background councils on the main thread:
        checkpoint to disk first, then synthesize and store. A synthesize
        failure does not discard the whole council (the pending package is left
        for a curator tick to redo). This includes parse failures:
        Curator.synthesize raises LLMError on unparseable output instead of
        silently returning nothing, which would otherwise settle the experts'
        whole output as "zero kept" and lose entire councils."""
        while True:
            try:
                (why, since_count, status,
                 payload) = self._council_results.get_nowait()
            except queue_mod.Empty:
                break
            if status == "rate_limited":
                self._council_ratelimit_pending = True
                self.log(f"council failed (rate limited): {payload} "
                         "(relaunched/redone automatically once the API recovers)")
                continue
            if status != "ok":
                if status == "quorum":
                    self.log(f"council failed (no quorum): {payload}")
                else:
                    self.log(f"council expert stage raised (meeting skipped, search continues):\n{payload}")
                self._council_fail_streak += 1
                if self._council_fail_streak <= self._COUNCIL_FAIL_RETRIES:
                    self._council_ratelimit_pending = True
                    self.log("council: one relaunch after the next successful candidate")
                continue
            self._council_fail_streak = 0
            package = payload
            quorum = package.get("quorum") or {}
            if quorum.get("stage_a_failures") or quorum.get("critique_failures"):
                self.log(f"council: quorum met with experts missing "
                         f"(attended={quorum.get('proposed')}, "
                         f"absent={list((quorum.get('stage_a_failures') or {}))}, "
                         f"critiques missing={list((quorum.get('critique_failures') or {}))})")
            # Persist the experts' output first: if synthesize fails, it is
            # not lost (a curator tick redoes it).
            self._save_pending_council({
                "package": package, "why": why,
                "created_count": self.gm.evaluated_count,
                "synthesize_attempts": 0,
            })
            try:
                # Rebuild the eligible verification pool as of synthesis time
                # (the graph advanced during the expert stage); Stage A
                # recommendations still eligible are merged into the current
                # window, stale ones are naturally rejected.
                digest, verification_pool = self._council_context(
                    since_count,
                    recommendations=package.get("verification_recommendations"))
                self._apply_council_synthesis(package, digest, verification_pool)
                self._clear_pending_council()
                self._council_ratelimit_pending = False
            except RateLimitError as e:
                self._council_ratelimit_pending = True
                self.log(f"council: synthesize failed (rate limited): {e}"
                         " (package saved; a curator tick will redo it)")
            except LLMError as e:
                self.log(f"council: synthesize failed: {e}"
                         " (package saved; a curator tick will redo it)")
            except Exception:              # slow-loop errors never stop the search; keep the full traceback for debugging
                self.log("council: synthesize raised (package saved; a curator tick will redo it):\n"
                         + traceback.format_exc())
            finally:
                self._drain_verification_results()

    # Cap on consecutive councils launched synchronously when there is no
    # dispatchable and no in-flight task (including the opening council of an
    # empty-seed run).
    _IDLE_COUNCIL_MAX_ATTEMPTS = 3

    def _idle_council(self, t0: float) -> bool:
        """No dispatchable and no in-flight task: let a researcher council open
        or replenish directions (with an empty seed set the evolution loop
        starts from a council). No worker is running, so waiting synchronously
        for the council is the only useful action.
        Returns True = replenished, retry dispatching; False = replenishment
        exhausted (or simple mode), stop."""
        if self.cfg.experiment_mode == "simple":
            return False
        if not (self._council_thread is not None
                and self._council_thread.is_alive()):
            pending = self._load_pending_council()
            if pending is not None and isinstance(pending.get("package"), dict):
                self._maybe_finish_pending_council()   # capped; archived once the cap is exceeded
                return True
            if self._idle_councils >= self._IDLE_COUNCIL_MAX_ATTEMPTS:
                return False
            delay = self._cooldown_delay(
                self._idle_councils, 1, self.cfg.circuit_breaker_cooldown_s,
                self.cfg.circuit_breaker_cooldown_max_s)
            if delay > 0:
                self.log("idle: the last relaunched council produced no dispatchable "
                         f"task; relaunching after a {delay:.0f}s cool-down")
                time.sleep(delay)
            count = self.gm.evaluated_count
            since = self._last_council_at
            self._last_council_at = count
            self._consecutive_failures = 0
            self._idle_councils += 1
            self._launch_council("startup" if count == 0 else "no dispatchable task", since)
        while (self._council_thread is not None
               and self._council_thread.is_alive()
               and not self._budget_exhausted(t0)):
            self._council_thread.join(timeout=30.0)
        self._drain_council_results()
        return True

    # ------------------------------------------------------------------ #
    # Main loop                                                          #
    # ------------------------------------------------------------------ #
    def run(self) -> dict:
        t0 = time.time()
        self.seed()
        seed_count = sum(
            1 for node in self.gm.nodes.values() if node.task_kind == "seed")
        new_candidate_target = max(0, self.cfg.max_candidates - seed_count)
        stop_reason = ""
        pending: set[Future] = set()
        pool = ThreadPoolExecutor(max_workers=self.cfg.parallelism,
                                  thread_name_prefix="bp-worker")
        try:
            while not self._budget_exhausted(t0):
                # (1) Dispatch: while a worker is free and a task is available
                while (len(pending) < self.cfg.parallelism
                       and not self._budget_exhausted(t0, len(pending))):
                    task = self.scheduler.select()
                    if task is None:
                        break
                    (confirmed, anti, siblings, exemplars, lineage,
                     family_registry,
                     parent_family_detail) = self._worker_feedback(task)
                    self.log(f"dispatch {task.kind}/{task.level} "
                             f"parents={[p.id for p in task.parents]} "
                             f"idea={task.idea.title if task.idea else '-'}"
                             + (f" avoid={len(siblings)}sib/{len(anti)}anti"
                                if siblings or anti else "")
                             + (f" exemplars={len(exemplars)}"
                                if exemplars else "")
                             + (f" lineage={len(lineage)} steps"
                                if lineage else ""))
                    pending.add(pool.submit(self._job, task,
                                            confirmed, anti, siblings,
                                            exemplars, lineage,
                                            family_registry,
                                            parent_family_detail,
                                            weight_view=self._weight_view(task)))
                    self._idle_councils = 0

                if not pending:
                    if self._idle_council(t0):
                        continue
                    self.log("no dispatchable and no in-flight task; stopping early")
                    stop_reason = "no_ready_task"
                    break

                # (2) Collect -> write back -> credit backprop -> slow-loop triggers -> rate-limit cool-down
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    self._collect(fut.result())
                self._maybe_slow_loops()
                self._maybe_circuit_break()

            # Finish in-flight tasks
            for fut in pending:
                self._collect(fut.result())
            if pending:
                self._maybe_slow_loops()
            if not stop_reason:
                stop_reason = (
                    "candidate_budget" if self.gm.evaluated_count >= self.cfg.max_candidates
                    else "time_limit")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            if self.score_pool is not None:
                self.score_pool.shutdown()

        # Shutdown: give an in-flight council's expert stage a bounded wait --
        # expert calls are expensive, so wait if possible; on timeout the
        # council is discarded (the daemon thread exits with the process), like
        # discarded in-flight workers.
        if self._council_thread is not None and self._council_thread.is_alive():
            self.log("shutdown: waiting for the in-flight council expert stage "
                     "(up to 120s; discarded on timeout)")
            self._council_thread.join(timeout=120.0)
        self._drain_council_results()       # persist/synthesize expert packages; failures stay pending for resume
        verification_completion = self._finalize_verification_queue()
        self._settle_pending_validations()
        new_processed = max(0, self.gm.evaluated_count - seed_count)
        candidate_budget_reached = new_processed >= new_candidate_target
        normal_completion = self._is_normal_completion(
            new_processed, new_candidate_target, verification_completion)
        self._run_completion = {
            "status": "complete" if normal_completion else "incomplete",
            "normal_completion": normal_completion,
            "stop_reason": stop_reason,
            "seed_count": seed_count,
            "new_candidate_target": new_candidate_target,
            "new_candidates_processed": new_processed,
            "candidate_budget_reached": candidate_budget_reached,
            "verification": verification_completion,
            "elapsed_seconds": round(time.time() - t0, 3),
        }
        summary = self._write_summary()
        self.log(f"finished[{self._run_completion['status']}]: processed "
                 f"{new_processed}/{new_candidate_target} new candidates "
                 f"(total {self.gm.evaluated_count}, seeds {seed_count}), "
                 f"best_credible_F={self.gm.best_F:.5f} ({self.gm.best_node_id})")
        # Results are on disk; discarded in-flight council experts still hold
        # claude subprocesses, which would block process exit unless killed.
        if hasattr(self.llm, "close"):
            killed = self.llm.close()
            if killed:
                self.log(f"shutdown: killed {killed} discarded in-flight agent process(es)")
        self._log_file.close()
        return summary

    @staticmethod
    def _is_normal_completion(new_processed: int, new_candidate_target: int,
                              verification: dict) -> bool:
        """Single formal completion predicate used by summary and CLI exit status."""
        return bool(
            new_processed >= new_candidate_target
            and verification.get("all_terminal")
            and not verification.get("channel_down"))

    def _budget_exhausted(self, t0: float, in_flight: int = 0) -> bool:
        if self.gm.evaluated_count + in_flight >= self.cfg.max_candidates:
            return True
        return (time.time() - t0) / 3600.0 >= self.cfg.max_hours

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        best = self.gm.nodes.get(self.gm.best_node_id or "")
        return {
            "evaluated_count": self.gm.evaluated_count,
            "score_metric": "credible_F",
            "best_F": self.gm.best_F,
            "best_node": self.gm._node_brief(best) if best else None,
            "map_elites": [
                {"niche": list(k), "node_id": v[0],
                 "F": round(v[1], 6), "credible_F": round(v[1], 6)}
                for k, v in sorted(self.gm.elites.items(),
                                   key=lambda x: -x[1][1])],
            "lessons": [l.to_dict() for l in self.gm.lessons.values()],
            "tag_stats": self.scheduler.tag_stats,
            "level_stats": self.scheduler.level_stats,
            "families": self.family_registry.summaries(
                self._family_node_counts()),
            "qdist_verifications": {
                "profile": PROFILE_NAME,
                "requests": [r.to_dict()
                             for r in self._verification_requests.values()],
            },
            "scoring_backend": self.cfg.scoring_backend,
            "experiment_mode": self.cfg.experiment_mode,
            "completion": dict(self._run_completion),
        }

    def _write_summary(self) -> dict:
        """Atomically write the summary to summary.json (write .tmp, then
        os.replace, so concurrent readers never see a partial file). Written
        once at the end and periodically in the slow loop, so that the MAP-Elites
        archive (family/K/rate_bin/overall_weight_bin) is available during the run."""
        summary = self.summary()
        path = os.path.join(self.run_dir, "summary.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        return summary
