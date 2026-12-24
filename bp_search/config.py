"""Search-framework configuration (the search TOML, e.g. configs/discovery.toml).

Kept separate from the qec_score evaluation protocol: physical error rates, shot
count, decoder and distance budget come from config.toml at the repository root.
Every candidate in a search is scored under the same protocol, so scores are
comparable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields

try:
    import tomllib
except ModuleNotFoundError:                      # pragma: no cover
    import tomli as tomllib  # type: ignore


@dataclass
class SearchConfig:
    # ---- [search] ----
    parallelism: int = 4               # number of concurrent worker pipelines (threads)
    max_candidates: int = 1000         # budget: processed candidates (evaluated + rejected)
    max_hours: float = 10_000_000.0   # wall-clock limit in hours; effectively unlimited, so a run
                                      # ends on max_candidates or when no task is left
    # Annealing horizon, independent of the stopping budget. 0 = use max_candidates.
    # >0 pins the annealing progress to this horizon, so max_candidates can be raised
    # for an open-ended continuation without changing the annealing schedule; past the
    # horizon the progress is clamped to 1 (permanently cold, i.e. exploitation).
    anneal_horizon: int = 0
    t_min: int = 2                     # smallest family parameter t that is evaluated
    t_max: int = 500                   # largest family parameter t that is evaluated
    group_order_cap: int = 20000       # upper bound on |H(t)|; the lazy group backend needs
                                       # O(q·deg) memory, so this is a time bound (enumeration O(q))
    n_window: tuple[int, int] = (200, 1000)  # accepted block-length window [n_min, n_max]
    K_rate: int = 3                    # representative codes per family that receive full scoring
    scoring_backend: str = "full"      # full | cheap (cheap is for tests / smoke runs only)
    # Single global switch for the beyond-LP guard; overrides every per-spec value
    # (injected via spec.set_require_beyond_lp). true = reject, per t, constructions that
    # reduce to a lifted product (LP; abelian group, or all K normal); false = allow everything,
    # including abelian groups, which can also yield good codes beyond BB codes. It is a
    # global policy rather than a per-spec field so that seeds and agents cannot bypass it.
    require_beyond_lp: bool = False
    score_parallelism: int = 12        # size of the full-backend scoring process pool
                                       # (4 worker pipelines x K_rate=3). QDistEvol is GIL-holding
                                       # numba code, so threads do not help and a persistent
                                       # process pool is used; <=1 = serial in-process scoring
    rng_seed: int = 0                  # scheduler RNG seed
    # Controlled comparison (Methods). full = the complete system; simple = the
    # simplified system without curator, researcher council and persistent lessons.
    experiment_mode: str = "full"             # full | simple
    # Scheduler of the simplified system. adaptive = the complete system's scheduler
    # (the paper's comparison); fixed_rotation = a deterministic w6..w10 x L1..L4
    # rotation, kept as an alternative ablation baseline.
    simple_scheduler: str = "adaptive"        # adaptive | fixed_rotation
    formal_one_shot: bool = False              # true: --resume is invalid; restart afresh
    # Name of a formal comparison arm ("complete" | "simplified"); its configuration
    # is checked against the frozen protocol in run_manifest.py before launch.
    campaign: str = ""

    # ---- [scheduler] (expert ideas jump the queue; otherwise a single auto_refine
    # sampler; annealed temperature and mutation-level mix) ----
    softmax_tau: float = 0.3           # cold end of the sampling temperature. Drives the
                                       # temperature of _sample_auto_parents and the level
                                       # annealing (no softmax is left; the name is kept for
                                       # configuration compatibility)
    # Annealing: geometric decay with budget progress (evaluated_count / horizon), hot
    # (broad) early and cold (focused) late. Cold end = softmax_tau, hot end =
    # softmax_tau_start. anneal=false keeps the cold end throughout (static behaviour).
    anneal: bool = True
    softmax_tau_start: float = 0.6     # hot end of tau (>= softmax_tau); anneals down to softmax_tau
    validation_budget: float = 0.10    # max share of dispatches for validation/ablation ideas
    idea_match_patience: int = 20      # failed parent matches before a queued idea is dropped
    # Protected overall-weight classes for auto_refine; codes of other weights are still
    # archived for auditing but are never used as parents.
    auto_parent_weights: tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10)
    # How auto_refine allocates dispatches across weight classes. Strict rotation is fair
    # per class but very unfair per niche (a class with few niches gets as much budget as
    # one with many).
    # >=1.0 = strict rotation (equal share per class, cursor persisted).
    # [0,1) = epsilon floor + sqrt(niche count) weighted sampling:
    #   P(w) = eps/|non-empty classes| + (1-eps)·sqrt(1+N_w)/Σ_v sqrt(1+N_v),
    #   N_w = current number of MAP niches in class w. eps is a hard per-class floor
    #   (protects low-weight classes and the cold start of new classes); the square root
    #   lets budget follow the frontier size sublinearly. Empty classes are never sampled.
    auto_weight_floor_eps: float = 1.0
    # Per-class minimum dispatch shares, {weight: share}; in TOML e.g. {6 = 0.25, 7 = 0.25}.
    # Every dispatch (idea / kpush / auto_refine) is counted against the overall_weight of
    # the primary parent's champion; auto_refine first serves the class with the largest
    # deficit and falls back to the eps/sqrt sampling above. Empty = no quotas.
    auto_weight_quota: dict = field(default_factory=dict)
    # Trade surplus distance for k (requires score_d_cap>0). For a code whose champion row
    # has d_probe > d_cap and whose potential score after converting all surplus distance
    # into k (estimate conserving k·d², capped only at credible_ratio·sqrt(n)) is
    # >= class record x kpush_potential_ratio, dispatch one kind=kpush task (same group,
    # same weight, trade distance for k). At most once per Tanner hash and at most
    # kpush_max_share of all dispatches; scheduled after expert ideas, before auto_refine.
    kpush_enabled: bool = False
    kpush_max_share: float = 0.25      # max fraction of all dispatches that are kpush tasks
    kpush_potential_ratio: float = 1.0  # trigger when potential >= class record x this ratio
    kpush_level: str = "L1"            # mutation level assigned to kpush tasks
    # Coverage bonus for auto_refine parent sampling by family and rate sparsity
    # (w *= 1 + cov_bonus·mean(family_sparsity, rate_sparsity)). 0 = no coverage bonus.
    auto_parent_cov_bonus: float = 0.5
    # Barren succession: when a niche champion's barren count reaches this threshold
    # (exhausted by repeated unproductive children; with hard=2 / soft=1, 4 ≈ two hard
    # failures or four mediocre children in a row), the niche's best fresh runner-up is
    # also added to the auto_refine pool. Otherwise one seat per niche plus the freshness
    # penalty on the champion would silence the whole niche. The window closes
    # automatically once the champion is productive again. 0 = disabled.
    succession_barren: int = 4
    # Minimum score for a successor: credible_F >= champion x this ratio (keeps weak
    # members of the niche from being promoted).
    succession_min_cf_ratio: float = 0.3
    # Endpoints of the annealed auto_refine level mix (L1/L2/L3/L4): more structural
    # changes (L3/L4) early for exploration, more L1/L2 refinement late. Interpolated per
    # level by _geom and normalised by the RNG; anneal=false or hot=cold gives a static mix.
    auto_level_hot: tuple = (0.40, 0.40, 0.12, 0.08)     # early: structural (L3+L4) share 0.20
    auto_level_cold: tuple = (0.50, 0.30, 0.08, 0.12)    # late: structural share 0.20

    # ---- [triggers] (the two slow loops) ----
    curator_every: int = 50            # curator summary every N processed candidates
    council_every: int = 100           # researcher council every N processed candidates
    council_stall: int = 8             # N consecutive failures -> convene the council early
    contrastive_M: int = 15            # contrastive node pairs shown in the curator summary
    council_max_ideas: int = 10        # max proposals produced by one council
    council_keep: int = 5              # max council ideas kept by the curator's synthesis
    # Whether the three researchers of one council run concurrently. false = sequential
    # (three independent calls, avoids stalls caused by account concurrency limits; the
    # robust default); true = concurrent (faster, may hit concurrency limits).
    council_parallel: bool = False

    # ---- [sandbox] ----
    sandbox_timeout_s: float = 180.0   # per-program sandbox timeout (seconds)
    sandbox_mem_mb: int = 2048         # per-program sandbox memory limit (MB)

    # ---- [llm] ----
    llm_provider: str = "claude_agent"  # claude_agent (tool-using agent; the only backend)
    worker_model: str = "claude-sonnet-5"       # model of the worker role
    curator_model: str = "claude-fable-5"       # model of the curator role
    researcher_model: str = "claude-fable-5"    # model of the researcher role
    # Per-role reasoning effort (SDK ClaudeAgentOptions.effort, guides adaptive thinking):
    # "" = unset (SDK default, high) / "low" | "medium" | "high" | "max" ("xhigh" is only
    # supported by some models; others fall back to high). Workers (high volume) can use
    # low/medium to save time; researcher/curator reasoning is best left at high or max.
    worker_effort: str = ""
    researcher_effort: str = ""
    curator_effort: str = ""
    # JSON file of prior lessons injected before the run; empty = none. Not re-injected on
    # resume.
    seed_lessons_path: str = ""
    # Initial seed catalog (bp_search/seeds.py): "public" = the five public literature
    # seeds; "none" = empty clean start. Seeds are re-evaluated in every new run.
    seeds_set: str = "public"
    # Extra worker context beyond the parent itself:
    # [EXEMPLARS] number of high-scoring exemplars from other niches: the global
    # credible_F best plus weighted random picks from other families (an implicit
    # crossover channel, as in SCE where the mutator always sees cross-family
    # champions). 0 = disabled.
    worker_exemplars_k: int = 3
    # [LINEAGE] number of ancestor edges of the successful lineage shown to the worker
    # (which axes F climbed along in the last few steps; [AVOID] only shows failures).
    # 0 = disabled.
    worker_lineage_depth: int = 4
    # Free exploration inside a worker session: probe_score runs a restricted real
    # evaluation (same S formula, no novelty gamma, nothing persisted), so the worker can
    # iterate propose -> probe -> revise and submit only its best. No call quota; bounded
    # by the wall clock (next field), worker_max_turns and the USD budget.
    # false = tool not mounted; the worker submits a single proposal.
    worker_probe_enabled: bool = True
    # Wall clock (seconds) of one worker session, the main limit on exploration. A probe
    # includes distance estimation and decoding (tens of seconds to minutes each), far
    # more than the global agent_wall_timeout_s allows, so the limit is relaxed for the
    # worker only. <=0 = use the global value.
    worker_wall_timeout_s: float = 7200.0
    # Compare within overall_weight classes. Without it every role compares credible_F
    # across classes while the objective has no weight term and the score saturates at
    # the distance cap, so offspring drift towards the heaviest allowed weight. When on:
    # every role is told to compare only against records of the same weight class (the
    # worker sees [WEIGHT_RECORDS], probe_score reports weight_standing, the digest carries
    # weight_records), exemplars are drawn from classes <= the parent's weight, and
    # scheduler credit is given for beating the class record or for beating the parent
    # without increasing weight. The prompts also state that, other things equal,
    # d_probe < 20 is preferred (exact distance verification remains feasible). Nothing is
    # hard-limited: the scoring formula, niches/elites, parent weights and the weight cap
    # are unchanged. false = disabled (cross-class comparison).
    weight_class_objective: bool = False

    # ---- [agent] (provider=claude_agent only: turn and budget guards per role) ----
    # The worker runs for every candidate, so it gets few turns, a small budget and a
    # cheaper model (cost brake); researcher/curator run rarely and get more turns and a
    # larger budget. Researcher limits also leave room for literature checks (read_paper
    # injects full texts, which costs turns and tokens; see
    # prompts.RESEARCHER_WEB_TOOLS_DOC). Worker exploration is limited mainly by time
    # (worker_wall_timeout_s); the turn limit is a backstop against runaway sessions:
    # every probe/check_* call costs a turn, and 40 ≈ up to twenty propose -> probe
    # iterations plus drafting and the final answer.
    worker_max_turns: int = 40
    researcher_max_turns: int = 16
    curator_max_turns: int = 10
    worker_max_budget_usd: float = 6.0
    researcher_max_budget_usd: float = 10.0  # literature checks (full texts, Exa research) cost tokens
    curator_max_budget_usd: float = 6.0
    # Whether llm_calls.jsonl records the full system/user/response texts (truncated by
    # default to save disk; set true, or --set llm_log_full=true, to debug the slow
    # loops or inspect complete digests).
    llm_log_full: bool = False
    # Whether each LLM call writes its full event stream to
    # <run_dir>/agent_logs/agent_<call_id>.jsonl (truncation follows llm_log_full);
    # false = off.
    llm_transcript: bool = True
    # Bounded retry of transient agent failures (SDK/CLI glitches: non-zero subprocess
    # exit, or is_error with empty errors and subtype=success). agent_max_attempts = total
    # attempts (2 = one retry; 1 = no retry); agent_retry_backoff_s = linear backoff base
    # (seconds). Deterministic failures (is_error with an explicit subtype such as
    # error_max_turns) are not retried, so no budget is wasted.
    agent_max_attempts: int = 2
    agent_retry_backoff_s: float = 2.0
    # Backoff base (seconds) for rate-limit / overload / quota errors (matching
    # _RATE_LIMIT_MARKERS, e.g. overloaded/429/quota, or the SDK's collapsed
    # "error result: success"): agent_client backs off exponentially, base·2^attempt,
    # much longer than for ordinary glitches, to give the API time to recover.
    agent_ratelimit_backoff_s: float = 20.0
    # Hard wall-clock limit (seconds) for one agent call, wrapping the asyncio query()
    # stream. Under rate limiting or network stalls the CLI subprocess may return neither
    # success nor failure (max_budget/max_turns only trigger on responses), which would
    # block the main loop indefinitely. On timeout the call is cancelled, the subprocess
    # killed, and the call retried as a transient failure (a call that exceeds its budget
    # is still stopped by the next deterministic error). A normal worker call takes ~1 min
    # and researchers reading full texts take longer, hence the generous margin.
    # 0 or negative = no wall-clock guard.
    agent_wall_timeout_s: float = 3600.0
    # Circuit breaker: once the main loop accumulates this many consecutive rate-limit
    # failures it sleeps for a cooldown (growing exponentially, capped) instead of
    # hammering a rate-limited API. Reset by any successful agent call.
    # circuit_breaker_threshold=0 = disabled. Cooldown = min(cool_max, cool·2^(excess failures)).
    circuit_breaker_threshold: int = 4
    circuit_breaker_cooldown_s: float = 60.0      # cooldown base (seconds)
    circuit_breaker_cooldown_max_s: float = 900.0  # cooldown cap (seconds)
    # Give agents the standard Claude Code built-in tools: Bash/Read/Write/Edit/Glob/
    # Grep/NotebookEdit/WebSearch/WebFetch (+ TaskOutput/TaskStop for background shells).
    # Each call runs with cwd <run_dir>/agent_workspace/<call_id>/ and PYTHONPATH pointing
    # at the repository; sub-agents, scheduling, worktrees etc. stay disabled. Tool-level
    # deny rules: inside the repository only this run's agent_workspace/ is writable, and
    # only bp_search/families/qec_score/refs/config.toml and this run's directory are
    # readable (Bash subprocesses are not bound by tool-level rules; their conventions are
    # stated in prompts.builtin_tools_doc). false = all built-in tools disabled.
    agent_builtin_tools: bool = False
    # Roles (worker/curator/researcher) that receive the built-in tools when
    # agent_builtin_tools=true; empty = all roles. configs/*.toml use
    # ["curator", "researcher"], so the worker only has MCP tools.
    agent_builtin_roles: tuple[str, ...] = ()
    # false = built-in tools exclude WebSearch/WebFetch and the Bash sandbox has no
    # network access (used by the comparison configurations); true = web tools included.
    agent_builtin_web: bool = True

    # ---- [eval] ----
    eval_config_path: str = "config.toml"       # fixed qec_score evaluation protocol

    # ---- [skills] (read-only analysis / measurement tools; bp_search/agent_tools.py) ----
    # The tools only return existing candidate context and deterministic measurements,
    # never a menu of what to try. false = no tools.
    skills_enabled: bool = True
    # Budget of the heavier 10^5-iteration QDistEvol tier used for automatic distance
    # escalation; not exposed as an agent tool and distinct from the 10^6-iteration
    # verification. Representatives first use the 10^4 budget of the root config.toml;
    # only rows with initial d > credible_ratio·sqrt(n) are rerun at this tier, keeping
    # the tighter upper bound.
    escalation_qdistevol_iters: int = 100000   # escalation iterCount (wall clock ~linear in it)
    escalation_qdistevol_gencount: int = 2000  # escalation genCount (precision knob; the loop uses 1000)
    # d/sqrt(n) threshold of the unified credible score: d_probe is a QDistEvol upper
    # bound, and above this ratio the d² contribution is clipped to cap².
    # credible_F is the single quality measure for the MAP archive, the scheduler,
    # contrastive pairs and lessons.
    credible_d_sqrt_n_ratio: float = 1.3
    # Absolute cap on the distance term:
    # credible_S = (k/n)·min(d, credible_ratio·sqrt(n), score_d_cap)², applied to exact rows
    # as well. Distance above the cap earns nothing, so the objective becomes rate at
    # d ≈ cap (codes with d < 20 remain amenable to exact distance verification).
    # 0 = no absolute cap.
    score_d_cap: float = 0.0
    # When d/sqrt(n) exceeds the threshold, rerun the distance once inside the scoring
    # subprocess with the heavier QDistEvol tier (escalation_qdistevol_*) and recompute S.
    # QDistEvol returns an upper bound, so an inflated value usually means the search had
    # not converged and a larger budget tightens it. Triggered only for the few codes
    # above the threshold (expensive but rare). false = no escalation.
    escalate_incredible_distance: bool = True
    # Retained for configuration compatibility. The scheduler always uses credible_F with
    # log1p normalisation; false no longer falls back to raw F_family, so scheduling,
    # comparisons and lessons share one quality measure.
    sched_normalize_F: bool = True
    # Node limit for the exact igraph girth of Hx and Hz in the structural fingerprint:
    # if a sector's (n + m) exceeds it, only that sector's girth is skipped (None) to
    # bound the cost; cheap quantities such as the 4-cycle count are still computed.
    structural_girth_node_cap: int = 4000
    # ---- Top-tier QDistEvol verification requested by the curator (separate from the
    # worker / mutation budget) ----
    # Fixed profile matching dist_tool/compute_distance_qdist.py: X/Z x 4 seeds, 10^6
    # iterations per job, explicit logical witnesses rechecked by CSS algebra; the runner
    # runs separately in the background and supports resume.
    qdist_verification_enabled: bool = True
    qdist_verification_iter_count: int = 1_000_000            # QDistEvol iterCount per job
    qdist_verification_gen_count: int = 10_000                # QDistEvol genCount per job
    qdist_verification_components: tuple[str, ...] = ("X", "Z")  # distance components to verify
    qdist_verification_seeds: tuple[int, ...] = (1001, 1002, 1003, 1004)  # one job per seed
    qdist_verification_max_workers: int = 4                   # processes per request
    # Number of code-level requests processed concurrently; within each request the
    # previous field limits the component/seed processes.
    qdist_verification_parallel_requests: int = 3
    # Max new requests created per curator call (solo summarize or council synthesize).
    qdist_verification_requests_per_curator: int = 3
    # Frequently used parents admitted to the eligible pool: top k by
    # Scheduler.lineage[node_id]["N"].
    qdist_verification_high_freq_parent_top_k: int = 5
    qdist_verification_max_minwords: int = 1   # minimum-weight witnesses kept per job
    # Failure backoff, so that a request failing for a systematic reason is not
    # re-requested over and over. After a failure the same (node, t) waits N processed
    # candidates before re-entering the pool; after max_attempts failures it leaves the
    # pool permanently and is listed in digest.verification_failures. 0 = disabled.
    qdist_verification_max_attempts: int = 3
    qdist_verification_failure_cooldown: int = 50   # ≈ 2 curator periods
    # Channel-level breaker: after N consecutive infrastructure failures across requests
    # (missing matrices, runner exiting within seconds), stop consuming requests and warn
    # loudly instead of idling silently. After the fix, --resume retries queued requests.
    # 0 = disabled.
    qdist_verification_infra_breaker: int = 5

    # Literature search for researchers via external MCP servers, given to researchers
    # only (curator and worker stay offline). Independent of the offline skills_enabled.
    # Two sources, each switchable and combinable:
    #   1) arxiv-mcp-server (stdio, free, arXiv only, full texts available)
    #   2) Exa hosted MCP (http, semantic search + Exa Agent research; needs EXA_API_KEY)
    researcher_web_enabled: bool = True          # arXiv tools; false = not mounted
    arxiv_mcp_command: str = "arxiv-mcp-server"  # external stdio server command (change for uvx)
    arxiv_mcp_args: list = field(default_factory=list)   # extra CLI args (e.g. ["arxiv-mcp-server"] for uvx)
    arxiv_storage_path: str = ""                 # download dir; empty = ~/.arxiv-mcp-server/papers

    researcher_exa_enabled: bool = True          # Exa tools; warns and skips if EXA_API_KEY is unset
    exa_mcp_url: str = "https://mcp.exa.ai/mcp"  # Exa hosted MCP (remote http, no local install)
    exa_tools: str = ("web_search_exa,web_fetch_exa,web_search_advanced_exa,"
                      "agent_tools")            # appended as ?tools=; agent_tools enables the Exa Agent

    extras: dict = field(default_factory=dict)  # unrecognised keys from the TOML, kept verbatim

    # ------------------------------------------------------------------ #
    @classmethod
    def from_toml(cls, path: str) -> "SearchConfig":
        with open(path, "rb") as f:
            data = tomllib.load(f)
        flat: dict = {}
        for section in ("search", "scheduler", "triggers", "sandbox",
                        "llm", "agent", "eval", "skills"):
            flat.update(data.get(section) or {})
        return cls.from_dict(flat)

    @classmethod
    def from_dict(cls, data: dict) -> "SearchConfig":
        # A few aliases from short TOML keys to field names
        alias = {"timeout_s": "sandbox_timeout_s", "mem_mb": "sandbox_mem_mb",
                 "provider": "llm_provider", "config_path": "eval_config_path",
                 "seed": "rng_seed"}
        known = {f.name for f in fields(cls)}
        kwargs, extras = {}, {}
        for key, value in data.items():
            key = alias.get(key, key)
            if key in known and key != "extras":
                kwargs[key] = value
            else:
                extras[key] = value
        cfg = cls(**kwargs)
        cfg.extras = extras
        cfg.n_window = tuple(cfg.n_window)          # type: ignore[assignment]
        cfg.auto_parent_weights = tuple(
            int(x) for x in cfg.auto_parent_weights)      # type: ignore[assignment]
        cfg.auto_weight_quota = {
            int(w): float(q) for w, q in dict(cfg.auto_weight_quota).items()}
        if sum(cfg.auto_weight_quota.values()) > 1.0 + 1e-9:
            raise ValueError(f"auto_weight_quota sums to >1: {cfg.auto_weight_quota}")
        cfg.auto_level_hot = tuple(cfg.auto_level_hot)    # type: ignore[assignment]
        cfg.auto_level_cold = tuple(cfg.auto_level_cold)  # type: ignore[assignment]
        cfg.qdist_verification_components = tuple(
            cfg.qdist_verification_components)            # type: ignore[assignment]
        cfg.qdist_verification_seeds = tuple(
            int(x) for x in cfg.qdist_verification_seeds)  # type: ignore[assignment]
        cfg.agent_builtin_roles = tuple(
            str(x) for x in cfg.agent_builtin_roles)      # type: ignore[assignment]
        unknown = sorted(set(cfg.agent_builtin_roles) - {"worker", "curator", "researcher"})
        if unknown:
            raise ValueError(f"agent_builtin_roles has unknown roles: {unknown}")
        if cfg.experiment_mode not in ("full", "simple"):
            raise ValueError(
                "experiment_mode must be 'full' or 'simple', got "
                f"{cfg.experiment_mode!r}")
        if cfg.simple_scheduler not in ("fixed_rotation", "adaptive"):
            raise ValueError(
                "simple_scheduler must be 'fixed_rotation' or 'adaptive', got "
                f"{cfg.simple_scheduler!r}")
        return cfg

    def apply_overrides(self, overrides: dict) -> None:
        known = {f.name for f in fields(self)}
        for key, value in overrides.items():
            if key not in known:
                raise KeyError(f"unknown config key: {key}")
            cur = getattr(self, key)
            if isinstance(cur, tuple) and isinstance(value, (list, tuple)):
                value = tuple(value)
            setattr(self, key, value)

    def demo_profile(self) -> None:
        """Quick smoke-test profile: small block-length window, cheap scoring, small budget.
        Demo scores are not comparable with the full protocol; use only to check the pipeline."""
        self.n_window = (40, 400)
        self.t_min = 2
        self.t_max = 24
        self.scoring_backend = "cheap"
        self.max_candidates = min(self.max_candidates, 30)
        self.curator_every = 6
        self.council_every = 12
        self.contrastive_M = 6
        self.sandbox_timeout_s = min(self.sandbox_timeout_s, 90.0)
        self.group_order_cap = min(self.group_order_cap, 800)

    def to_dict(self) -> dict:
        out = {}
        for f_ in fields(self):
            v = getattr(self, f_.name)
            if isinstance(v, dict) and f_.name == "auto_weight_quota":
                v = {str(w): q for w, q in v.items()}     # JSON keys must be strings
            out[f_.name] = list(v) if isinstance(v, tuple) else v
        return out


def load_eval_config(path: str):
    """qec_score.Config for the full backend; package defaults if the file is missing."""
    from qec_score.config import Config
    if path and os.path.exists(path):
        return Config.from_toml(path)
    return Config()
