"""Immutable manifest and hard preflight for the formal controlled-comparison runs.

The two arms of the comparison (Methods, "Controlled full-system comparison") are
``complete`` (experiment_mode = full) and ``simplified`` (experiment_mode = simple).
Their frozen configurations differ only in ``campaign`` and ``experiment_mode``; every
other protocol value is pinned in COMPARISON_PROTOCOL and checked before launch, and
each run writes one immutable run_manifest.json with the effective configuration,
seed catalog, source-file hashes and package versions.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path

from bp_search.config import SearchConfig
from bp_search.public_seed_matrices import public_seed_artifacts
from bp_search.seeds import active_seed_catalog, set_seeds_set


ROOT = Path(__file__).resolve().parents[1]
COMPARISON_FROZEN_CONFIGS = {
    "complete": (
        ROOT / "configs" / "comparison_complete.toml",
        "831df2efdf44cd787fca28b2a307b252b0006a920a5777aee1564a5a74465acc",
    ),
    "simplified": (
        ROOT / "configs" / "comparison_simplified.toml",
        "f2cc0092f1eb06f04fb2197104994d7cf1255ae7748951cba90f65c54552bd4e",
    ),
}
COMPARISON_MODES = {"complete": "full", "simplified": "simple"}
# The three pre-registered paired scheduler seeds (one paired run each).
COMPARISON_RNG_SEEDS = (42, 43, 44)
# Protocol shared by both arms. The arms differ only in campaign and experiment_mode:
# the simplified system has no curator, researcher council or persistent lessons and
# uses the same adaptive scheduler (simple_scheduler = adaptive).
COMPARISON_PROTOCOL = {
    "parallelism": 4,
    "max_candidates": 305,
    "simple_scheduler": "adaptive",
    "max_hours": 120.0,
    "t_min": 1,
    "t_max": 500,
    "group_order_cap": 20_000,
    "n_window": (40, 400),
    "K_rate": 3,
    "score_parallelism": 12,
    "require_beyond_lp": False,
    "seeds_set": "public",
    "seed_lessons_path": "",
    "auto_parent_weights": (6, 7, 8, 9, 10),
    "scoring_backend": "full",
    "formal_one_shot": True,
    "worker_model": "claude-sonnet-5",
    "worker_effort": "high",
    "curator_model": "claude-fable-5",
    "curator_effort": "high",
    "researcher_model": "claude-fable-5",
    "researcher_effort": "max",
    "worker_max_turns": 40,
    "researcher_max_turns": 60,
    "curator_max_turns": 40,
    "worker_max_budget_usd": 6.0,
    "researcher_max_budget_usd": 40.0,
    "curator_max_budget_usd": 40.0,
    "agent_wall_timeout_s": 7200.0,
    "worker_wall_timeout_s": 7200.0,
    "eval_config_path": "config.toml",
    "researcher_web_enabled": False,
    "researcher_exa_enabled": False,
    "curator_every": 25,
    "council_every": 50,
    "council_stall": 8,
    "council_keep": 5,
    "validation_budget": 0.10,
    "idea_match_patience": 20,
    "auto_weight_floor_eps": 0.3,
    "anneal": True,
    "softmax_tau_start": 0.6,
    "softmax_tau": 0.3,
    "auto_parent_cov_bonus": 0.5,
    "succession_barren": 4,
    "succession_min_cf_ratio": 0.3,
    "auto_level_hot": (0.3333, 0.3333, 0.1667, 0.1667),
    "auto_level_cold": (0.50, 0.30, 0.08, 0.12),
    "credible_d_sqrt_n_ratio": 1.3,
    "escalate_incredible_distance": True,
    "escalation_qdistevol_iters": 100_000,
    "escalation_qdistevol_gencount": 2000,
    "qdist_verification_enabled": True,
    "qdist_verification_requests_per_curator": 1,
    "qdist_verification_iter_count": 1_000_000,
    "qdist_verification_gen_count": 10_000,
    "qdist_verification_components": ("X", "Z"),
    "qdist_verification_seeds": (1001, 1002, 1003, 1004),
    "qdist_verification_max_attempts": 3,
    "qdist_verification_failure_cooldown": 50,
    "qdist_verification_max_workers": 8,
    "qdist_verification_parallel_requests": 3,
    # Weight-class objective on; no absolute distance cap, dispatch quotas or kpush.
    # Built-in tools for the curator and researchers only, without network access.
    "weight_class_objective": True,
    "score_d_cap": 0.0,
    "auto_weight_quota": {},
    "kpush_enabled": False,
    "agent_builtin_tools": True,
    "agent_builtin_roles": ("curator", "researcher"),
    "agent_builtin_web": False,
}
# Evaluator protocol (config.toml, part of the source snapshot): w <= 10, ordinary
# QDistEvol probes 1e4 / 1000, exact BLISS deduplication.
COMPARISON_EVAL = {
    "max_overall_weight": 10,
    "cd_qdistevol_iters": 10_000,
    "cd_qdistevol_gencount": 1000,
    "novelty_bliss_dedup": True,
}
# Pinned runtime of the comparison runs (also in requirements.txt). Scores and agent
# behaviour can change with these versions, so a formal launch refuses any other.
COMPARISON_PINNED_DEPENDENCIES = {
    "numpy": "2.4.6",
    "scipy": "1.18.0",
    "igraph": "1.0.0",
    "ldpc": "2.4.1",
    "codedistance": "0.0.8",
    "claude-agent-sdk": "0.2.160",
}
COMPARISON_PYTHON = (3, 12)


def formal_campaign(cfg: SearchConfig) -> str:
    """Formal comparison arm of a configuration ("complete" or "simplified")."""
    return cfg.campaign


def _canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), default=str).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_seed_lessons_path(path: str | Path) -> Path:
    """Resolve repository inputs independently of the launcher's cwd."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = ROOT / resolved
    return resolved.resolve()


def seed_lessons_snapshot(path: str | Path) -> dict | None:
    """Validate and content-address the optional startup lesson prior."""
    if not str(path or "").strip():
        return None
    resolved = resolve_seed_lessons_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"seed lessons file missing: {resolved}")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid seed lessons JSON {resolved}: {exc}") from exc
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise ValueError(
            f"seed lessons must be a JSON list of objects: {resolved}"
        )
    try:
        display_path = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        display_path = str(resolved)
    statuses: dict[str, int] = {}
    for item in raw:
        status = str(item.get("status") or "hypothesis")
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "path": display_path,
        "sha256": sha256_file(resolved),
        "count": len(raw),
        "statuses": statuses,
    }


def _source_snapshot() -> tuple[list[dict], str]:
    paths = [ROOT / "run_search.py", ROOT / "config.toml"]
    for directory in ("bp_search", "families", "qec_score"):
        paths.extend(sorted((ROOT / directory).rglob("*.py")))
    paths.append(ROOT / "dist_tool" / "compute_distance_qdist.py")
    records = []
    for path in paths:
        if path.is_file():
            records.append({
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(path),
            })
    return records, hashlib.sha256(_canonical(records)).hexdigest()


def _git_snapshot() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8").strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    status = run("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "commit": run("rev-parse", "HEAD") or None,
        "dirty": bool(status),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


def _dependency_versions() -> dict[str, str | None]:
    out = {}
    for package in ("numpy", "scipy", "igraph", "ldpc",
                    "codedistance", "claude-agent-sdk", "numba", "ortools",
                    "arxiv-mcp-server"):
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[package] = None
    try:        # the SDK always spawns its bundled CLI; its version decides model support
        from claude_agent_sdk._cli_version import __cli_version__
        out["claude-code-cli (bundled)"] = __cli_version__
    except ImportError:
        out["claude-code-cli (bundled)"] = None
    return out


def validate_formal_comparison_config(cfg: SearchConfig) -> None:
    # The controlled comparison (Methods): five public seeds, no seeded lessons, 300
    # new candidates, Sonnet 5 workers (MCP tools only), Fable 5 curator and
    # researchers with offline built-in tools, weight-class objective, no web access
    # for any role, one 1e6 verification per 25-candidate checkpoint. "complete" runs
    # the complete system, "simplified" the simplified one (same adaptive scheduler,
    # no curator, council or lessons).
    label = cfg.campaign.capitalize() or "comparison"
    errors = []
    if cfg.campaign not in COMPARISON_MODES:
        errors.append(f"campaign={cfg.campaign!r}, expected one of "
                      f"{sorted(COMPARISON_MODES)}")
    elif cfg.experiment_mode != COMPARISON_MODES[cfg.campaign]:
        errors.append(f"experiment_mode={cfg.experiment_mode!r}, expected "
                      f"{COMPARISON_MODES[cfg.campaign]!r}")
    for key, wanted in COMPARISON_PROTOCOL.items():
        actual = getattr(cfg, key)
        if isinstance(actual, list):
            actual = tuple(actual)
        if actual != wanted:
            errors.append(f"{key}={actual!r}, expected {wanted!r}")
    if cfg.rng_seed not in COMPARISON_RNG_SEEDS:
        errors.append(f"rng_seed={cfg.rng_seed!r}, expected one of "
                      f"{', '.join(map(str, COMPARISON_RNG_SEEDS))} "
                      "(launch with --set rng_seed=...)")
    from bp_search.config import load_eval_config
    eval_path = Path(cfg.eval_config_path)
    if not eval_path.is_absolute():
        eval_path = ROOT / eval_path
    if not eval_path.is_file():
        errors.append(f"eval config missing: {eval_path}")
    else:
        eval_cfg = load_eval_config(str(eval_path))
        errors += [f"eval {key}={getattr(eval_cfg, key, None)!r}, expected {wanted!r}"
                   for key, wanted in COMPARISON_EVAL.items()
                   if getattr(eval_cfg, key, None) != wanted]
    if errors:
        raise ValueError(f"formal {label} preflight failed: " + "; ".join(errors))


def check_comparison_dependencies(label: str) -> None:
    """Refuse a formal launch unless Python and the pinned packages match exactly."""
    errors = []
    if tuple(sys.version_info[:2]) != COMPARISON_PYTHON:
        errors.append(f"python {sys.version_info[0]}.{sys.version_info[1]}, "
                      f"expected {COMPARISON_PYTHON[0]}.{COMPARISON_PYTHON[1]}")
    actual = _dependency_versions()
    for package, wanted in COMPARISON_PINNED_DEPENDENCIES.items():
        if actual.get(package) != wanted:
            errors.append(f"{package}=={actual.get(package)}, expected {wanted}")
    if errors:
        raise ValueError(f"formal {label} preflight failed (pinned versions, see "
                         "requirements.txt): " + "; ".join(errors))


def write_immutable_manifest(cfg: SearchConfig, run_dir: str | Path, *,
                             config_path: str | Path,
                             invocation: dict) -> Path:
    """Create exactly one run_manifest.json using exclusive file creation."""
    campaign = formal_campaign(cfg)
    if campaign not in COMPARISON_MODES:
        raise ValueError(
            "formal one-shot runs are defined only for the comparison arms "
            f"{sorted(COMPARISON_MODES)}; got campaign={campaign!r}")
    label = campaign.capitalize()
    validate_formal_comparison_config(cfg)
    check_comparison_dependencies(label)
    from bp_search.llm.agent_client import check_agent_runtime
    try:
        check_agent_runtime(cfg.agent_builtin_tools)
    except RuntimeError as exc:
        raise ValueError(f"formal {label} preflight failed: {exc}") from exc
    frozen_path, frozen_hash = COMPARISON_FROZEN_CONFIGS[campaign]
    required_seed_count = 5
    artifact_provider = public_seed_artifacts
    set_seeds_set(cfg.seeds_set)
    seeds = active_seed_catalog()
    if len(seeds) != required_seed_count:
        raise ValueError(
            f"formal {campaign} requires {required_seed_count} seeds, got {len(seeds)}"
        )

    cfg_path = Path(config_path).resolve()
    if cfg_path != frozen_path.resolve():
        raise ValueError(
            f"formal {campaign} {cfg.experiment_mode!r} mode must use the frozen "
            f"config {frozen_path}, got {cfg_path}")
    if not cfg_path.is_file() or sha256_file(cfg_path) != frozen_hash:
        raise ValueError(
            f"frozen {campaign} config hash mismatch for {cfg_path}; rerun "
            "preregistration and preflight before changing the protocol")

    lessons_record = seed_lessons_snapshot(cfg.seed_lessons_path)

    run_path = Path(run_dir).resolve()
    if run_path.exists() and any(run_path.iterdir()):
        raise FileExistsError(
            f"formal one-shot run directory is not empty: {run_path}; "
            "use a fresh directory")
    run_path.mkdir(parents=True, exist_ok=True)

    source_files, source_hash = _source_snapshot()
    artifact_records = []
    for name, path in sorted(artifact_provider().items()):
        if not path.is_file():
            raise FileNotFoundError(f"public seed artifact missing: {path}")
        artifact_records.append({
            "name": name,
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(path),
        })
    config_record = ({"path": str(cfg_path), "sha256": sha256_file(cfg_path)}
                     if cfg_path.is_file() else {"path": str(cfg_path), "sha256": None})
    effective = cfg.to_dict()
    seed_blob_hash = hashlib.sha256(_canonical(seeds)).hexdigest()
    manifest = {
        "schema_version": 1,
        "run_id": campaign + "-" + uuid.uuid4().hex,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "immutable": True,
        "experiment_mode": cfg.experiment_mode,
        "formal_one_shot": True,
        "external_monitor_policy": (
            "no tool may send messages to a live agent session; read-only process/file "
            "inspection is allowed; any injected session message invalidates the run"),
        "invocation": dict(invocation),
        "config_source": config_record,
        "effective_config": effective,
        "effective_config_sha256": hashlib.sha256(_canonical(effective)).hexdigest(),
        "seed_lessons": lessons_record,
        "seed_catalog": seeds,
        "seed_catalog_sha256": seed_blob_hash,
        "public_seed_artifacts": artifact_records,
        "source_files": source_files,
        "source_tree_sha256": source_hash,
        "git": _git_snapshot(),
        "runtime": {
            "python_executable": sys.executable,
            "python_version": sys.version,
            "platform": platform.platform(),
            "cwd": os.getcwd(),
            "dependencies": _dependency_versions(),
        },
    }
    path = run_path / "run_manifest.json"
    with open(path, "x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path
