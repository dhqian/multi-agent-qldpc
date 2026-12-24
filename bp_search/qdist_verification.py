"""High-budget QDistEvol verification tasks dispatched by the Curator.

This pipeline is fully separate from the ordinary mutation Workers: its input is the
already saved matrix of a ``node_id + t``; a dedicated background runner calls the
resumable, multi-seed, two-component (X and Z) workflow of
``dist_tool/compute_distance_qdist.py`` and returns a distance upper bound whose logical
witness has been re-checked. This module only prepares/executes the tasks; writing back to
the GraphManager and rebuilding the Scheduler are still done by the main thread.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from bp_search.models import VerificationRequest
from bp_search.score_policy import overall_weight_of_row


PROFILE_NAME = "qdist_1m_xz_4seeds"
GLOBAL_TOP_K = 5
VERIFICATION_PROMPT_CAP = 60
BLOCKING_REQUEST_STATUSES = frozenset(
    {"queued", "running", "partial", "complete"})


def locate_matrix_artifact(matrices_dir: str | Path, node_id: str, t: int) -> Path | None:
    """Find the NPZ the Evaluator saved for node/t; with several jobs, take the newest file."""
    root = Path(matrices_dir) / str(node_id)
    matches = list(root.glob(f"*/code_t{int(t)}.npz"))
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime_ns)


def qdist_cli_path() -> Path:
    """Path of the QDist CLI script the runner calls (single source of truth for the startup check and _command)."""
    return Path(__file__).resolve().parents[1] / "dist_tool" / "compute_distance_qdist.py"


def verification_failure_stats(requests) -> dict[tuple[str, int], dict]:
    """Derive per-(node_id, t) failure records from the request ledger: {attempts,
    last_failed_at_count, last_error}. The ledger is appended in time order, so last_error
    is the error of the last failed record."""
    records = (requests.values() if isinstance(requests, dict) else requests) or []
    stats: dict[tuple[str, int], dict] = {}
    for req in records:
        if getattr(req, "profile", PROFILE_NAME) != PROFILE_NAME:
            continue
        if getattr(req, "status", "") != "failed":
            continue
        key = (str(req.node_id), int(req.t))
        entry = stats.setdefault(key, {
            "attempts": 0, "last_failed_at_count": None, "last_error": ""})
        entry["attempts"] += 1
        failed_at = getattr(req, "failed_at_count", None)
        if failed_at is not None and (entry["last_failed_at_count"] is None
                                      or int(failed_at) > entry["last_failed_at_count"]):
            entry["last_failed_at_count"] = int(failed_at)
        error = str(getattr(req, "error", "") or "")
        if error:
            entry["last_error"] = error
    return stats


def failed_verification_notes(requests, max_attempts: int) -> list[dict]:
    """List of (node, t) removed from the pool after repeated failures, injected into
    digest.verification_failures, so that the Researcher/Curator see "this one has failed N
    times, do not recommend it again" instead of rationally re-selecting the same top nodes
    every round."""
    if not max_attempts or int(max_attempts) <= 0:
        return []
    out: list[dict] = []
    for (node_id, t), stat in sorted(verification_failure_stats(requests).items()):
        if stat["attempts"] >= int(max_attempts):
            out.append({
                "node_id": node_id, "t": t,
                "failed_attempts": stat["attempts"],
                "last_error": stat["last_error"][:300],
                "note": ("removed from the verification pool after repeated "
                         "failures; do NOT recommend it again"),
            })
    return out


def build_candidate_pool(gm, scheduler, requests, matrices_dir: str | Path, *,
                         global_top_k: int = GLOBAL_TOP_K,
                         high_freq_parent_top_k: int = 5,
                         evaluated_count: int | None = None,
                         max_attempts: int = 0,
                         failure_cooldown: int = 0) -> list[dict]:
    """Deterministically build the eligible verification candidate pool shared by the Curator and Researcher.

    The sources are the union of the global credible_F top-k, all MAP niche champions, and
    the top-k by cumulative parent dispatch count ``Scheduler.lineage[node_id]["N"]``. Only
    the current champion_t of each node is taken; rows that are exact, already have a 10^6
    request, are unscored or have no persisted matrix are excluded here.

    Failure back-off (disabled when max_attempts and failure_cooldown are both 0): a
    (node, t) with >= max_attempts accumulated failures leaves the pool permanently; one
    whose last failure was fewer than failure_cooldown processed candidates ago (counted by
    evaluated_count) is held out during the cool-down.
    """
    # Codes outside the overall_weight domain earn no credit and take no 10^6 verification
    # slot (the default in_weight_domain is always true).
    in_domain = getattr(gm, "in_weight_domain", lambda node: True)
    evaluated = [
        node for node in gm.evaluated_nodes()
        if node.evaluation and not node.evaluation.failure_reason
        and in_domain(node)
    ]
    evaluated.sort(key=lambda node: (-float(gm.credible_F(node)), node.id))

    roles: dict[str, set[str]] = {}
    for node in evaluated[:max(0, int(global_top_k))]:
        roles.setdefault(node.id, set()).add("global_top5")

    niches_by_node: dict[str, list[list]] = {}
    for niche, elite in gm.elites.items():
        node_id = str(elite[0])
        if node_id in gm.nodes and not in_domain(gm.nodes[node_id]):
            continue
        roles.setdefault(node_id, set()).add("map_champion")
        niches_by_node.setdefault(node_id, []).append(list(niche))

    lineage = getattr(scheduler, "lineage", {}) or {}
    frequent: list[tuple[int, float, str]] = []
    for node in evaluated:
        try:
            count = int((lineage.get(node.id) or {}).get("N") or 0)
        except (TypeError, ValueError):
            count = 0
        if count > 0:
            frequent.append((count, float(gm.credible_F(node)), node.id))
    frequent.sort(key=lambda item: (-item[0], -item[1], item[2]))
    for _count, _cf, node_id in frequent[:max(0, int(high_freq_parent_top_k))]:
        roles.setdefault(node_id, set()).add("high_frequency_parent")

    records = (requests.values() if isinstance(requests, dict) else requests) or []
    blocked = {
        (str(req.node_id), int(req.t))
        for req in records
        if getattr(req, "profile", PROFILE_NAME) == PROFILE_NAME
        and getattr(req, "status", "") in BLOCKING_REQUEST_STATUSES
    }
    fail_stats = (verification_failure_stats(records)
                  if (max_attempts or failure_cooldown) else {})

    out: list[dict] = []
    for node_id, node_roles in roles.items():
        node = gm.nodes.get(node_id)
        ev = node.evaluation if node else None
        if not node or not ev or ev.champion_t is None:
            continue
        t = int(ev.champion_t)
        row = next((item for item in ev.per_t
                    if item.get("t") == t and item.get("scored")), None)
        if row is None or (node_id, t) in blocked:
            continue
        stat = fail_stats.get((node_id, t))
        if stat is not None:
            if max_attempts and stat["attempts"] >= int(max_attempts):
                continue                    # removed after repeated failures (flagged separately in the digest)
            last = stat["last_failed_at_count"]
            if (failure_cooldown and evaluated_count is not None
                    and last is not None
                    and int(evaluated_count) - int(last) < int(failure_cooldown)):
                continue                    # cooling down; returns to the pool after N candidates
        source = str(row.get("d_source") or "")
        if source in {"exact_proven", "qdistevol_upper_1m"}:
            continue
        if locate_matrix_artifact(matrices_dir, node_id, t) is None:
            continue
        try:
            parent_count = int((lineage.get(node_id) or {}).get("N") or 0)
        except (TypeError, ValueError):
            parent_count = 0
        out.append({
            "node_id": node_id,
            "t": t,
            "n": row.get("n"),
            "k": row.get("k"),
            "d_current": row.get("d_probe"),
            "distance_source": source,
            "credible_F": round(float(gm.credible_F(node)), 6),
            "raw_F": round(float(node.F), 6),
            "roles": sorted(node_roles),
            "map_niches": sorted(niches_by_node.get(node_id, []),
                                  key=lambda value: repr(value)),
            "parent_dispatch_count": parent_count,
        })
    out.sort(key=lambda item: (-float(item["credible_F"]), item["node_id"],
                               int(item["t"])))
    return out


def _prompt_axes(gm, item: dict) -> dict:
    """Add the authoritative structural axes for the verification prompt window; does not change the full eligible pool."""
    node = gm.nodes.get(str(item.get("node_id") or ""))
    ev = node.evaluation if node else None
    t = int(item.get("t") or 0)
    row = (next((candidate for candidate in (ev.per_t if ev else [])
                 if candidate.get("t") == t and candidate.get("scored")), None)
           if ev else None) or {}
    tags = set(node.tags if node else [])
    k_schema = ("K:trivial" if "K:trivial" in tags else
                "non_normal_K" if "non_normal_K" in tags else
                "normal_K" if "normal_K" in tags else
                "mixed_normal_K" if "mixed_normal_K" in tags else "?")
    n, k = row.get("n"), row.get("k")
    rate = (float(k) / float(n)) if n and k is not None else 0.0
    rate_bin = min(int(rate / 0.05 + 1e-9), 4) * 0.05
    return {
        "family_id": (node.family_id if node else ""),
        "overall_weight": overall_weight_of_row(row),
        "k_schema": k_schema,
        "rate_bin": round(rate_bin, 2),
    }


def build_candidate_window(pool: list[dict], gm, *,
                           since_count: int = 0,
                           rotation_index: int = 0,
                           cap: int = VERIFICATION_PROMPT_CAP) -> list[dict]:
    """Turn the full eligible verification pool into a stratified, rotating allow-list visible for one round.

    Always kept: the global top scores, the frontier of each actual weight, frequent parents
    and recent candidates; the remaining slots rotate through a deterministic sequence
    stratified by ``(weight, K, rate)``. The caller still keeps the full pool; this function
    only controls which node/t the prompt may pick in this round.
    """
    limit = max(0, int(cap))
    if limit == 0 or not pool:
        return []

    enriched = []
    for original in pool:
        row = dict(original)
        row.update(_prompt_axes(gm, row))
        # the actual axes above replace the collapsed niche tuple in the prompt view.
        row.pop("map_niches", None)
        enriched.append(row)
    if len(enriched) <= limit:
        for row in enriched:
            row["window_reasons"] = ["all"]
        return enriched

    selected: dict[tuple[str, int], dict] = {}

    def add(row: dict, reason: str) -> None:
        key = (str(row.get("node_id") or ""), int(row.get("t") or 0))
        if key in selected:
            reasons = selected[key]["window_reasons"]
            if reason not in reasons:
                reasons.append(reason)
            return
        if len(selected) >= limit:
            return
        copied = dict(row)
        copied["window_reasons"] = [reason]
        selected[key] = copied

    # exploitation: the current top credible scores are always visible.
    for row in enriched[:15]:
        add(row, "top")

    # weight fairness: at most two slots per weight 4..10, preferring distinct (K, rate, family).
    for weight in range(4, 11):
        candidates = [row for row in enriched
                      if row.get("overall_weight") == weight]
        seen_axes = set()
        kept = 0
        for row in candidates:
            axes = (row.get("k_schema"), row.get("rate_bin"),
                    row.get("family_id"))
            if axes in seen_axes:
                continue
            seen_axes.add(axes)
            add(row, f"w{weight}")
            kept += 1
            if kept >= 2:
                break

    # scheduling influence: unverified candidates that are frequently used as parents stay visible.
    frequent = sorted(enriched,
                      key=lambda row: (-int(row.get("parent_dispatch_count") or 0),
                                       -float(row.get("credible_F") or 0.0),
                                       str(row.get("node_id") or "")))
    for row in [item for item in frequent
                if int(item.get("parent_dispatch_count") or 0) > 0][:5]:
        add(row, "parent")

    # new candidates need not wait for a full rotation.
    start = max(0, int(since_count))
    recent_ids = set(getattr(gm, "eval_order", [])[start:])
    recent = [row for row in enriched if row.get("node_id") in recent_ids]
    for row in recent[:10]:
        add(row, "recent")

    remaining = [row for row in enriched
                 if (str(row.get("node_id") or ""),
                     int(row.get("t") or 0)) not in selected]
    if remaining and len(selected) < limit:
        # round-robin across structural buckets, then rotate the whole sequence by the slow cycle index.
        buckets: dict[tuple, list[dict]] = {}
        for row in remaining:
            key = (row.get("overall_weight"), row.get("k_schema"),
                   row.get("rate_bin"))
            buckets.setdefault(key, []).append(row)
        interleaved: list[dict] = []
        keys = sorted(buckets, key=repr)
        depth = max((len(items) for items in buckets.values()), default=0)
        for index in range(depth):
            for key in keys:
                if index < len(buckets[key]):
                    interleaved.append(buckets[key][index])
        slots = limit - len(selected)
        offset = (max(0, int(rotation_index)) * max(1, slots)) % len(interleaved)
        rotated = interleaved[offset:] + interleaved[:offset]
        for row in rotated[:slots]:
            add(row, "rotate")

    return list(selected.values())


def matrix_hash(path: str | Path) -> str:
    """CSS matrix hash, identical to the one used by dist_tool and the evidence manifest."""
    from dist_tool.compute_distance import _code_hash, as_gf2
    with np.load(path, allow_pickle=False) as data:
        return _code_hash(as_gf2(data["Hx"]), as_gf2(data["Hz"]))


def prepare_request(request: VerificationRequest, run_dir: str | Path,
                    matrices_dir: str | Path) -> VerificationRequest:
    """Resolve and pin the matrix path/hash, so that after a resume the request can be confirmed to point at the same matrix."""
    path = locate_matrix_artifact(matrices_dir, request.node_id, request.t)
    if path is None:
        raise FileNotFoundError(
            f"matrix artifact missing for {request.node_id} t={request.t}")
    request.matrix_hash = matrix_hash(path)
    request.matrix_relpath = os.path.relpath(path, start=run_dir).replace("\\", "/")
    request.updated_at = time.time()
    return request


def _command(request: VerificationRequest, cfg, run_dir: Path,
             codes_dir: Path, results_dir: Path) -> list[str]:
    script = qdist_cli_path()
    target = f"{request.node_id}_t{int(request.t)}"
    return [
        sys.executable, str(script), target,
        "--codes-dir", str(codes_dir),
        "--out-dir", str(results_dir),
        "--iter-count", str(int(cfg.qdist_verification_iter_count)),
        "--gen-count", str(int(cfg.qdist_verification_gen_count)),
        "--components", *[str(x) for x in cfg.qdist_verification_components],
        "--seeds", *[str(int(x)) for x in cfg.qdist_verification_seeds],
        "--max-workers", str(int(cfg.qdist_verification_max_workers)),
        "--max-minwords", str(int(cfg.qdist_verification_max_minwords)),
    ]


def _summary_errors(summary: dict, cfg, actual_hash: str) -> list[str]:
    """Reject stale files / wrong profiles; only a witness summary that exactly matches this request may be written back."""
    expected_components = [str(x) for x in cfg.qdist_verification_components]
    expected_seeds = [int(x) for x in cfg.qdist_verification_seeds]
    checks = {
        "method": (summary.get("method"), "QDistEvol"),
        "matrix_hash": (summary.get("matrix_hash"), actual_hash),
        "iter_count_per_seed": (
            summary.get("iter_count_per_seed"),
            int(cfg.qdist_verification_iter_count)),
        "gen_count": (summary.get("gen_count"),
                      int(cfg.qdist_verification_gen_count)),
        "max_minwords": (summary.get("max_minwords"),
                         int(cfg.qdist_verification_max_minwords)),
        "components": (summary.get("components"), expected_components),
        "seeds": (summary.get("seeds"), expected_seeds),
        "planned_jobs": (
            summary.get("planned_jobs"),
            len(expected_components) * len(expected_seeds)),
    }
    errors = [
        f"{key}: got {got!r}, expected {expected!r}"
        for key, (got, expected) in checks.items()
        if got != expected
    ]
    try:
        valid_jobs = int(summary.get("valid_jobs"))
    except (TypeError, ValueError):
        errors.append(f"valid_jobs: invalid {summary.get('valid_jobs')!r}")
        valid_jobs = -1
    planned_jobs = len(expected_components) * len(expected_seeds)
    if valid_jobs < 0 or valid_jobs > planned_jobs:
        errors.append(f"valid_jobs: got {valid_jobs}, expected 0..{planned_jobs}")
    if summary.get("complete") and valid_jobs != planned_jobs:
        errors.append(
            f"complete=true but valid_jobs={valid_jobs}/{planned_jobs}")
    d_upper = summary.get("d_upper")
    if d_upper is not None:
        try:
            if int(d_upper) <= 0:
                errors.append(f"d_upper: expected positive integer, got {d_upper!r}")
        except (TypeError, ValueError):
            errors.append(f"d_upper: invalid {d_upper!r}")
    return errors


def run_request(request: VerificationRequest, cfg, run_dir: str | Path) -> dict:
    """Execute one request synchronously; the caller is usually a separate SearchRun daemon thread."""
    # SearchRun is commonly launched with a relative run directory (for example
    # ``runs/discovery``).  The QDist CLI intentionally resolves a relative
    # ``--codes-dir`` against ``dist_tool/``, so forwarding that relative path
    # makes it look under ``dist_tool/runs/...`` instead of the real run.  Keep
    # every path crossing the subprocess boundary absolute.
    root = Path(run_dir).resolve()
    artifact = (root / request.matrix_relpath).resolve()
    if not artifact.exists():
        return {"status": "failed", "error": f"matrix artifact missing: {artifact}"}
    actual_hash = matrix_hash(artifact)
    if request.matrix_hash and actual_hash != request.matrix_hash:
        return {"status": "failed", "error": "matrix hash changed before verification"}

    base = root / "qdist_verifications"
    codes_dir = base / "codes"
    results_dir = base / "results"
    codes_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    target = f"{request.node_id}_t{int(request.t)}"
    staged = codes_dir / f"{target}.npz"
    if not staged.exists() or matrix_hash(staged) != actual_hash:
        shutil.copy2(artifact, staged)

    cmd = _command(request, cfg, root, codes_dir, results_dir)
    started = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False)
    except Exception as exc:  # noqa: BLE001 — a failed background verification must not interrupt the search
        return {
            "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:2000],
            "elapsed_seconds": round(time.time() - started, 3),
        }

    result_path = results_dir / target / "result.json"
    if not result_path.exists():
        return {
            "status": "failed",
            "error": (f"qdist runner exit={proc.returncode}; "
                      f"stderr={proc.stderr[-1200:]}")[:2000],
            "stdout_tail": proc.stdout[-1200:],
            "elapsed_seconds": round(time.time() - started, 3),
        }
    try:
        summary = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "failed", "error": f"invalid qdist result: {exc}",
            "result_path": os.path.relpath(result_path, root).replace("\\", "/"),
            "elapsed_seconds": round(time.time() - started, 3),
        }
    summary_errors = _summary_errors(summary, cfg, actual_hash)
    if summary_errors:
        return {
            "status": "failed",
            "error": "qdist result/profile mismatch: " + "; ".join(summary_errors),
            "result_path": os.path.relpath(result_path, root).replace("\\", "/"),
            "runner_exit_code": proc.returncode,
            "stdout_tail": proc.stdout[-1200:],
            "stderr_tail": proc.stderr[-1200:],
            "elapsed_seconds": round(time.time() - started, 3),
        }

    status = "complete" if summary.get("complete") else (
        "partial" if summary.get("d_upper") is not None else "failed")
    return {
        "status": status,
        "profile": PROFILE_NAME,
        "d_upper": summary.get("d_upper"),
        "upper_bounds": summary.get("upper_bounds") or {},
        "matrix_hash": summary.get("matrix_hash") or actual_hash,
        "complete": bool(summary.get("complete")),
        "valid_jobs": int(summary.get("valid_jobs") or 0),
        "planned_jobs": int(summary.get("planned_jobs") or 0),
        "iter_count_per_seed": int(summary.get("iter_count_per_seed")
                                   or cfg.qdist_verification_iter_count),
        "gen_count": int(summary.get("gen_count")
                         or cfg.qdist_verification_gen_count),
        "components": list(summary.get("components")
                           or cfg.qdist_verification_components),
        "seeds": list(summary.get("seeds") or cfg.qdist_verification_seeds),
        "witness_valid": summary.get("d_upper") is not None,
        "result_path": os.path.relpath(result_path, root).replace("\\", "/"),
        "runner_exit_code": proc.returncode,
        "stdout_tail": proc.stdout[-1200:],
        "stderr_tail": proc.stderr[-1200:],
        "elapsed_seconds": round(time.time() - started, 3),
    }
