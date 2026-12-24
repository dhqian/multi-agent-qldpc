#!/usr/bin/env python
"""Parallel, resumable QDistEvol upper-bound search for one CSS code.

Edit CONFIG below, then run

    python compute_distance_qdist.py node-538291e3fec9_t7

The input is codes/<code>.npz with binary arrays Hx and Hz.  Each configured
(component, seed) pair is an independent QDistEvol job.  Every returned word is
checked directly against the CSS matrices before it can contribute to d_upper.
"""
from __future__ import annotations

# =============================================================================
# CONFIG -- edit this block directly; no separate config file is needed.
# =============================================================================
CONFIG = {
    # Input/output paths are relative to this script unless absolute.
    "codes_dir": "codes",
    "out_dir": "qdist_results",
    "target": "",  # CLI target overrides this value.

    # QDistEvol budget PER (component, seed) job.
    "iter_count": 1_000_000,
    "gen_count": 10_000,

    # Default: four independent seeds for X and four for Z, all run to the end.
    "components": ["X", "Z"],
    "seeds": [1001, 1002, 1003, 1004],
    "max_workers": 4,

    # QDistEvol can retain many tied minimum words.  One is enough for a valid
    # upper-bound witness and avoids excessive memory use at iter_count=10^6.
    "max_minwords": 1,

    # Reuse only task results whose matrix hash and all QDist parameters match.
    "resume": True,
}
# =============================================================================

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "1.0.0"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import compute_distance as common  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, path)


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _log(message: str, out_dir: Path) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "log.txt").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _resolved_config(args: argparse.Namespace) -> dict:
    cfg = dict(CONFIG)
    cfg["components"] = list(CONFIG["components"])
    cfg["seeds"] = list(CONFIG["seeds"])
    if args.codes_dir:
        cfg["codes_dir"] = args.codes_dir
    if args.out_dir:
        cfg["out_dir"] = str(Path(args.out_dir).resolve())
    elif not Path(cfg["out_dir"]).is_absolute():
        cfg["out_dir"] = str((SCRIPT_DIR / cfg["out_dir"]).resolve())
    if args.iter_count is not None:
        cfg["iter_count"] = args.iter_count
    if args.gen_count is not None:
        cfg["gen_count"] = args.gen_count
    if args.components:
        cfg["components"] = list(args.components)
    if args.seeds:
        cfg["seeds"] = list(args.seeds)
    if args.max_workers is not None:
        cfg["max_workers"] = args.max_workers
    if args.max_minwords is not None:
        cfg["max_minwords"] = args.max_minwords
    if not Path(cfg["codes_dir"]).is_absolute():
        cfg["codes_dir"] = str((SCRIPT_DIR / cfg["codes_dir"]).resolve())
    if args.no_resume:
        cfg["resume"] = False
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict) -> None:
    if int(cfg["iter_count"]) <= 0 or int(cfg["gen_count"]) <= 0:
        raise ValueError("iter_count and gen_count must be positive")
    if int(cfg["iter_count"]) % int(cfg["gen_count"]) != 0:
        raise ValueError("iter_count must be divisible by gen_count")
    components = cfg.get("components")
    if not components or len(set(components)) != len(components):
        raise ValueError("components must be a non-empty list without duplicates")
    if any(component not in {"X", "Z"} for component in components):
        raise ValueError("components may contain only 'X' and 'Z'")
    seeds = cfg.get("seeds")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list without duplicates")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("every seed must be an integer")
    if int(cfg["max_workers"]) <= 0:
        raise ValueError("max_workers must be positive")
    if int(cfg["max_minwords"]) < 0:
        raise ValueError("max_minwords must be >= 0 (0 disables the memory bound)")


def _ensure_numba_legacy_aliases() -> None:
    """Compatibility for codedistance 0.0.8 with Numba + NumPy 1.x.

    codedistance uses ``numba.bool`` in JIT signatures.  Recent Numba releases
    expose the same type as ``numba.bool_`` when running with NumPy 1.x.
    """
    import numba as nb

    if not hasattr(nb, "bool") and hasattr(nb, "bool_"):
        nb.bool = nb.bool_


def _check_qdist_runtime() -> None:
    try:
        _ensure_numba_legacy_aliases()
        from codedistance.distance import CSScodeDistance  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "cannot import codedistance.distance; install it with "
            "`python -m pip install codedistance==0.0.8 numba`. "
            f"Original import error: {type(exc).__name__}: {exc}"
        ) from exc


def bounded_mw_update_factory(max_minwords: int):
    """Bound tied-word retention without changing the best word or its weight."""

    def bounded_mw_update(w, min_rows, best=None, min_words=None, min_word_count=None):
        if best is None or w < best[0]:
            best = (w, min_rows[0])
            min_words = {}
            min_word_count = 0
        if min_words is None:
            min_words = {}
        if min_word_count is None:
            min_word_count = 0
        min_word_count += len(min_rows)
        for logical in min_rows:
            key = tuple(logical)
            if key in min_words:
                min_words[key] += 1
            elif len(min_words) < max_minwords:
                min_words[key] = 1
        n_exp = min_word_count / max(1, len(min_words))
        p_err = np.exp(-n_exp)
        return best, min_words, min_word_count, n_exp, p_err

    return bounded_mw_update


def _job_signature(cfg: dict) -> str:
    return (f"i{int(cfg['iter_count'])}_g{int(cfg['gen_count'])}"
            f"_m{int(cfg['max_minwords'])}")


def _job_dir(out_dir: Path, cfg: dict, component: str, seed: int) -> Path:
    return out_dir / "runs" / _job_signature(cfg) / component / f"seed_{seed}"


def _run_one(job: dict) -> dict:
    """Worker entry point.  One process owns one QDistEvol call."""
    out_dir = Path(job["job_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = out_dir / "stdout.log"
    stderr_path = out_dir / "stderr.log"
    started = _utc_now()
    start_clock = time.perf_counter()
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout_handle, \
                stderr_path.open("w", encoding="utf-8") as stderr_handle, \
                contextlib.redirect_stdout(stdout_handle), \
                contextlib.redirect_stderr(stderr_handle):
            _ensure_numba_legacy_aliases()
            from codedistance import distance as qdist_module
            from codedistance.distance import CSScodeDistance

            with np.load(job["code_path"], allow_pickle=False) as data:
                hx = common.as_gf2(data["Hx"])
                hz = common.as_gf2(data["Hz"])
            params = {
                "iterCount": int(job["iter_count"]),
                "genCount": int(job["gen_count"]),
            }
            original_mw_update = qdist_module.mwUpdate
            if int(job["max_minwords"]) > 0:
                qdist_module.mwUpdate = bounded_mw_update_factory(
                    int(job["max_minwords"]))
            try:
                raw = CSScodeDistance(
                    hx, hz, "QDistEvol", params,
                    job["component"], int(job["seed"]))
            finally:
                qdist_module.mwUpdate = original_mw_update

            word = np.asarray(raw.get("L"), dtype=np.uint8).reshape(-1) & 1
            support = np.flatnonzero(word).astype(int).tolist()
            weight = len(support)
            valid, verification = common.validate_logical_witness(
                hx, hz, job["component"], support, weight)
            lx, lz = common.css_logicals(hx, hz)
            complementary = lz if job["component"] == "X" else lx
            parities = ((complementary @ word) & 1).astype(int).tolist()
            reported = int(raw["d"])
            valid = bool(valid and reported == weight)
            if reported != weight:
                verification = dict(verification)
                verification["reason"] = (
                    f"reported distance {reported} != witness weight {weight}")

        payload = {
            "schema_version": 1,
            "method": "QDistEvol",
            "script_version": SCRIPT_VERSION,
            "code": job["code"],
            "code_file_sha256": job["code_file_sha256"],
            "matrix_hash": job["matrix_hash"],
            "n": int(job["n"]),
            "k": int(job["k"]),
            "component": job["component"],
            "seed": int(job["seed"]),
            "iter_count": int(job["iter_count"]),
            "gen_count": int(job["gen_count"]),
            "max_minwords": int(job["max_minwords"]),
            "reported_distance": reported,
            "weight": weight,
            "support": support,
            "logical_parities": parities,
            "witness_valid": valid,
            "verification": verification,
            "started_utc": started,
            "finished_utc": _utc_now(),
            "elapsed_seconds": round(time.perf_counter() - start_clock, 6),
        }
        _atomic_json(out_dir / "result.json", payload)
        failure_path = out_dir / "failure.json"
        if failure_path.exists():
            failure_path.unlink()
        return {"ok": valid, "result": payload, "result_path": str(out_dir / "result.json")}
    except Exception as exc:
        failure = {
            "schema_version": 1,
            "method": "QDistEvol",
            "code": job["code"],
            "matrix_hash": job["matrix_hash"],
            "component": job["component"],
            "seed": int(job["seed"]),
            "iter_count": int(job["iter_count"]),
            "gen_count": int(job["gen_count"]),
            "max_minwords": int(job["max_minwords"]),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "started_utc": started,
            "finished_utc": _utc_now(),
            "elapsed_seconds": round(time.perf_counter() - start_clock, 6),
        }
        _atomic_json(out_dir / "failure.json", failure)
        with stderr_path.open("a", encoding="utf-8") as handle:
            handle.write(failure["traceback"])
        return {"ok": False, "failure": failure, "result_path": None}


def _matches_job(record: dict, job: dict, hx: np.ndarray, hz: np.ndarray) -> bool:
    expected = {
        "method": "QDistEvol",
        "code": job["code"],
        "matrix_hash": job["matrix_hash"],
        "component": job["component"],
        "seed": int(job["seed"]),
        "iter_count": int(job["iter_count"]),
        "gen_count": int(job["gen_count"]),
        "max_minwords": int(job["max_minwords"]),
    }
    if any(record.get(key) != value for key, value in expected.items()):
        return False
    if not record.get("witness_valid"):
        return False
    valid, _ = common.validate_logical_witness(
        hx, hz, record.get("component"), record.get("support"), record.get("weight"))
    return bool(valid and int(record.get("weight", -1)) ==
                int(record.get("reported_distance", -2)))


def _load_reusable(job: dict, hx: np.ndarray, hz: np.ndarray) -> dict | None:
    path = Path(job["job_dir"]) / "result.json"
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return record if _matches_job(record, job, hx, hz) else None


def _best(records: dict[tuple[str, int], dict], component: str | None = None):
    candidates = [record for (comp, _), record in records.items()
                  if component is None or comp == component]
    if not candidates:
        return None
    return min(candidates, key=lambda record: (
        int(record["weight"]), str(record["component"]), int(record["seed"])))


def _witness_payload(record: dict, source_path: str) -> dict:
    keys = (
        "method", "code", "code_file_sha256", "matrix_hash", "n", "k",
        "component", "seed", "iter_count", "gen_count", "max_minwords",
        "weight", "support", "logical_parities", "witness_valid", "verification",
    )
    payload = {key: record[key] for key in keys if key in record}
    payload["source_result"] = source_path.replace("\\", "/")
    return payload


def _write_summary(out_dir: Path, cid: str, cfg: dict, matrix_hash: str,
                   code_file_sha256: str, n: int, k: int,
                   records: dict[tuple[str, int], dict], failures: dict,
                   run_id: str, started_utc: str, status: str) -> dict:
    best_all = _best(records)
    upper_bounds = {}
    for component in cfg["components"]:
        best_component = _best(records, component)
        upper_bounds[component] = None if best_component is None else {
            "d_upper": int(best_component["weight"]),
            "seed": int(best_component["seed"]),
            "source_result": str(Path("runs") / _job_signature(cfg) /
                                 component / f"seed_{best_component['seed']}" /
                                 "result.json").replace("\\", "/"),
        }
    planned = [(component, int(seed)) for component in cfg["components"]
               for seed in cfg["seeds"]]
    summary = {
        "schema_version": 1,
        "method": "QDistEvol",
        "script_version": SCRIPT_VERSION,
        "status": status,
        "complete": status == "complete",
        "code": cid,
        "code_file_sha256": code_file_sha256,
        "matrix_hash": matrix_hash,
        "n": int(n),
        "k": int(k),
        "d_upper": None if best_all is None else int(best_all["weight"]),
        "winning_component": None if best_all is None else best_all["component"],
        "winning_seed": None if best_all is None else int(best_all["seed"]),
        "upper_bounds": upper_bounds,
        "iter_count_per_seed": int(cfg["iter_count"]),
        "gen_count": int(cfg["gen_count"]),
        "max_minwords": int(cfg["max_minwords"]),
        "components": list(cfg["components"]),
        "seeds": [int(seed) for seed in cfg["seeds"]],
        "max_workers": int(cfg["max_workers"]),
        "planned_jobs": len(planned),
        "valid_jobs": len(records),
        "failed_jobs": [
            {"component": comp, "seed": seed,
             "error": failure.get("error", "invalid witness")}
            for (comp, seed), failure in sorted(failures.items())
        ],
        "started_utc": started_utc,
        "updated_utc": _utc_now(),
        "run_id": run_id,
        "evidence_dir": str(Path("evidence") / run_id).replace("\\", "/"),
        "scope": "configured component/seed jobs with exactly matching parameters",
    }
    if status in {"complete", "incomplete", "interrupted"}:
        summary["finished_utc"] = _utc_now()
    _atomic_json(out_dir / "result.json", summary)
    if best_all is not None:
        source = str(Path("runs") / _job_signature(cfg) /
                     best_all["component"] / f"seed_{best_all['seed']}" /
                     "result.json")
        _atomic_json(out_dir / "witness.json", _witness_payload(best_all, source))
    return summary


def _package_version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _prepare_evidence(out_dir: Path, run_id: str, cid: str, code_path: Path,
                      cfg: dict, argv: list[str], started_utc: str
                      ) -> tuple[Path, dict, str]:
    evidence = out_dir / "evidence" / run_id
    suffix = 1
    while evidence.exists():
        evidence = out_dir / "evidence" / f"{run_id}_{suffix}"
        suffix += 1
    run_id = evidence.name
    (evidence / "codes").mkdir(parents=True, exist_ok=False)
    shutil.copy2(code_path, evidence / "codes" / f"{cid}.npz")
    shutil.copy2(Path(__file__), evidence / Path(__file__).name)
    shutil.copy2(SCRIPT_DIR / "compute_distance.py", evidence / "compute_distance.py")
    readme = SCRIPT_DIR / "compute_distance_qdist.README.md"
    if readme.exists():
        shutil.copy2(readme, evidence / readme.name)
    effective = {
        key: value for key, value in cfg.items()
        if key not in {"target"}
    }
    effective["target"] = cid
    effective["note"] = "Snapshot of the CONFIG values actually used by this invocation."
    _atomic_json(out_dir / "effective_config.json", effective)
    _atomic_json(evidence / "effective_config.json", effective)
    metadata = {
        "run_id": run_id,
        "started_utc": started_utc,
        "command": [sys.executable, str(Path(__file__).resolve()), *argv],
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "codedistance_version": _package_version("codedistance"),
        "script_version": SCRIPT_VERSION,
    }
    _atomic_json(out_dir / "run_metadata.json", metadata)
    _atomic_json(evidence / "run_metadata.json", metadata)
    with (evidence / "RUN.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"python compute_distance_qdist.py {cid}\n")
        handle.write(f"python compute_distance_qdist.py --verify-evidence {evidence}\n")
    return evidence, metadata, run_id


def _finish_evidence(evidence: Path, out_dir: Path, metadata: dict) -> None:
    metadata = dict(metadata)
    metadata["finished_utc"] = _utc_now()
    _atomic_json(out_dir / "run_metadata.json", metadata)
    _atomic_json(evidence / "run_metadata.json", metadata)
    for name in ("result.json", "witness.json", "checkpoint.jsonl", "log.txt"):
        source = out_dir / name
        if source.exists():
            shutil.copy2(source, evidence / name)
    destination_runs = evidence / "runs"
    if destination_runs.exists():
        raise FileExistsError(f"unexpected existing evidence path: {destination_runs}")
    if (out_dir / "runs").exists():
        shutil.copytree(out_dir / "runs", destination_runs)
    files = {}
    for path in sorted(evidence.rglob("*")):
        if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".tmp"):
            files[path.relative_to(evidence).as_posix()] = _sha256(path)
    _atomic_json(evidence / "manifest.json", {
        "schema_version": 1,
        "created_utc": _utc_now(),
        "files": files,
    })


def verify_evidence(evidence_dir: str) -> tuple[bool, list[str], list[str]]:
    root = Path(evidence_dir).resolve()
    checks, errors = [], []
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return False, checks, [f"missing {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return False, checks, [f"cannot read manifest: {exc}"]
    for relative, expected in manifest.get("files", {}).items():
        path = root / relative
        if not path.exists():
            errors.append(f"missing manifest file: {relative}")
        elif _sha256(path) != expected:
            errors.append(f"SHA-256 mismatch: {relative}")
    if not errors:
        checks.append("manifest hashes")
    try:
        summary = json.loads((root / "result.json").read_text(encoding="utf-8"))
        witness = json.loads((root / "witness.json").read_text(encoding="utf-8"))
        cfg = json.loads((root / "effective_config.json").read_text(encoding="utf-8"))
        code_path = root / "codes" / f"{summary['code']}.npz"
        with np.load(code_path, allow_pickle=False) as data:
            hx = common.as_gf2(data["Hx"])
            hz = common.as_gf2(data["Hz"])
        matrix_hash = common._code_hash(hx, hz)
        if matrix_hash != summary.get("matrix_hash") or matrix_hash != witness.get("matrix_hash"):
            errors.append("matrix hash does not match result/witness")
        else:
            checks.append("matrix hash")
        valid, details = common.validate_logical_witness(
            hx, hz, witness.get("component"), witness.get("support"), witness.get("weight"))
        if not valid:
            errors.append(f"final witness invalid: {details}")
        elif int(witness["weight"]) != int(summary["d_upper"]):
            errors.append("final witness weight != result d_upper")
        else:
            checks.append("final logical witness")
        valid_records = []
        for path in root.glob("runs/**/result.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            is_current = (
                record.get("matrix_hash") == matrix_hash
                and record.get("iter_count") == cfg["iter_count"]
                and record.get("gen_count") == cfg["gen_count"]
                and record.get("max_minwords") == cfg["max_minwords"]
                and record.get("component") in cfg["components"]
                and record.get("seed") in cfg["seeds"]
            )
            if not is_current:
                continue
            valid_record, _ = common.validate_logical_witness(
                hx, hz, record.get("component"), record.get("support"), record.get("weight"))
            if valid_record and record.get("witness_valid"):
                valid_records.append(record)
            else:
                errors.append(f"invalid per-seed witness: {path.relative_to(root)}")
        expected_jobs = len(cfg["components"]) * len(cfg["seeds"])
        matching = valid_records
        if summary.get("complete") and len(matching) != expected_jobs:
            errors.append(f"complete result has {len(matching)}/{expected_jobs} matching jobs")
        elif matching and min(int(record["weight"]) for record in matching) != int(summary["d_upper"]):
            errors.append("minimum per-seed weight != result d_upper")
        else:
            checks.append(f"per-seed results ({len(matching)}/{expected_jobs})")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"evidence parse/verification error: {exc}")
    return not errors, checks, errors


def _parse_cli(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find and save a verified CSS distance upper bound with QDistEvol.")
    parser.add_argument("target", nargs="?", help="code filename/stem or unique node id")
    parser.add_argument("--codes-dir",
                        help="override CONFIG['codes_dir']")
    parser.add_argument("--out-dir", help="override CONFIG['out_dir'] for this invocation")
    parser.add_argument("--iter-count", type=int,
                        help="QDistEvol trials per (component, seed) job")
    parser.add_argument("--gen-count", type=int,
                        help="QDistEvol generations per job")
    parser.add_argument("--components", nargs="+", choices=("X", "Z"),
                        help="components to run (default: CONFIG)")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="independent integer seeds (default: CONFIG)")
    parser.add_argument("--max-workers", type=int,
                        help="worker processes within this code")
    parser.add_argument("--max-minwords", type=int,
                        help="maximum tied minimum words retained per job")
    parser.add_argument("--no-resume", action="store_true",
                        help="rerun all configured component/seed jobs")
    parser.add_argument("--verify-evidence", metavar="DIR",
                        help="verify a saved evidence directory without running QDistEvol")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse_cli(argv)
    if args.verify_evidence:
        ok, checks, errors = verify_evidence(args.verify_evidence)
        for check in checks:
            print(f"PASS {check}")
        for error in errors:
            print(f"FAIL {error}")
        print("VERIFIED" if ok else "VERIFICATION FAILED")
        return 0 if ok else 2
    try:
        cfg = _resolved_config(args)
        _check_qdist_runtime()
    except (KeyError, TypeError, ValueError) as exc:
        print(f"configuration error: {exc}")
        return 2
    except RuntimeError as exc:
        print(f"QDistEvol runtime error: {exc}")
        return 2
    target = (args.target or cfg.get("target", "")).strip()
    if not target:
        available = common.list_codes(cfg["codes_dir"])
        print("No target set. Pass one code or edit CONFIG['target'].\nAvailable codes:")
        for code in available:
            print("  ", code)
        return 1
    try:
        cid, hx, hz = common.resolve_one_code(cfg["codes_dir"], target)
    except (FileNotFoundError, ValueError) as exc:
        print(f"target '{target}': {exc}")
        return 1
    hx, hz = common.as_gf2(hx), common.as_gf2(hz)
    if not common.css_check_commute(hx, hz):
        print(f"target '{cid}': Hx and Hz are not a commuting CSS pair")
        return 2
    n, k, _, _ = common.css_params(hx, hz)
    if k <= 0:
        print(f"target '{cid}': k={k}; there is no nontrivial logical distance to search")
        return 2

    code_path = Path(common.list_codes(cfg["codes_dir"])[cid]).resolve()
    matrix_hash = common._code_hash(hx, hz)
    code_file_sha256 = _sha256(code_path)
    out_dir = Path(cfg["out_dir"]) / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    started_utc = _utc_now()
    run_id = f"{_stamp()}_{os.getpid()}"
    evidence, metadata, run_id = _prepare_evidence(
        out_dir, run_id, cid, code_path, cfg, argv, started_utc)
    checkpoint = out_dir / "checkpoint.jsonl"

    jobs = []
    for component in cfg["components"]:
        for seed in cfg["seeds"]:
            jobs.append({
                "code": cid,
                "code_path": str(code_path),
                "code_file_sha256": code_file_sha256,
                "matrix_hash": matrix_hash,
                "n": int(n),
                "k": int(k),
                "component": component,
                "seed": int(seed),
                "iter_count": int(cfg["iter_count"]),
                "gen_count": int(cfg["gen_count"]),
                "max_minwords": int(cfg["max_minwords"]),
                "job_dir": str(_job_dir(out_dir, cfg, component, int(seed))),
            })
    records: dict[tuple[str, int], dict] = {}
    failures: dict[tuple[str, int], dict] = {}
    pending = []
    for job in jobs:
        key = (job["component"], job["seed"])
        reusable = _load_reusable(job, hx, hz) if cfg["resume"] else None
        if reusable is not None:
            records[key] = reusable
            _log(f"reuse {key[0]} seed={key[1]} -> weight {reusable['weight']}", out_dir)
        else:
            pending.append(job)

    _write_summary(out_dir, cid, cfg, matrix_hash, code_file_sha256, n, k,
                   records, failures, run_id, started_utc, "running")
    workers = min(int(cfg["max_workers"]), len(pending)) if pending else 0
    _log(f"target={cid} [[{n},{k}]] ; jobs={len(jobs)} ; reused={len(records)} ; "
         f"pending={len(pending)} ; workers={workers} ; iter/job={cfg['iter_count']}", out_dir)

    interrupted = False
    pool = None
    future_jobs = {}
    try:
        if workers == 1:
            completed = ((_run_one(job), job) for job in pending)
            for outcome, job in completed:
                key = (job["component"], job["seed"])
                if outcome["ok"]:
                    records[key] = outcome["result"]
                    failures.pop(key, None)
                    _log(f"done {key[0]} seed={key[1]} -> weight {outcome['result']['weight']}", out_dir)
                else:
                    failures[key] = outcome.get("failure", {"error": "invalid witness"})
                    _log(f"FAILED {key[0]} seed={key[1]}: {failures[key].get('error')}", out_dir)
                _append_jsonl(checkpoint, {
                    "timestamp_utc": _utc_now(), "run_id": run_id,
                    "component": key[0], "seed": key[1],
                    "status": "complete" if outcome["ok"] else "failed",
                    "weight": outcome.get("result", {}).get("weight"),
                    "matrix_hash": matrix_hash, "signature": _job_signature(cfg),
                })
                _write_summary(out_dir, cid, cfg, matrix_hash, code_file_sha256, n, k,
                               records, failures, run_id, started_utc, "running")
        elif workers > 1:
            pool = ProcessPoolExecutor(max_workers=workers)
            future_jobs = {pool.submit(_run_one, job): job for job in pending}
            for future in as_completed(future_jobs):
                job = future_jobs[future]
                key = (job["component"], job["seed"])
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = {"ok": False, "failure": {
                        "error": str(exc), "error_type": type(exc).__name__}}
                if outcome["ok"]:
                    records[key] = outcome["result"]
                    failures.pop(key, None)
                    _log(f"done {key[0]} seed={key[1]} -> weight {outcome['result']['weight']}", out_dir)
                else:
                    failures[key] = outcome.get("failure", {"error": "worker failed"})
                    _log(f"FAILED {key[0]} seed={key[1]}: {failures[key].get('error')}", out_dir)
                _append_jsonl(checkpoint, {
                    "timestamp_utc": _utc_now(), "run_id": run_id,
                    "component": key[0], "seed": key[1],
                    "status": "complete" if outcome["ok"] else "failed",
                    "weight": outcome.get("result", {}).get("weight"),
                    "matrix_hash": matrix_hash, "signature": _job_signature(cfg),
                })
                _write_summary(out_dir, cid, cfg, matrix_hash, code_file_sha256, n, k,
                               records, failures, run_id, started_utc, "running")
            pool.shutdown(wait=True)
            pool = None
    except KeyboardInterrupt:
        interrupted = True
        if pool is not None:
            for future in future_jobs:
                future.cancel()
            # ProcessPoolExecutor otherwise waits for long-running QDist jobs on
            # Windows.  Terminate only this invocation's worker processes.
            for process in list(getattr(pool, "_processes", {}).values()):
                if process.is_alive():
                    process.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
        _log("interrupted; completed per-seed result files are safe and resumable", out_dir)

    expected = len(jobs)
    if interrupted:
        status = "interrupted"
    elif len(records) == expected and not failures:
        status = "complete"
    else:
        status = "incomplete"
    summary = _write_summary(
        out_dir, cid, cfg, matrix_hash, code_file_sha256, n, k,
        records, failures, run_id, started_utc, status)
    _finish_evidence(evidence, out_dir, metadata)
    if summary["d_upper"] is not None:
        _log(f"{cid}: d <= {summary['d_upper']} ; X={summary['upper_bounds'].get('X')} ; "
             f"Z={summary['upper_bounds'].get('Z')} ; status={status}", out_dir)
        print(f"result  -> {out_dir / 'result.json'}")
        print(f"witness -> {out_dir / 'witness.json'}")
        print(f"evidence -> {evidence}")
    else:
        _log(f"{cid}: no valid witness; status={status}", out_dir)
    if interrupted:
        return 130
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
