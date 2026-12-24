#!/usr/bin/env python
"""Benchmark one CSS code against the selected BB references under depolarizing noise.

Edit CONFIG below for the normal workflow, or pass a target on the command line:

    # decoding environment: pip install -r requirements-decoding.txt
    python logical_error_benchmark/run_benchmark.py node-538291e3fec9_t7

The default simulation protocol follows the final Fig. 3(b) evaluation in
arXiv:2606.24808: code-capacity depolarizing noise, up to one million shots per
physical error rate, independent X/Z BP(min-sum)+OSD-CS decoding, 5000 BP
iterations, and OSD order 4. Target points stop after 10,000 block logical
failures by default; paper benchmark points still run all one million shots.

Results are checkpointed after every batch and at an adaptive stop. Benchmark
caches are keyed by the matrix contents, protocol, algorithm version, and ldpc
version, so they can be reused safely when the target code changes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qec_score import examples, gf2  # noqa: E402
from qec_score.weights import css_weight_report  # noqa: E402


# ---------------------------------------------------------------------------
# User-editable configuration
# ---------------------------------------------------------------------------

PAPER_BENCHMARK_NAMES = ("bb_144", "bb_288", "bb_360")


CONFIG: dict[str, Any] = {
    # A filename/stem in dist_tool/codes, a unique node id, or a direct .npz path.
    # A positional command-line target overrides this value.
    "target": "",
    "codes_dir": str(REPO_ROOT / "dist_tool" / "codes"),

    # The paper uses the three BB references through n=360.  bb_756 remains in
    # BENCHMARKS as an optional reference but is not run by default.
    "include_benchmarks": True,
    "benchmark_names": list(PAPER_BENCHMARK_NAMES),

    "simulation": {
        # Total probability that a qubit receives a non-identity Pauli.
        # I/X/Y/Z probabilities are 1-p, p/3, p/3, p/3.
        "p_values": [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
        # Target code only: stop a point after this many block logical failures.
        # Paper benchmark points always run the full shots_per_point budget.
        # Set to None to disable adaptive stopping for the target as well.
        "max_failures_per_point": 10_000,
        "shots_per_point": 1_000_000,
        "master_seed": 202606248,
        "confidence_level": 0.95,

        # BP+OSD defaults from the paper's final (not search-stage) evaluation.
        "bp_method": "minimum_sum",
        "bp_schedule": "parallel",
        "ms_scaling_factor": 1.0,
        "bp_max_iter": 5000,
        "osd_method": "osd_cs",
        "osd_order": 4,
        # Marginal probability of an X component (X or Y), and likewise Z.
        "bp_prior_factor": 2.0 / 3.0,
    },

    "execution": {
        # A completed batch is the checkpoint unit. Changing this changes the
        # deterministic random stream and therefore intentionally invalidates cache.
        "batch_size": 10_000,
        # 0 = automatically use min(4, CPU count, number of unfinished points).
        "workers": 0,
        # auto = live per-point bars on a TTY, plain per-batch bars in job logs.
        # Other choices: "bars", "log", or "off".
        "progress": "auto",
    },

    "output": {
        "results_dir": str(TOOL_DIR / "results"),
        "png_dpi": 220,
        "show_physical_reference": True,
    },
}


CACHE_SCHEMA_VERSION = 1
ALGORITHM_VERSION = "css-depolarizing-bposd-v1"

BENCHMARKS = {
    "bb_144": {
        "constructor": examples.bb_144,
        "expected_n": 144,
        "expected_k": 12,
        "distance_label": "12",
        "paper_label": "BB [[144,12,12]]",
    },
    "bb_288": {
        "constructor": examples.bb_288,
        "expected_n": 288,
        "expected_k": 12,
        "distance_label": "18",
        "paper_label": "BB [[288,12,18]]",
    },
    "bb_360": {
        "constructor": examples.bb_360,
        "expected_n": 360,
        "expected_k": 12,
        "distance_label": "<=24",
        "paper_label": "BB [[360,12,<=24]]",
    },
    "bb_756": {
        "constructor": examples.bb_756,
        "expected_n": 756,
        "expected_k": 16,
        "distance_label": "<=34",
        "paper_label": "BB [[756,16,<=34]]",
    },
}


# Optional registry of external codes: human-readable labels, provenance and
# fail-fast integrity/parameter checks for ordinary ``codes/*.npz`` targets.
REGISTERED_CANDIDATES: dict[str, dict[str, Any]] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return value or "code"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(value, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # pragma: no cover - metadata availability is environment-specific
        return "unknown"


def _validate_config(cfg: dict[str, Any]) -> None:
    sim = cfg["simulation"]
    exe = cfg["execution"]
    p_values = [float(p) for p in sim["p_values"]]
    if not p_values or len(set(p_values)) != len(p_values):
        raise ValueError("simulation.p_values must be a non-empty list of unique values")
    if any(not (0.0 < p < 1.0) for p in p_values):
        raise ValueError("every physical error rate must satisfy 0 < p < 1")
    if int(sim["shots_per_point"]) <= 0:
        raise ValueError("simulation.shots_per_point must be positive")
    max_failures = sim.get("max_failures_per_point")
    if max_failures is not None and int(max_failures) <= 0:
        raise ValueError("simulation.max_failures_per_point must be positive or None")
    if int(exe["batch_size"]) <= 0:
        raise ValueError("execution.batch_size must be positive")
    if int(exe["workers"]) < 0:
        raise ValueError("execution.workers must be zero (auto) or a positive integer")
    if str(exe.get("progress", "auto")) not in {"auto", "bars", "log", "off"}:
        raise ValueError("execution.progress must be one of: auto, bars, log, off")
    if not (0.0 < float(sim["confidence_level"]) < 1.0):
        raise ValueError("simulation.confidence_level must lie strictly between 0 and 1")
    if float(sim["bp_prior_factor"]) <= 0.0:
        raise ValueError("simulation.bp_prior_factor must be positive")
    if int(sim["bp_max_iter"]) <= 0 or int(sim["osd_order"]) < 0:
        raise ValueError("BP iterations must be positive and OSD order non-negative")
    unknown = [name for name in cfg["benchmark_names"] if name not in BENCHMARKS]
    if unknown:
        raise ValueError(f"unknown benchmark name(s): {', '.join(unknown)}")


def _protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the exact code-independent payload used to key simulation cache."""
    sim = cfg["simulation"]
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "noise_model": "code-capacity depolarizing",
        "pauli_probabilities": "I=1-p, X=p/3, Y=p/3, Z=p/3",
        "x_z_decoding": "independent",
        "p_values": [float(p) for p in sim["p_values"]],
        "shots_per_point": int(sim["shots_per_point"]),
        "master_seed": int(sim["master_seed"]),
        "confidence_level": float(sim["confidence_level"]),
        "decoder": {
            "library": "ldpc.BpOsdDecoder",
            "ldpc_version": _package_version("ldpc"),
            "bp_method": str(sim["bp_method"]),
            "bp_schedule": str(sim["bp_schedule"]),
            "ms_scaling_factor": float(sim["ms_scaling_factor"]),
            "bp_max_iter": int(sim["bp_max_iter"]),
            "osd_method": str(sim["osd_method"]),
            "osd_order": int(sim["osd_order"]),
            "bp_prior_factor": float(sim["bp_prior_factor"]),
        },
        "batch_size": int(cfg["execution"]["batch_size"]),
    }


def _max_failures_for_code(code: dict[str, Any], cfg: dict[str, Any]) -> int | None:
    """Return the target-only stopping threshold for one code."""
    if bool(code["is_benchmark"]):
        return None
    value = cfg["simulation"].get("max_failures_per_point")
    return None if value is None else int(value)


def _sampling_policy(cfg: dict[str, Any]) -> dict[str, Any]:
    """Describe execution budgets without changing the simulation protocol hash."""
    value = cfg["simulation"].get("max_failures_per_point")
    return {
        "target_max_shots_per_point": int(cfg["simulation"]["shots_per_point"]),
        "target_max_block_failures_per_point": None if value is None else int(value),
        "benchmark_shots_per_point": int(cfg["simulation"]["shots_per_point"]),
        "benchmarks_use_adaptive_stopping": False,
    }


def _matrix_hash(Hx: np.ndarray, Hz: np.ndarray) -> str:
    h = hashlib.sha256()
    for name, matrix in (("Hx", Hx), ("Hz", Hz)):
        matrix = np.ascontiguousarray(matrix, dtype=np.uint8)
        h.update(name.encode("ascii"))
        h.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
        h.update(matrix.tobytes())
    return h.hexdigest()


def _validate_binary_matrix(name: str, matrix: Any) -> np.ndarray:
    arr = np.asarray(matrix)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} contains entries other than 0 and 1")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _load_npz_code(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if "Hx" not in data or "Hz" not in data:
            raise ValueError(f"{path} must contain arrays named Hx and Hz")
        Hx = _validate_binary_matrix("Hx", data["Hx"])
        Hz = _validate_binary_matrix("Hz", data["Hz"])
    return Hx, Hz


def resolve_target(codes_dir: str | Path, target: str) -> Path:
    """Resolve a direct path, exact stem/name, or unique node-id prefix."""
    if not target or not target.strip():
        raise ValueError("no target code set; edit CONFIG['target'] or pass it on the CLI")
    token = target.strip()
    direct = Path(token).expanduser()
    if direct.is_file():
        return direct.resolve()

    root = Path(codes_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"codes directory does not exist: {root}")
    files = sorted(root.glob("*.npz"))
    exact = [p for p in files if token in {p.name, p.stem}]
    if len(exact) == 1:
        return exact[0]
    token_no_ext = token[:-4] if token.lower().endswith(".npz") else token
    matches = [p for p in files if p.stem == token_no_ext or p.stem.startswith(token_no_ext + "_t")]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"no .npz code matching '{target}' in {root}")
    names = ", ".join(p.name for p in matches)
    raise ValueError(f"target '{target}' is ambiguous: {names}")


def list_targets(codes_dir: str | Path) -> list[str]:
    root = Path(codes_dir).expanduser().resolve()
    return [p.stem for p in sorted(root.glob("*.npz"))]


def _code_record(
    code_id: str,
    display_label: str,
    Hx: np.ndarray,
    Hz: np.ndarray,
    source: str,
    is_benchmark: bool,
    distance_label: str | None,
) -> dict[str, Any]:
    Hx = _validate_binary_matrix("Hx", Hx)
    Hz = _validate_binary_matrix("Hz", Hz)
    if Hx.shape[1] != Hz.shape[1]:
        raise ValueError(f"{code_id}: Hx and Hz have different column counts")
    if not gf2.css_check_commute(Hx, Hz):
        raise ValueError(f"{code_id}: invalid CSS code (Hx Hz^T != 0)")
    n, k, rank_x, rank_z = gf2.css_params(Hx, Hz)
    if k <= 0:
        raise ValueError(f"{code_id}: code encodes no logical qubits (k={k})")
    weights = css_weight_report(Hx, Hz)
    return {
        "code_id": code_id,
        "display_label": display_label,
        "source": source,
        "is_benchmark": bool(is_benchmark),
        "distance_label": distance_label,
        "n": int(n),
        "k": int(k),
        "rank_x": int(rank_x),
        "rank_z": int(rank_z),
        "rate": float(k / n),
        **weights,
        "code_hash": _matrix_hash(Hx, Hz),
        "Hx": Hx,
        "Hz": Hz,
    }


def load_codes(
    cfg: dict[str, Any],
    target_override: str | None = None,
    benchmarks_only: bool = False,
) -> list[dict[str, Any]]:
    codes: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    if not benchmarks_only:
        target_path = resolve_target(cfg["codes_dir"], target_override or cfg["target"])
        Hx, Hz = _load_npz_code(target_path)
        candidate_spec = REGISTERED_CANDIDATES.get(target_path.stem)
        target = _code_record(
            code_id=target_path.stem,
            display_label=(
                str(candidate_spec["display_label"])
                if candidate_spec is not None
                else target_path.stem
            ),
            Hx=Hx,
            Hz=Hz,
            source=str(target_path),
            is_benchmark=False,
            distance_label=(
                str(candidate_spec["distance_label"])
                if candidate_spec is not None
                else None
            ),
        )
        if candidate_spec is not None:
            actual_npz_sha256 = _sha256_file(target_path)
            expected_npz_sha256 = str(candidate_spec["upstream_npz_sha256"])
            checks = {
                "NPZ SHA-256": (actual_npz_sha256, expected_npz_sha256),
                "n": (target["n"], int(candidate_spec["expected_n"])),
                "k": (target["k"], int(candidate_spec["expected_k"])),
                "overall weight": (
                    target["overall_weight"],
                    int(candidate_spec["expected_overall_weight"]),
                ),
            }
            mismatches = [
                f"{name}: got {actual}, expected {expected}"
                for name, (actual, expected) in checks.items()
                if actual != expected
            ]
            if mismatches:
                raise RuntimeError(
                    f"{target_path.stem}: registered candidate validation failed: "
                    + "; ".join(mismatches)
                )
            target["upstream_npz_sha256"] = expected_npz_sha256
            target["reference_url"] = str(candidate_spec["reference_url"])
            target["source_url"] = str(candidate_spec["source_url"])
        codes.append(target)
        seen_hashes.add(target["code_hash"])

    if benchmarks_only and not cfg["include_benchmarks"]:
        raise ValueError("benchmarks-only mode requires include_benchmarks=True")

    if cfg["include_benchmarks"]:
        for name in cfg["benchmark_names"]:
            spec = BENCHMARKS[name]
            bHx, bHz = spec["constructor"]()
            record = _code_record(
                code_id=name,
                display_label=spec["paper_label"],
                Hx=bHx,
                Hz=bHz,
                source=f"qec_score.examples:{name}",
                is_benchmark=True,
                distance_label=spec["distance_label"],
            )
            if record["n"] != spec["expected_n"] or record["k"] != spec["expected_k"]:
                raise RuntimeError(
                    f"{name}: constructed [[{record['n']},{record['k']}]] but expected "
                    f"[[{spec['expected_n']},{spec['expected_k']}]]"
                )
            if record["code_hash"] in seen_hashes:
                print(f"[dedup] {name} has the same matrices as the target/earlier code; skipped")
                continue
            seen_hashes.add(record["code_hash"])
            codes.append(record)
    return codes


def _prepare_code_cache(code: dict[str, Any], code_cache_dir: Path) -> Path:
    """Compute logical bases once and store a process-friendly prepared .npz."""
    # Short directory/file components keep cache paths below the legacy Windows
    # MAX_PATH limit. The full hash remains inside metadata/checkpoints and is
    # always validated before reuse.
    hash_prefix = code["code_hash"][:20]
    path = code_cache_dir / f"{hash_prefix}.npz"
    meta_path = code_cache_dir / f"{hash_prefix}.json"
    if path.is_file() and meta_path.is_file():
        meta = _load_json(meta_path)
        if meta and meta.get("code_hash") == code["code_hash"] and meta.get("k") == code["k"]:
            return path

    print(f"[prepare] {code['code_id']}: computing logical bases ...", flush=True)
    lx, lz = gf2.css_logicals(code["Hx"], code["Hz"])
    if lx.shape != (code["k"], code["n"]) or lz.shape != (code["k"], code["n"]):
        raise RuntimeError(
            f"{code['code_id']}: logical basis shape mismatch: "
            f"lx={lx.shape}, lz={lz.shape}, expected {(code['k'], code['n'])}"
        )
    code_cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, Hx=code["Hx"], Hz=code["Hz"], lx=lx, lz=lz)
    os.replace(tmp, path)
    _atomic_json(
        meta_path,
        {
            key: code[key]
            for key in (
                "code_id",
                "display_label",
                "source",
                "is_benchmark",
                "distance_label",
                "n",
                "k",
                "rank_x",
                "rank_z",
                "rate",
                "check_row_wt_x",
                "check_row_wt_z",
                "row_wt_max",
                "col_wt_max",
                "overall_weight",
                "code_hash",
            )
        },
    )
    return path


def _point_filename(p: float) -> str:
    return f"p_{p:.12g}".replace(".", "p").replace("-", "m") + ".json"


def _point_cache_path(results_root: Path, protocol_hash: str, code_hash: str, p: float) -> Path:
    return (
        results_root
        / "cache"
        / "simulations"
        / protocol_hash[:20]
        / code_hash[:20]
        / _point_filename(p)
    )


def _compatible_point_cache(
    record: dict[str, Any] | None,
    protocol_hash: str,
    code_hash: str,
    p: float,
    requested_shots: int,
) -> bool:
    compatible = bool(
        record
        and record.get("cache_schema_version") == CACHE_SCHEMA_VERSION
        and record.get("protocol_hash") == protocol_hash
        and record.get("code_hash") == code_hash
        and math.isclose(float(record.get("p", -1.0)), float(p), rel_tol=0.0, abs_tol=1e-15)
        and int(record.get("requested_shots", -1)) == requested_shots
        and 0 <= int(record.get("completed_shots", -1)) <= requested_shots
    )
    if not compatible:
        return False
    completed = int(record["completed_shots"])
    failures = int(record.get("failures_block", -1))
    return 0 <= failures <= completed


def _point_stop_reason(
    record: dict[str, Any],
    requested_shots: int,
    max_failures: int | None,
) -> str | None:
    """Return why a compatible point is complete, or None if it must continue."""
    if int(record["completed_shots"]) >= requested_shots:
        return "max_shots"
    if max_failures is not None and int(record["failures_block"]) >= max_failures:
        return "max_failures"
    return None


def _valid_point_cache(
    record: dict[str, Any] | None,
    protocol_hash: str,
    code_hash: str,
    p: float,
    requested_shots: int,
    max_failures: int | None = None,
) -> bool:
    return bool(
        _compatible_point_cache(record, protocol_hash, code_hash, p, requested_shots)
        and _point_stop_reason(record, requested_shots, max_failures) is not None
    )


def _batch_seed(master_seed: int, code_hash: str, p: float, batch_index: int) -> int:
    material = f"{master_seed}|{code_hash}|{p:.17g}|{batch_index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "little", signed=False)


def _build_decoder(H: np.ndarray, prior: float, decoder_cfg: dict[str, Any]):
    from ldpc import BpOsdDecoder

    kwargs = {
        "error_rate": float(prior),
        "bp_method": decoder_cfg["bp_method"],
        "schedule": decoder_cfg["bp_schedule"],
        "ms_scaling_factor": float(decoder_cfg["ms_scaling_factor"]),
        "max_iter": int(decoder_cfg["bp_max_iter"]),
        "osd_method": decoder_cfg["osd_method"],
        "osd_order": int(decoder_cfg["osd_order"]),
    }
    try:
        return BpOsdDecoder(H, **kwargs)
    except (TypeError, ValueError):
        fallback = dict(kwargs)
        fallback["bp_method"] = {
            "minimum_sum": "ms",
            "product_sum": "ps",
        }.get(str(decoder_cfg["bp_method"]), decoder_cfg["bp_method"])
        return BpOsdDecoder(H, **fallback)


def _bp_prior(p: float, factor: float) -> float:
    """Scale p by the intended rational factor without a one-ULP undershoot."""
    rational_p = Fraction(str(float(p)))
    rational_factor = Fraction(float(factor)).limit_denominator(1_000_000)
    return float(rational_p * rational_factor)


def _residual_is_logical(complementary_logicals: np.ndarray, residual: np.ndarray) -> bool:
    return bool(
        complementary_logicals.shape[0]
        and np.any((complementary_logicals @ residual) & 1)
    )


def _sample_depolarizing_errors(
    rng: np.random.Generator,
    shots: int,
    n: int,
    p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Pauli errors and return their correlated binary X/Z components."""
    is_error = rng.random((shots, n)) < p
    pauli = rng.integers(0, 3, size=(shots, n), dtype=np.uint8)  # X, Y, Z
    errors_x = (is_error & (pauli != 2)).astype(np.uint8)
    errors_z = (is_error & (pauli != 0)).astype(np.uint8)
    return errors_x, errors_z


def _simulate_batch(
    Hx: np.ndarray,
    Hz: np.ndarray,
    lx: np.ndarray,
    lz: np.ndarray,
    Hx_sparse,
    Hz_sparse,
    decoder_x,
    decoder_z,
    p: float,
    shots: int,
    seed: int,
    start_index: int = 0,
    max_block_failures: int | None = None,
) -> dict[str, int]:
    """Simulate a deterministic batch suffix, optionally stopping at a failure count.

    Generating the whole batch before starting at ``start_index`` lets a later run
    resume an adaptively stopped partial batch with the identical random stream.
    """
    if not (0 <= start_index < shots):
        raise ValueError("start_index must satisfy 0 <= start_index < shots")
    if max_block_failures is not None and max_block_failures <= 0:
        raise ValueError("max_block_failures must be positive or None")
    rng = np.random.default_rng(seed)
    n = Hx.shape[1]
    errors_x, errors_z = _sample_depolarizing_errors(rng, shots, n, p)
    syndromes_x = np.asarray(Hz_sparse @ errors_x.T, dtype=np.uint8).T & 1
    syndromes_z = np.asarray(Hx_sparse @ errors_z.T, dtype=np.uint8).T & 1

    failures_x = failures_z = failures_block = decoder_errors = 0
    processed_shots = 0
    for i in range(start_index, shots):
        fail_x = fail_z = False
        try:
            correction_x = np.asarray(decoder_x.decode(syndromes_x[i]), dtype=np.uint8).reshape(-1) & 1
            if correction_x.size != n or not np.array_equal(
                np.asarray(Hz_sparse @ correction_x, dtype=np.uint8).reshape(-1) & 1,
                syndromes_x[i],
            ):
                fail_x = True
                decoder_errors += 1
            else:
                fail_x = _residual_is_logical(lz, errors_x[i] ^ correction_x)
        except Exception:  # a decoder exception is a failed recovery, not a dropped shot
            fail_x = True
            decoder_errors += 1

        try:
            correction_z = np.asarray(decoder_z.decode(syndromes_z[i]), dtype=np.uint8).reshape(-1) & 1
            if correction_z.size != n or not np.array_equal(
                np.asarray(Hx_sparse @ correction_z, dtype=np.uint8).reshape(-1) & 1,
                syndromes_z[i],
            ):
                fail_z = True
                decoder_errors += 1
            else:
                fail_z = _residual_is_logical(lx, errors_z[i] ^ correction_z)
        except Exception:
            fail_z = True
            decoder_errors += 1

        failures_x += int(fail_x)
        failures_z += int(fail_z)
        failures_block += int(fail_x or fail_z)
        processed_shots += 1
        if max_block_failures is not None and failures_block >= max_block_failures:
            break

    return {
        "processed_shots": processed_shots,
        "failures_x": failures_x,
        "failures_z": failures_z,
        "failures_block": failures_block,
        "decoder_errors": decoder_errors,
    }


def _run_point_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point: resume and finish one code/p point."""
    from scipy.sparse import csr_matrix

    cache_path = Path(task["cache_path"])
    requested_shots = int(task["requested_shots"])
    max_failures = task.get("max_failures")
    max_failures = None if max_failures is None else int(max_failures)
    record = _load_json(cache_path)
    if _valid_point_cache(
        record,
        task["protocol_hash"],
        task["code_hash"],
        task["p"],
        requested_shots,
        max_failures,
    ):
        stop_reason = _point_stop_reason(record, requested_shots, max_failures)
        record["stop_reason"] = stop_reason
        record["stopped_early"] = stop_reason == "max_failures"
        record["max_failures"] = max_failures
        _atomic_json(cache_path, record)
        return record

    if not _compatible_point_cache(
        record,
        task["protocol_hash"],
        task["code_hash"],
        task["p"],
        requested_shots,
    ):
        record = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "protocol_hash": task["protocol_hash"],
            "code_hash": task["code_hash"],
            "code_id": task["code_id"],
            "p": float(task["p"]),
            "requested_shots": requested_shots,
            "completed_shots": 0,
            "failures_x": 0,
            "failures_z": 0,
            "failures_block": 0,
            "decoder_errors": 0,
            "started_at": _utc_now(),
            "updated_at": _utc_now(),
        }

    completed = int(record["completed_shots"])
    if completed < 0 or completed > requested_shots:
        raise RuntimeError(f"invalid checkpoint count in {cache_path}: {completed}")
    stop_reason = _point_stop_reason(record, requested_shots, max_failures)
    if stop_reason is not None:
        record["stop_reason"] = stop_reason
        record["stopped_early"] = stop_reason == "max_failures"
        record["max_failures"] = max_failures
        _atomic_json(cache_path, record)
        return record

    with np.load(task["prepared_path"], allow_pickle=False) as data:
        Hx = np.asarray(data["Hx"], dtype=np.uint8)
        Hz = np.asarray(data["Hz"], dtype=np.uint8)
        lx = np.asarray(data["lx"], dtype=np.uint8)
        lz = np.asarray(data["lz"], dtype=np.uint8)
    Hx_sparse = csr_matrix(Hx)
    Hz_sparse = csr_matrix(Hz)
    prior = _bp_prior(task["p"], task["decoder_cfg"]["bp_prior_factor"])
    decoder_x = _build_decoder(Hz, prior, task["decoder_cfg"])
    decoder_z = _build_decoder(Hx, prior, task["decoder_cfg"])

    batch_size = int(task["batch_size"])
    started = time.monotonic()
    while _point_stop_reason(record, requested_shots, max_failures) is None:
        batch_index = completed // batch_size
        batch_offset = completed % batch_size
        batch_start = batch_index * batch_size
        current = min(batch_size, requested_shots - batch_start)
        seed = _batch_seed(task["master_seed"], task["code_hash"], task["p"], batch_index)
        remaining_failures = (
            None
            if max_failures is None
            else max_failures - int(record["failures_block"])
        )
        counts = _simulate_batch(
            Hx,
            Hz,
            lx,
            lz,
            Hx_sparse,
            Hz_sparse,
            decoder_x,
            decoder_z,
            task["p"],
            current,
            seed,
            start_index=batch_offset,
            max_block_failures=remaining_failures,
        )
        processed_shots = int(counts.pop("processed_shots"))
        if processed_shots <= 0:
            raise RuntimeError(f"simulation made no progress for {task['code_id']} p={task['p']}")
        completed += processed_shots
        record["completed_shots"] = completed
        for key, value in counts.items():
            record[key] = int(record.get(key, 0)) + int(value)
        record["updated_at"] = _utc_now()
        record["wall_seconds_accumulated"] = float(record.get("wall_seconds_accumulated", 0.0)) + (
            time.monotonic() - started
        )
        stop_reason = _point_stop_reason(record, requested_shots, max_failures)
        record["stop_reason"] = stop_reason
        record["stopped_early"] = stop_reason == "max_failures"
        record["max_failures"] = max_failures
        _atomic_json(cache_path, record)
        progress = {
            "progress_id": int(task["progress_id"]),
            "completed_shots": completed,
            "requested_shots": requested_shots,
            "failures_block": int(record["failures_block"]),
            "max_failures": max_failures,
            "stop_reason": stop_reason,
        }
        progress_queue = task.get("progress_queue")
        if progress_queue is not None:
            progress_queue.put(progress)
        elif task.get("progress_style", "log") == "log":
            print(
                f"[{task['code_id']} p={task['p']:.3f}] "
                f"{_ascii_progress(completed, requested_shots)} "
                f"{completed:,}/{requested_shots:,} shots, "
                f"block failures={record['failures_block']:,}"
                + (f"/{max_failures:,}" if max_failures is not None else "")
                + (f", stop={stop_reason}" if stop_reason is not None else ""),
                flush=True,
            )
        started = time.monotonic()
    return record


def _ascii_progress(completed: int, total: int, width: int = 24) -> str:
    """Return a fixed-width progress bar suitable for Slurm/plain-text logs."""
    fraction = 0.0 if total <= 0 else min(1.0, max(0.0, completed / total))
    filled = min(width, int(fraction * width))
    return f"[{'#' * filled}{'-' * (width - filled)}] {100.0 * fraction:6.2f}%"


def _resolved_progress_style(value: str) -> str:
    value = str(value)
    if value == "auto":
        return "bars" if sys.stderr.isatty() else "log"
    return value


def _failure_progress_text(
    failures: int,
    max_failures: int | None,
    stop_reason: str | None = None,
) -> str:
    text = f"fail={failures:,}"
    if max_failures is not None:
        text += f"/{max_failures:,}"
    if stop_reason is not None:
        text += f" stop={stop_reason}"
    return text


def _run_tasks(tasks: list[dict[str, Any]], workers: int, progress_style: str) -> None:
    """Run point tasks with live TTY bars or durable plain-text progress."""
    total_tasks = len(tasks)

    def run(runtime_tasks: list[dict[str, Any]], on_complete) -> None:
        if workers == 1:
            for index, task in enumerate(runtime_tasks, start=1):
                record = _run_point_task(task)
                on_complete(index, task, record)
            return
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_point_task, task): task for task in runtime_tasks}
            completed_points = 0
            for future in as_completed(futures):
                task = futures[future]
                record = future.result()
                completed_points += 1
                on_complete(completed_points, task, record)

    if progress_style != "bars":
        runtime_tasks = [dict(task, progress_style=progress_style) for task in tasks]

        def log_complete(index, task, record):
            print(
                f"[point complete {index}/{total_tasks}] "
                f"{task['code_id']} p={task['p']:.3f}, "
                f"shots={int(record['completed_shots']):,}, "
                + _failure_progress_text(
                    int(record["failures_block"]),
                    task.get("max_failures"),
                    record.get("stop_reason"),
                ),
                flush=True,
            )

        run(runtime_tasks, log_complete)
        return

    from multiprocessing import Manager

    from tqdm import tqdm

    with Manager() as manager:
        progress_queue = manager.Queue()
        runtime_tasks = [dict(task, progress_queue=progress_queue) for task in tasks]
        bars = {}
        for task in runtime_tasks:
            progress_id = int(task["progress_id"])
            bar = tqdm(
                total=int(task["requested_shots"]),
                initial=int(task["initial_completed_shots"]),
                desc=f"{task['code_id'][:20]:20} p={task['p']:.3f}",
                unit="shot",
                unit_scale=True,
                position=progress_id,
                leave=True,
                dynamic_ncols=True,
                mininterval=0.2,
            )
            bar.set_postfix_str(
                _failure_progress_text(
                    int(task["initial_failures_block"]), task.get("max_failures")
                ),
                refresh=False,
            )
            bars[progress_id] = bar

        def consume_progress() -> None:
            while True:
                update = progress_queue.get()
                if update is None:
                    return
                bar = bars[int(update["progress_id"])]
                completed = int(update["completed_shots"])
                bar.set_postfix_str(
                    _failure_progress_text(
                        int(update["failures_block"]),
                        update.get("max_failures"),
                        update.get("stop_reason"),
                    ),
                    refresh=False,
                )
                bar.update(max(0, completed - int(bar.n)))

        listener = threading.Thread(target=consume_progress, name="benchmark-progress", daemon=True)
        listener.start()

        def bar_complete(_index, task, record):
            bar = bars[int(task["progress_id"])]
            bar.set_postfix_str(
                _failure_progress_text(
                    int(record["failures_block"]),
                    task.get("max_failures"),
                    record.get("stop_reason"),
                ),
                refresh=False,
            )
            bar.update(max(0, int(record["completed_shots"]) - int(bar.n)))
            bar.refresh()

        try:
            run(runtime_tasks, bar_complete)
        finally:
            progress_queue.put(None)
            listener.join()
            for bar in bars.values():
                bar.close()


def _clopper_pearson(failures: int, shots: int, confidence: float) -> tuple[float, float]:
    """Exact equal-tailed binomial confidence interval."""
    if shots <= 0 or failures < 0 or failures > shots:
        raise ValueError("require 0 <= failures <= shots and shots > 0")
    from scipy.stats import beta

    alpha = 1.0 - confidence
    lower = 0.0 if failures == 0 else float(beta.ppf(alpha / 2.0, failures, shots - failures + 1))
    upper = 1.0 if failures == shots else float(
        beta.ppf(1.0 - alpha / 2.0, failures + 1, shots - failures)
    )
    return lower, upper


def _negative_binomial_interval(
    failures: int,
    shots: int,
    confidence: float,
) -> tuple[float, float]:
    """Exact interval when sampling stops exactly at ``failures`` events."""
    if shots <= 0 or failures <= 0 or failures > shots:
        raise ValueError("require 0 < failures <= shots")
    from scipy.stats import beta

    alpha = 1.0 - confidence
    non_failures = shots - failures
    lower = float(beta.ppf(alpha / 2.0, failures, non_failures + 1))
    upper = 1.0 if non_failures == 0 else float(
        beta.ppf(1.0 - alpha / 2.0, failures, non_failures)
    )
    return lower, upper


def _per_logical_rate(block_rate: float, k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if block_rate <= 0.0:
        return 0.0
    if block_rate >= 1.0:
        return 1.0
    return float(-math.expm1(math.log1p(-block_rate) / k))


def _collect_rows(
    codes: list[dict[str, Any]],
    cfg: dict[str, Any],
    protocol_hash: str,
    results_root: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_shots = int(cfg["simulation"]["shots_per_point"])
    confidence = float(cfg["simulation"]["confidence_level"])
    for code in codes:
        max_failures = _max_failures_for_code(code, cfg)
        for p in cfg["simulation"]["p_values"]:
            path = _point_cache_path(results_root, protocol_hash, code["code_hash"], float(p))
            record = _load_json(path)
            if not _valid_point_cache(
                record,
                protocol_hash,
                code["code_hash"],
                float(p),
                max_shots,
                max_failures,
            ):
                raise RuntimeError(f"point is incomplete or incompatible: {code['code_id']} p={p}")
            shots = int(record["completed_shots"])
            failures = int(record["failures_block"])
            block = failures / shots
            stop_reason = _point_stop_reason(record, max_shots, max_failures)
            if stop_reason == "max_failures" and failures == max_failures:
                block_lo, block_hi = _negative_binomial_interval(failures, shots, confidence)
                interval_method = "negative_binomial_exact"
            else:
                block_lo, block_hi = _clopper_pearson(failures, shots, confidence)
                interval_method = (
                    "clopper_pearson_exact"
                    if stop_reason == "max_shots"
                    else "clopper_pearson_at_realized_shots"
                )
            epsilon = _per_logical_rate(block, code["k"])
            epsilon_lo = _per_logical_rate(block_lo, code["k"])
            epsilon_hi = _per_logical_rate(block_hi, code["k"])
            rows.append(
                {
                    "code_id": code["code_id"],
                    "display_label": code["display_label"],
                    "is_benchmark": code["is_benchmark"],
                    "source": code["source"],
                    "code_hash": code["code_hash"],
                    "n": code["n"],
                    "k": code["k"],
                    "rate": code["rate"],
                    "distance_label": code["distance_label"],
                    "p": float(p),
                    "max_shots": max_shots,
                    "max_failures": max_failures,
                    "shots": shots,
                    "stop_reason": stop_reason,
                    "stopped_early": stop_reason == "max_failures",
                    "failures_x": int(record["failures_x"]),
                    "failures_z": int(record["failures_z"]),
                    "failures_block": failures,
                    "decoder_errors": int(record["decoder_errors"]),
                    "p_fail_x": int(record["failures_x"]) / shots,
                    "p_fail_z": int(record["failures_z"]) / shots,
                    "p_block": block,
                    "p_block_ci_low": block_lo,
                    "p_block_ci_high": block_hi,
                    "confidence_interval_method": interval_method,
                    "epsilon_logical": epsilon,
                    "epsilon_ci_low": epsilon_lo,
                    "epsilon_ci_high": epsilon_hi,
                    "zero_block_failures": failures == 0,
                    "checkpoint": str(path),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [key for key in rows[0].keys() if key != "checkpoint"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})


def _plot_errorbars(ax, x, estimate, lower, upper, zero_mask, color, marker) -> None:
    nonzero = ~zero_mask
    if np.any(nonzero):
        yerr = np.vstack((estimate[nonzero] - lower[nonzero], upper[nonzero] - estimate[nonzero]))
        ax.errorbar(
            x[nonzero],
            estimate[nonzero],
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=0.9,
            capsize=2.2,
            alpha=0.75,
            zorder=2,
        )
    if np.any(zero_mask):
        # The marker is placed at the exact upper confidence bound and the
        # downward limit arrow communicates that the point estimate itself is zero.
        y = upper[zero_mask]
        ax.errorbar(
            x[zero_mask],
            y,
            yerr=np.maximum(y * 0.35, np.finfo(float).tiny),
            fmt=marker,
            color=color,
            markerfacecolor="white",
            markersize=5.5,
            uplims=True,
            linestyle="none",
            capsize=2.2,
            zorder=4,
        )


def _plot_results(
    path_png: Path,
    path_pdf: Path,
    rows: list[dict[str, Any]],
    codes: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), sharex=True, constrained_layout=True)
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for index, code in enumerate(codes):
        code_rows = sorted((r for r in rows if r["code_hash"] == code["code_hash"]), key=lambda r: r["p"])
        x = np.array([r["p"] for r in code_rows], dtype=float)
        zero = np.array([r["zero_block_failures"] for r in code_rows], dtype=bool)
        color = "#1f77b4" if not code["is_benchmark"] else "#d62728"
        marker = markers[index % len(markers)]
        linestyle = "-" if not code["is_benchmark"] else "--"
        linewidth = 2.0 if not code["is_benchmark"] else 1.2

        for ax, estimate_key, low_key, high_key in (
            (axes[0], "p_block", "p_block_ci_low", "p_block_ci_high"),
            (axes[1], "epsilon_logical", "epsilon_ci_low", "epsilon_ci_high"),
        ):
            estimate = np.array([r[estimate_key] for r in code_rows], dtype=float)
            lower = np.array([r[low_key] for r in code_rows], dtype=float)
            upper = np.array([r[high_key] for r in code_rows], dtype=float)
            display = np.where(zero, upper, estimate)
            ax.plot(
                x,
                display,
                color=color,
                marker=marker,
                markerfacecolor="white" if code["is_benchmark"] else color,
                markersize=5.5,
                linestyle=linestyle,
                linewidth=linewidth,
                label=code["display_label"],
                zorder=3,
            )
            _plot_errorbars(ax, x, estimate, lower, upper, zero, color, marker)

    p_values = np.array(cfg["simulation"]["p_values"], dtype=float)
    if cfg["output"]["show_physical_reference"]:
        for ax in axes:
            ax.plot(p_values, p_values, color="0.45", linestyle=":", linewidth=1.25, label="logical rate = p")

    axes[0].set_title("Block logical error rate")
    axes[0].set_ylabel("Block failure probability")
    axes[1].set_title("Per-logical-qubit normalized rate")
    axes[1].set_ylabel(r"$\epsilon_L = 1-(1-p_{block})^{1/k}$")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("Physical depolarizing error rate p")
        ax.grid(True, which="major", alpha=0.25)
        ax.grid(True, which="minor", alpha=0.10)
    axes[0].legend(fontsize=8.2, loc="best")
    confidence = 100.0 * float(cfg["simulation"]["confidence_level"])
    max_shots = int(cfg["simulation"]["shots_per_point"])
    target_max_failures = cfg["simulation"].get("max_failures_per_point")
    has_target = any(not code["is_benchmark"] for code in codes)
    if has_target and target_max_failures is not None:
        budget_text = (
            f"target: up to {max_shots:,} shots or {int(target_max_failures):,} failures; "
            f"references: {max_shots:,} shots"
        )
    else:
        budget_text = f"{max_shots:,} shots/point"
    fig.suptitle(
        "CSS code-capacity depolarizing benchmark "
        f"({budget_text}; {confidence:g}% intervals)",
        fontsize=11.5,
    )
    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=int(cfg["output"]["png_dpi"]), facecolor="white")
    fig.savefig(path_pdf, facecolor="white")
    plt.close(fig)


def _public_code_metadata(code: dict[str, Any]) -> dict[str, Any]:
    metadata = {
        key: code[key]
        for key in (
            "code_id",
            "display_label",
            "source",
            "is_benchmark",
            "distance_label",
            "n",
            "k",
            "rank_x",
            "rank_z",
            "rate",
            "check_row_wt_x",
            "check_row_wt_z",
            "row_wt_max",
            "col_wt_max",
            "overall_weight",
            "code_hash",
        )
    }
    for key in ("upstream_npz_sha256", "reference_url", "source_url"):
        if key in code:
            metadata[key] = code[key]
    return metadata


def execute(
    cfg: dict[str, Any],
    target_override: str | None = None,
    benchmarks_only: bool = False,
) -> dict[str, Any]:
    """Run/resume a complete target-plus-benchmarks evaluation."""
    cfg = copy.deepcopy(cfg)
    _validate_config(cfg)
    started_at = _utc_now()
    results_root = Path(cfg["output"]["results_dir"]).expanduser().resolve()
    protocol = _protocol(cfg)
    protocol_hash = _sha256_json(protocol)
    sampling_policy = _sampling_policy(cfg)
    codes = load_codes(cfg, target_override, benchmarks_only=benchmarks_only)

    print("\nProtocol:", flush=True)
    print(f"  hash       : {protocol_hash}")
    print(f"  p values   : {protocol['p_values']}")
    print(f"  shots/point: {protocol['shots_per_point']:,}")
    print(
        "  decoder    : "
        f"{protocol['decoder']['bp_method']} BP({protocol['decoder']['bp_max_iter']}) + "
        f"{protocol['decoder']['osd_method']} order {protocol['decoder']['osd_order']}"
    )
    print("\nCodes:", flush=True)
    for code in codes:
        print(
            f"  {code['code_id']:<28} [[{code['n']},{code['k']}]] "
            f"hash={code['code_hash'][:12]} {'benchmark' if code['is_benchmark'] else 'target'}"
        )
    target_max_failures = sampling_policy["target_max_block_failures_per_point"]
    if any(not code["is_benchmark"] for code in codes) and target_max_failures is not None:
        print(
            f"\nAdaptive target stopping: up to {protocol['shots_per_point']:,} shots "
            f"or {target_max_failures:,} block logical failures per point."
        )
        print("Paper benchmark points remain fixed at the full shot budget.")

    code_cache_dir = results_root / "cache" / "prepared_codes"
    prepared_paths = {
        code["code_hash"]: _prepare_code_cache(code, code_cache_dir) for code in codes
    }

    tasks = []
    shots = int(cfg["simulation"]["shots_per_point"])
    for code in codes:
        max_failures = _max_failures_for_code(code, cfg)
        for p in cfg["simulation"]["p_values"]:
            cache_path = _point_cache_path(results_root, protocol_hash, code["code_hash"], float(p))
            cached = _load_json(cache_path)
            if _valid_point_cache(
                cached,
                protocol_hash,
                code["code_hash"],
                float(p),
                shots,
                max_failures,
            ):
                continue
            compatible = _compatible_point_cache(
                cached, protocol_hash, code["code_hash"], float(p), shots
            )
            tasks.append(
                {
                    "progress_id": len(tasks),
                    "initial_completed_shots": int(cached["completed_shots"]) if compatible else 0,
                    "initial_failures_block": int(cached["failures_block"]) if compatible else 0,
                    "cache_path": str(cache_path),
                    "prepared_path": str(prepared_paths[code["code_hash"]]),
                    "protocol_hash": protocol_hash,
                    "code_hash": code["code_hash"],
                    "code_id": code["code_id"],
                    "p": float(p),
                    "requested_shots": shots,
                    "max_failures": max_failures,
                    "batch_size": int(cfg["execution"]["batch_size"]),
                    "master_seed": int(cfg["simulation"]["master_seed"]),
                    "decoder_cfg": protocol["decoder"],
                }
            )

    requested_workers = int(cfg["execution"]["workers"])
    workers = requested_workers or min(4, os.cpu_count() or 1, max(1, len(tasks)))
    total_points = len(codes) * len(cfg["simulation"]["p_values"])
    total_shots = total_points * shots
    print(
        "\nWorkload: "
        f"{total_points} code/p points, up to {total_shots:,} total shots and "
        f"{2 * total_shots:,} sector decodes; "
        f"{len(tasks)} point(s) unfinished.",
        flush=True,
    )
    if tasks:
        progress_style = _resolved_progress_style(cfg["execution"].get("progress", "auto"))
        print(
            f"\nSimulation: {len(tasks)} unfinished code/p point(s), workers={workers}, "
            f"progress={progress_style}\n",
            flush=True,
        )
        _run_tasks(tasks, workers, progress_style)
    else:
        print("\nSimulation: every point is already cached; regenerating outputs.\n")

    rows = _collect_rows(codes, cfg, protocol_hash, results_root)
    if benchmarks_only:
        benchmark_ids = tuple(code["code_id"] for code in codes)
        if benchmark_ids == PAPER_BENCHMARK_NAMES:
            run_name = f"paper_benchmarks_{protocol_hash[:12]}"
        else:
            selected = "_".join(_safe_name(code_id) for code_id in benchmark_ids)
            run_name = f"paper_benchmarks_{selected}_{protocol_hash[:12]}"
    else:
        target = codes[0]
        run_name = f"{_safe_name(target['code_id'])}_{target['code_hash'][:8]}_{protocol_hash[:12]}"
    run_dir = results_root / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "logical_error_results.csv"
    json_path = run_dir / "logical_error_results.json"
    png_path = run_dir / "logical_error_curves.png"
    pdf_path = run_dir / "logical_error_curves.pdf"
    manifest_path = run_dir / "run_manifest.json"

    _write_csv(csv_path, rows)
    _atomic_json(
        json_path,
        {
            "protocol_hash": protocol_hash,
            "protocol": protocol,
            "sampling_policy": sampling_policy,
            "codes": [_public_code_metadata(code) for code in codes],
            "rows": rows,
        },
    )
    _plot_results(png_path, pdf_path, rows, codes, cfg)
    manifest = {
        "started_at": started_at,
        "completed_at": _utc_now(),
        "status": "complete",
        "run_mode": "benchmarks_only" if benchmarks_only else "target_plus_benchmarks",
        "protocol_hash": protocol_hash,
        "protocol": protocol,
        "sampling_policy": sampling_policy,
        "codes": [_public_code_metadata(code) for code in codes],
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": _package_version("scipy"),
            "matplotlib": _package_version("matplotlib"),
            "ldpc": _package_version("ldpc"),
            "workers": workers,
        },
        "outputs": {
            "csv": str(csv_path),
            "json": str(json_path),
            "png": str(png_path),
            "pdf": str(pdf_path),
        },
    }
    _atomic_json(manifest_path, manifest)

    print("\nComplete:")
    for key, path in manifest["outputs"].items():
        print(f"  {key:<4}: {path}")
    print(f"  manifest: {manifest_path}")
    return {
        "run_dir": run_dir,
        "csv": csv_path,
        "json": json_path,
        "png": png_path,
        "pdf": pdf_path,
        "manifest": manifest_path,
        "protocol_hash": protocol_hash,
        "rows": rows,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", help="target .npz path, filename/stem, or unique node id")
    parser.add_argument("--list", action="store_true", help="list available dist_tool/codes targets")
    parser.add_argument("--shots", type=int, help="override CONFIG simulation.shots_per_point")
    parser.add_argument(
        "--max-failures",
        type=int,
        help=(
            "target-only block-failure stopping threshold; 0 disables adaptive stopping "
            "(paper benchmarks always run all shots)"
        ),
    )
    parser.add_argument("--batch-size", type=int, help="override CONFIG execution.batch_size")
    parser.add_argument("--workers", type=int, help="override CONFIG execution.workers")
    parser.add_argument(
        "--progress",
        choices=("auto", "bars", "log", "off"),
        help="progress display: auto (TTY bars/job-log lines), bars, log, or off",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-benchmarks", action="store_true", help="run only the target code")
    mode.add_argument(
        "--benchmarks-only",
        action="store_true",
        help="run the configured paper BB references without requiring a target",
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=tuple(BENCHMARKS),
        help=(
            "with --benchmarks-only, restrict the run to this built-in benchmark; "
            "repeat to select more than one"
        ),
    )
    parser.add_argument("--results-dir", help="override CONFIG output.results_dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = copy.deepcopy(CONFIG)
    if args.list:
        for name in list_targets(cfg["codes_dir"]):
            print(name)
        return 0
    if args.benchmarks_only and args.target:
        print("ERROR: do not pass a target with --benchmarks-only", file=sys.stderr)
        return 2
    if args.benchmark and not args.benchmarks_only:
        print("ERROR: --benchmark requires --benchmarks-only", file=sys.stderr)
        return 2
    if args.benchmark:
        cfg["benchmark_names"] = list(dict.fromkeys(args.benchmark))
    if args.shots is not None:
        cfg["simulation"]["shots_per_point"] = args.shots
    if args.max_failures is not None:
        cfg["simulation"]["max_failures_per_point"] = (
            None if args.max_failures == 0 else args.max_failures
        )
    if args.batch_size is not None:
        cfg["execution"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["execution"]["workers"] = args.workers
    if args.progress is not None:
        cfg["execution"]["progress"] = args.progress
    if args.no_benchmarks:
        cfg["include_benchmarks"] = False
    if args.results_dir:
        cfg["output"]["results_dir"] = args.results_dir
    try:
        execute(cfg, target_override=args.target, benchmarks_only=args.benchmarks_only)
    except KeyboardInterrupt:
        print("\nInterrupted. Completed work is checkpointed; run the same command to resume.")
        return 130
    except Exception as exc:  # concise CLI error; tests call execute() directly for tracebacks
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
