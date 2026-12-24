from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .core import (
    CodeData,
    Schedule,
    audit_code,
    css_schedule_order_violations,
    compile_memory_circuit,
    compile_schedule,
    cyclic_group_candidate_schedules,
    cyclic_group_layers,
    schedule_to_json,
    schedule_from_json,
    sha256_json,
    validate_compiled_circuit,
    validate_schedule,
    write_json,
)
from .distance import estimate_circuit_distance


def load_protocol(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        protocol = json.load(handle)
    if not isinstance(protocol, dict) or not protocol.get("protocol_id"):
        raise ValueError("protocol must be a JSON object with protocol_id")
    protocol = copy.deepcopy(protocol)
    protocol["protocol_path"] = str(path)
    protocol["protocol_hash"] = sha256_json(
        {key: value for key, value in protocol.items() if key not in {"protocol_path", "protocol_hash"}}
    )
    return protocol


def _check_required_packages(protocol: dict[str, Any]) -> None:
    """Enforce explicitly pinned runtimes, including direct single-code runs."""
    for package, expected in protocol.get("required_package_versions", {}).items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError(f"protocol requires {package}=={expected}; package is missing") from exc
        if actual != expected:
            raise ValueError(f"protocol requires {package}=={expected}, got {actual}")


def _rounds(protocol: dict[str, Any], code: CodeData, distance: int | None) -> int:
    expected_distances = protocol.get("expected_code_distances")
    if expected_distances is not None:
        if code.code_id not in expected_distances:
            raise ValueError(f"code {code.code_id!r} is not part of this follow-up protocol")
        expected = int(expected_distances[code.code_id])
        if distance != expected:
            raise ValueError(f"{code.code_id} requires --distance {expected}, got {distance!r}")
    value = protocol["rounds"]
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("protocol rounds must be positive")
        return value
    if value == "distance":
        if distance is None or distance <= 0:
            raise ValueError("the paper protocol requires --distance for rounds='distance'")
        return int(distance)
    raise ValueError(f"unsupported rounds policy {value!r}")


def _protocol_idle_factor(protocol: dict[str, Any]) -> float:
    """Read the idle-noise factor; absent means the model without idle noise."""
    factor = float(protocol.get("idle_noise_factor", 0.0))
    if factor < 0:
        raise ValueError("idle_noise_factor must be non-negative")
    if factor > 0 and "no_idle" in str(protocol.get("noise_model", "")):
        raise ValueError(
            "protocol declares a no-idle noise model but sets idle_noise_factor > 0"
        )
    return factor


def _decoder_specs(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cfg = protocol["decoder"]
    common = {
        "max_iter": int(cfg["max_iter"]),
        "bp_method": str(cfg["bp_method"]),
        "ms_scaling_factor": float(cfg["ms_scaling_factor"]),
        "schedule": str(cfg["schedule"]),
        "omp_thread_count": int(cfg["omp_thread_count"]),
    }
    detectors = str(cfg.get("detectors", "all"))
    if detectors == "memory_basis":
        # Only recorded when enabled, so protocols without it keep their decoder names.
        common["detectors"] = detectors
    elif detectors != "all":
        raise ValueError(f"unsupported decoder detector set {detectors!r}")
    kinds = [str(cfg["primary"])]
    if cfg.get("cross_check_enabled", False):
        kinds.append(str(cfg.get("cross_check", "bp_osd0")))
    result = {}
    for kind in dict.fromkeys(kinds):
        if kind == "bp_lsd":
            options = {**common, "lsd_order": int(cfg.get("lsd_order", 0))}
        elif kind == "bp_osd0":
            options = {
                **common,
                "osd_method": str(cfg.get("osd_method", "osd0")),
                "osd_order": int(cfg.get("osd_order", 0)),
            }
        else:
            raise ValueError(f"unsupported decoder kind {kind!r}")
        name = f"{kind}_{sha256_json(options)[:10]}"
        result[name] = {"kind": kind, **options}
    return result


def _decoder_map(protocol: dict[str, Any]) -> dict[str, Any]:
    from ldpc.sinter_decoders import SinterBpOsdDecoder, SinterLsdDecoder

    result: dict[str, Any] = {}
    for name, spec in _decoder_specs(protocol).items():
        options = dict(spec)
        kind = options.pop("kind")
        if "detectors" in options:
            raise ValueError("decoder.detectors='memory_basis' requires the persistent_cpu backend")
        if kind == "bp_lsd":
            result[name] = SinterLsdDecoder(**options)
        elif kind == "bp_osd0":
            result[name] = SinterBpOsdDecoder(**options)
        else:  # pragma: no cover - guarded by _decoder_specs
            raise ValueError(f"unsupported decoder kind {kind!r}")
    return result


def _validate_primary_decoder(protocol: dict[str, Any], decoder_names: Iterable[str]) -> None:
    primary = str(protocol["decoder"]["primary"])
    if not any(name.startswith(primary + "_") for name in decoder_names):
        raise ValueError(f"primary decoder {primary!r} is not configured")


def _decoder_enabled_for_task(
    protocol: dict[str, Any],
    decoder_name: str,
    *,
    p: float,
    schedule_label: str,
    schedule_labels: Iterable[str],
) -> bool:
    if decoder_name.startswith(str(protocol["decoder"]["primary"]) + "_"):
        return True
    if not decoder_name.startswith("bp_osd0_"):
        return True
    decoder_cfg = protocol["decoder"]
    allowed_p = {
        float(value) for value in decoder_cfg.get("cross_check_p_values", protocol["p_values"])
    }
    allowed_schedules = set(decoder_cfg.get("cross_check_schedules", schedule_labels))
    return p in allowed_p and schedule_label in allowed_schedules


def _clopper_pearson(failures: int, shots: int, confidence: float) -> tuple[float, float]:
    if shots <= 0:
        return 0.0, 1.0
    from scipy.stats import beta

    alpha = 1.0 - confidence
    lower = 0.0 if failures == 0 else float(beta.ppf(alpha / 2, failures, shots - failures + 1))
    upper = 1.0 if failures == shots else float(
        beta.ppf(1 - alpha / 2, failures + 1, shots - failures)
    )
    return lower, upper


def _per_round(probability: float, rounds: int) -> float:
    if probability <= 0:
        return 0.0
    if probability >= 1:
        return 1.0
    return -math.expm1(math.log1p(-probability) / rounds)


def _per_logical(probability: float, k: int) -> float:
    if probability <= 0:
        return 0.0
    if probability >= 1:
        return 1.0
    return -math.expm1(math.log1p(-probability) / k)


def select_structured_schedule(
    code: CodeData,
    protocol: dict[str, Any],
    *,
    output_dir: Path,
) -> tuple[Schedule | None, dict[str, Any]]:
    cfg = protocol["schedule_search"]
    distance_cfg = protocol["distance_screen"]
    cache_path = output_dir / "structured_schedule_search.json"
    schedule_search_hash = sha256_json(cfg)
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("matrix_hash") == code.matrix_hash
                and (
                    cached.get("schedule_search_hash") == schedule_search_hash
                    or (
                        cached.get("schedule_search_hash") is None
                        and cached.get("winner_schedule", {}).get("metadata", {}).get("seed")
                        == int(cfg["seed"])
                    )
                )
                and cached.get("winner_schedule")
            ):
                schedule = schedule_from_json(cached["winner_schedule"])
                validate_schedule(code, schedule)
                ordering_violations = css_schedule_order_violations(code, schedule)
                if not ordering_violations:
                    return schedule, cached
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    try:
        cyclic_group_layers(code)
        candidates = cyclic_group_candidate_schedules(
            code,
            seed=int(cfg["seed"]),
            candidates=int(cfg["candidates"]),
        )
    except ValueError as exc:
        return None, {"available": False, "reason": str(exc), "tested": 0, "valid": 0}
    tested = 0
    valid = 0
    rejections: defaultdict[str, int] = defaultdict(int)
    winner: Schedule | None = None
    winner_screen: dict[str, Any] | None = None
    for candidate in candidates:
        tested += 1
        violations = css_schedule_order_violations(code, candidate)
        if violations:
            rejections["css_ordering_parity_violation"] += 1
            continue
        screens: dict[str, Any] = {}
        try:
            for basis in ("X", "Z"):
                compiled = compile_memory_circuit(
                    code,
                    candidate,
                    basis=basis,
                    rounds=int(distance_cfg["rounds"]),
                    p=float(distance_cfg["p"]),
                    idle_noise_factor=_protocol_idle_factor(protocol),
                )
                validate_compiled_circuit(compiled, shots=2)
                # Candidate selection only performs the exhaustive weight-1/2
                # screen. The expensive graphlike/random screen is run once on
                # the selected schedule below.
                screens[basis] = estimate_circuit_distance(
                    compiled.circuit,
                    max_exact_weight=int(distance_cfg["max_exact_weight"]),
                    random_weight3_trials=0,
                    seed=int(cfg["seed"]),
                    include_graphlike=False,
                )
        except (ValueError, RuntimeError) as exc:
            rejections[type(exc).__name__ + ": " + str(exc).splitlines()[0][:160]] += 1
            continue
        valid += 1
        harmful = [
            screens[basis]["full_dem_low_weight_search"]["harmful_witness_weight"]
            for basis in ("X", "Z")
        ]
        if any(value is not None for value in harmful):
            rejections["harmful_fault_weight_le_2"] += 1
            continue
        winner = candidate
        winner_screen = screens
        break

    summary = {
        "matrix_hash": code.matrix_hash,
        "protocol_hash": protocol["protocol_hash"],
        "schedule_search_hash": schedule_search_hash,
        "available": winner is not None,
        "tested": tested,
        "valid_deterministic_circuits": valid,
        "rejections": dict(rejections),
        "selection_rule": "first deterministic cyclic candidate with no harmful weight-1/2 DEM fault",
        "winner_schedule": schedule_to_json(winner) if winner else None,
        "winner_selection_screen": winner_screen,
    }
    write_json(cache_path, summary)
    return winner, summary


def compile_and_screen_schedules(
    code: CodeData,
    protocol: dict[str, Any],
    *,
    rounds: int,
    output_dir: Path,
) -> tuple[dict[str, Schedule], dict[str, Any]]:
    distance_cfg = protocol["distance_screen"]
    schedules: dict[str, Schedule] = {}
    reports: dict[str, Any] = {}
    requested = list(protocol.get("schedules", ["generic"]))

    if "generic" in requested:
        generic = compile_schedule(code, "generic")
        assert isinstance(generic, Schedule)
        schedules["generic"] = generic
    if "cyclic_group" in requested:
        structured, search_report = select_structured_schedule(code, protocol, output_dir=output_dir)
        reports["structured_schedule_search"] = search_report
        if structured is not None:
            schedules["cyclic_group"] = structured
    if "smt_global" in requested:
        from .smt_schedule import load_cached_schedule, obtain_schedule, shared_cache_path

        smt_cfg = protocol.get("smt_schedule", {})
        if smt_cfg.get("require_cached", False):
            smt_schedule, smt_report = load_cached_schedule(code, shared_cache_path(code))
            if smt_schedule is None:
                raise ValueError(f"missing or invalid frozen SMT schedule for {code.code_id}")
        else:
            smt_schedule, smt_report = obtain_schedule(
                code,
                seed=int(smt_cfg.get("seed", 20260805)),
                workers=int(smt_cfg.get("workers", 16)),
                max_seconds_per_step=float(smt_cfg.get("max_seconds_per_step", 1800.0)),
            )
        write_json(output_dir / "smt_schedule_search.json", smt_report)
        reports["smt_schedule_search"] = smt_report
        if smt_schedule is not None:
            schedules["smt_global"] = smt_schedule

    for label, schedule in schedules.items():
        schedule_dir = output_dir / "circuits" / label
        schedule_dir.mkdir(parents=True, exist_ok=True)
        write_json(schedule_dir / "schedule.json", schedule_to_json(schedule))
        distance_reports: dict[str, Any] = {}
        validation_reports: dict[str, Any] = {}
        for basis in ("X", "Z"):
            distance_compiled = compile_memory_circuit(
                code,
                schedule,
                basis=basis,
                rounds=int(distance_cfg["rounds"]),
                p=float(distance_cfg["p"]),
                idle_noise_factor=_protocol_idle_factor(protocol),
            )
            validation_reports[basis] = validate_compiled_circuit(distance_compiled)
            distance_reports[basis] = estimate_circuit_distance(
                distance_compiled.circuit,
                max_exact_weight=int(distance_cfg["max_exact_weight"]),
                random_weight3_trials=int(distance_cfg["random_weight3_trials"]),
                seed=int(protocol["schedule_search"]["seed"]),
                include_graphlike=bool(distance_cfg.get("graphlike", True)),
            )
            (schedule_dir / f"memory_{basis.lower()}_r{rounds}_p0.stim").write_text(
                str(
                    compile_memory_circuit(
                        code,
                        schedule,
                        basis=basis,
                        rounds=rounds,
                        p=0.0,
                        idle_noise_factor=_protocol_idle_factor(protocol),
                    ).circuit
                ),
                encoding="utf-8",
            )
        write_json(schedule_dir / "validation.json", validation_reports)
        write_json(schedule_dir / "circuit_distance_screen.json", distance_reports)
        reports[label] = {
            "schedule": schedule_to_json(schedule),
            "validation": validation_reports,
            "distance_screen": distance_reports,
        }
    return schedules, reports


def _task_rows(
    *,
    code: CodeData,
    protocol: dict[str, Any],
    schedules: dict[str, Schedule],
    rounds: int,
    output_dir: Path,
) -> list[dict[str, Any]]:
    backend = str(protocol["monte_carlo"].get("backend", "sinter"))
    if backend == "persistent_cpu":
        return _persistent_cpu_task_rows(
            code=code,
            protocol=protocol,
            schedules=schedules,
            rounds=rounds,
            output_dir=output_dir,
        )
    if backend != "sinter":
        raise ValueError(f"unsupported Monte Carlo backend {backend!r}")

    import sinter

    custom_decoders = _decoder_map(protocol)
    decoder_names = list(custom_decoders)
    _validate_primary_decoder(protocol, decoder_names)

    tasks: list[Any] = []
    circuit_lookup: dict[tuple[str, str, float], Any] = {}
    for schedule_label, schedule in schedules.items():
        for basis in ("X", "Z"):
            for p in (float(v) for v in protocol["p_values"]):
                compiled = compile_memory_circuit(
                    code,
                    schedule,
                    basis=basis,
                    rounds=rounds,
                    p=p,
                    idle_noise_factor=_protocol_idle_factor(protocol),
                )
                validate_compiled_circuit(compiled, shots=2)
                circuit_lookup[(schedule_label, basis, p)] = compiled
                artifact = output_dir / "circuits" / schedule_label / f"memory_{basis.lower()}_r{rounds}_p{p:.8g}.stim"
                artifact.write_text(str(compiled.circuit), encoding="utf-8")
                write_json(artifact.with_suffix(".metrics.json"), compiled.metrics)
                for decoder_name in decoder_names:
                    if not _decoder_enabled_for_task(
                        protocol,
                        decoder_name,
                        p=p,
                        schedule_label=schedule_label,
                        schedule_labels=schedules.keys(),
                    ):
                        continue
                    tasks.append(
                        sinter.Task(
                            circuit=compiled.circuit,
                            detector_error_model=compiled.circuit.detector_error_model(
                                decompose_errors=False,
                                allow_gauge_detectors=False,
                                approximate_disjoint_errors=False,
                            ),
                            decoder=decoder_name,
                            json_metadata={
                                "code_id": code.code_id,
                                "schedule": schedule_label,
                                "basis": basis,
                                "p": p,
                                "rounds": rounds,
                                "n": code.n,
                                "k": code.k,
                                "protocol_id": protocol["protocol_id"],
                            },
                        )
                    )

    mc = protocol["monte_carlo"]
    resume_path = output_dir / "sinter_resume.csv"
    _repair_sinter_resume_file(resume_path)
    current_task_ids = {task.strong_id() for task in tasks}
    stats = sinter.collect(
        num_workers=int(mc["num_workers"]),
        tasks=tasks,
        save_resume_filepath=resume_path,
        print_progress=True,
        max_shots=int(mc["max_shots"]),
        max_errors=None if mc.get("max_errors") is None else int(mc["max_errors"]),
        max_batch_size=int(mc["max_batch_size"]),
        start_batch_size=int(mc["start_batch_size"]),
        custom_decoders=custom_decoders,
        hint_num_tasks=len(tasks),
    )

    confidence = float(mc["confidence_level"])
    rows: list[dict[str, Any]] = []
    for stat in stats:
        if stat.strong_id not in current_task_ids or stat.decoder not in custom_decoders:
            continue
        metadata = dict(stat.json_metadata)
        shots = int(stat.shots - stat.discards)
        errors = int(stat.errors)
        probability = errors / shots if shots else 0.0
        lower, upper = _clopper_pearson(errors, shots, confidence)
        row = {
            **metadata,
            "decoder": stat.decoder,
            "strong_id": stat.strong_id,
            "shots": shots,
            "discards": int(stat.discards),
            "failures": errors,
            "experiment_block_ler": probability,
            "experiment_ci_low": lower,
            "experiment_ci_high": upper,
            "block_ler_per_round": _per_round(probability, rounds),
            "block_ler_per_round_ci_low": _per_round(lower, rounds),
            "block_ler_per_round_ci_high": _per_round(upper, rounds),
            "per_logical_per_round": _per_logical(_per_round(probability, rounds), code.k),
            "seconds": float(stat.seconds),
            "shots_per_second": shots / stat.seconds if stat.seconds else None,
            "zero_failure_upper_bound": errors == 0,
        }
        rows.append(row)
    rows.sort(key=lambda row: (row["decoder"], row["schedule"], row["p"], row["basis"]))
    return rows


def _persistent_cpu_task_rows(
    *,
    code: CodeData,
    protocol: dict[str, Any],
    schedules: dict[str, Schedule],
    rounds: int,
    output_dir: Path,
) -> list[dict[str, Any]]:
    from .persistent_cpu import run_persistent_tasks

    decoder_specs = _decoder_specs(protocol)
    decoder_names = list(decoder_specs)
    _validate_primary_decoder(protocol, decoder_names)
    tasks: list[dict[str, Any]] = []
    for schedule_label, schedule in schedules.items():
        for basis in ("X", "Z"):
            for p in (float(value) for value in protocol["p_values"]):
                compiled = compile_memory_circuit(
                    code,
                    schedule,
                    basis=basis,
                    rounds=rounds,
                    p=p,
                    idle_noise_factor=_protocol_idle_factor(protocol),
                )
                validate_compiled_circuit(compiled, shots=2)
                artifact = (
                    output_dir
                    / "circuits"
                    / schedule_label
                    / f"memory_{basis.lower()}_r{rounds}_p{p:.8g}.stim"
                )
                circuit_text = str(compiled.circuit)
                artifact.write_text(circuit_text, encoding="utf-8")
                write_json(artifact.with_suffix(".metrics.json"), compiled.metrics)
                dem = compiled.circuit.detector_error_model(
                    decompose_errors=False,
                    allow_gauge_detectors=False,
                    approximate_disjoint_errors=False,
                )
                dem_path = artifact.with_suffix(".dem")
                dem_text = str(dem)
                dem_path.write_text(dem_text, encoding="utf-8")
                circuit_hash = hashlib.sha256(circuit_text.encode("utf-8")).hexdigest()
                dem_hash = hashlib.sha256(dem_text.encode("utf-8")).hexdigest()
                metadata = {
                    "code_id": code.code_id,
                    "schedule": schedule_label,
                    "basis": basis,
                    "p": p,
                    "rounds": rounds,
                    "n": code.n,
                    "k": code.k,
                    "protocol_id": protocol["protocol_id"],
                }
                for decoder_name, decoder_config in decoder_specs.items():
                    if not _decoder_enabled_for_task(
                        protocol,
                        decoder_name,
                        p=p,
                        schedule_label=schedule_label,
                        schedule_labels=schedules.keys(),
                    ):
                        continue
                    tasks.append(
                        {
                            "circuit_path": str(artifact.resolve()),
                            "dem_path": str(dem_path.resolve()),
                            "circuit_hash": circuit_hash,
                            "dem_hash": dem_hash,
                            "decoder": decoder_name,
                            "decoder_config": decoder_config,
                            "metadata": metadata,
                        }
                    )

    # Finish the high-error points first. They usually reach max_errors
    # quickly and provide an early end-to-end curve/throughput sanity check
    # before the expensive low-p tails consume the compute budget.
    tasks.sort(
        key=lambda task: (
            -float(task["metadata"]["p"]),
            str(task["metadata"]["schedule"]),
            str(task["metadata"]["basis"]),
            str(task["decoder"]),
        )
    )
    mc = protocol["monte_carlo"]
    states = run_persistent_tasks(
        tasks,
        monte_carlo=mc,
        resume_path=output_dir / "persistent_cpu_resume.json",
    )
    confidence = float(mc["confidence_level"])
    rows: list[dict[str, Any]] = []
    for state in states:
        metadata = dict(state["metadata"])
        shots = int(state["shots"])
        errors = int(state["failures"])
        probability = errors / shots if shots else 0.0
        lower, upper = _clopper_pearson(errors, shots, confidence)
        wall_seconds = float(state["wall_seconds"])
        worker_seconds = float(state["worker_seconds"])
        row = {
            **metadata,
            "backend": "persistent_cpu",
            "decoder": state["decoder"],
            "strong_id": state["task_id"],
            "shots": shots,
            "discards": 0,
            "failures": errors,
            "experiment_block_ler": probability,
            "experiment_ci_low": lower,
            "experiment_ci_high": upper,
            "block_ler_per_round": _per_round(probability, rounds),
            "block_ler_per_round_ci_low": _per_round(lower, rounds),
            "block_ler_per_round_ci_high": _per_round(upper, rounds),
            "per_logical_per_round": _per_logical(_per_round(probability, rounds), code.k),
            "seconds": wall_seconds,
            "wall_seconds": wall_seconds,
            "worker_seconds": worker_seconds,
            "shots_per_second": shots / wall_seconds if wall_seconds else None,
            "shots_per_worker_second": shots / worker_seconds if worker_seconds else None,
            "observable_errors": int(state["observable_errors"]),
            "bp_converged_shots": int(state["bp_converged_shots"]),
            "fallback_shots": int(state["fallback_shots"]),
            "bp_converged_fraction": (
                int(state["bp_converged_shots"]) / shots if shots else None
            ),
            "completed_batches": int(state["completed_batches"]),
            "invalid_corrections": int(state["invalid_corrections"]),
            "zero_failure_upper_bound": errors == 0,
        }
        rows.append(row)
    rows.sort(key=lambda row: (row["decoder"], row["schedule"], row["p"], row["basis"]))
    return rows


def _repair_sinter_resume_file(path: Path) -> int:
    """Drop incomplete CSV rows left by an interrupted Sinter worker.

    Sinter appends atomically at row granularity during normal completion, but
    killing a Windows worker can leave a partial final row. Validate each row
    independently before passing the file back to Sinter.
    """
    if not path.is_file():
        return 0
    import sinter

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    valid: list[str] = []
    removed = 0
    for line in lines[1:]:
        if not line.strip():
            continue
        try:
            parsed = sinter.read_stats_from_csv_files(io.StringIO(sinter.CSV_HEADER + "\n" + line + "\n"))
            if len(parsed) != 1:
                raise ValueError("row did not contain exactly one task stat")
        except Exception:
            removed += 1
            continue
        valid.append(line)
    if removed:
        tmp = path.with_name(path.name + ".repaired")
        tmp.write_text(sinter.CSV_HEADER + "\n" + "\n".join(valid) + ("\n" if valid else ""), encoding="utf-8")
        tmp.replace(path)
    return removed


def _combined_rows(rows: Iterable[dict[str, Any]], confidence: float) -> list[dict[str, Any]]:
    groups: defaultdict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["decoder"], row["schedule"], float(row["p"]))].append(row)
    result: list[dict[str, Any]] = []
    for (decoder, schedule, p), values in sorted(groups.items()):
        shots = sum(int(value["shots"]) for value in values)
        failures = sum(int(value["failures"]) for value in values)
        rounds_set = {int(value["rounds"]) for value in values}
        if len(rounds_set) != 1:
            raise ValueError("cannot combine basis results with different round counts")
        rounds = rounds_set.pop()
        k = int(values[0]["k"])
        probability = failures / shots if shots else 0.0
        lower, upper = _clopper_pearson(failures, shots, confidence)
        per_round = _per_round(probability, rounds)
        result.append(
            {
                "decoder": decoder,
                "schedule": schedule,
                "p": p,
                "basis": "X+Z",
                "rounds": rounds,
                "shots": shots,
                "failures": failures,
                "experiment_block_ler": probability,
                "block_ler_per_round": per_round,
                "block_ler_per_round_ci_low": _per_round(lower, rounds),
                "block_ler_per_round_ci_high": _per_round(upper, rounds),
                "per_logical_per_round": _per_logical(per_round, k),
                "zero_failure_upper_bound": failures == 0,
            }
        )
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    styles = ["o-", "s--", "^-", "D--"]
    for style, (decoder, schedule) in zip(
        styles,
        sorted(
            {
                (row["decoder"], row["schedule"])
                for row in rows
            }
        ),
    ):
        points = sorted(
            [row for row in rows if row["decoder"] == decoder and row["schedule"] == schedule],
            key=lambda row: row["p"],
        )
        x = np.array([row["p"] for row in points], dtype=float)
        y = np.array(
            [
                row["block_ler_per_round_ci_high"]
                if row["zero_failure_upper_bound"]
                else row["block_ler_per_round"]
                for row in points
            ],
            dtype=float,
        )
        low = np.array([row["block_ler_per_round_ci_low"] for row in points], dtype=float)
        high = np.array([row["block_ler_per_round_ci_high"] for row in points], dtype=float)
        lower_error = np.maximum(0, y - low)
        upper_error = np.maximum(0, high - y)
        ax.errorbar(x, y, yerr=[lower_error, upper_error], fmt=style, capsize=3, label=f"{schedule} / {decoder}")
        for px, py, row in zip(x, y, points):
            if row["zero_failure_upper_bound"]:
                ax.annotate("↓", (px, py), ha="center", va="top", fontsize=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Physical circuit error rate p")
    ax.set_ylabel("Block logical error rate per SE round")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_code_capacity_development(
    code: CodeData,
    protocol: dict[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any] | None:
    cfg = protocol.get("code_capacity", {})
    if not cfg.get("enabled", False):
        return None
    if cfg.get("use_existing_paper_profile", False):
        return {
            "skipped": True,
            "reason": "paper profile requested; run logical_error_benchmark/run_benchmark.py separately",
        }

    from logical_error_benchmark import run_benchmark as code_capacity

    effective = copy.deepcopy(code_capacity.CONFIG)
    effective["target"] = str(code.path)
    effective["include_benchmarks"] = False
    effective["simulation"]["p_values"] = [float(v) for v in cfg["p_values"]]
    effective["simulation"]["shots_per_point"] = int(cfg["shots_per_point"])
    effective["simulation"]["max_failures_per_point"] = int(cfg["max_failures_per_point"])
    effective["simulation"]["bp_max_iter"] = int(cfg["bp_max_iter"])
    effective["simulation"]["osd_method"] = str(cfg["osd_method"])
    effective["simulation"]["osd_order"] = int(cfg["osd_order"])
    effective["execution"]["workers"] = int(cfg["workers"])
    effective["execution"]["batch_size"] = int(cfg["batch_size"])
    effective["execution"]["progress"] = "log"
    effective["output"]["results_dir"] = str(output_dir / "code_capacity")
    return code_capacity.execute(effective)


def run_pipeline(
    code: CodeData,
    protocol: dict[str, Any],
    *,
    results_root: str | Path,
    distance: int | None,
    skip_code_capacity: bool = False,
    skip_monte_carlo: bool = False,
) -> dict[str, Any]:
    rounds = _rounds(protocol, code, distance)
    _check_required_packages(protocol)
    output_dir = Path(results_root).resolve() / protocol["protocol_id"] / code.code_id
    existing_manifest = output_dir / "run_manifest.json"
    if (protocol.get("expected_code_distances") or protocol.get("expected_code_ids")) and existing_manifest.is_file():
        previous = json.loads(existing_manifest.read_text(encoding="utf-8"))
        expected_identity = {
            "protocol_hash": protocol["protocol_hash"],
            "code_id": code.code_id,
            "matrix_hash": code.matrix_hash,
            "rounds": rounds,
        }
        changed = [key for key, value in expected_identity.items() if previous.get(key) != value]
        previous_versions = previous.get("package_versions", {})
        changed.extend(
            f"package_versions.{package}"
            for package, expected in protocol.get("required_package_versions", {}).items()
            if previous_versions.get(package) != expected
        )
        if changed:
            raise ValueError(
                f"refusing to overwrite incompatible follow-up results in {output_dir}: "
                + ", ".join(changed)
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(protocol["protocol_path"], output_dir / "protocol_source.json")
    write_json(
        output_dir / "protocol.json",
        {key: value for key, value in protocol.items() if key != "protocol_path"},
    )

    manifest = {
        "protocol_id": protocol["protocol_id"],
        "protocol_hash": protocol["protocol_hash"],
        "code_id": code.code_id,
        "code_path": str(code.path),
        "matrix_hash": code.matrix_hash,
        "n": code.n,
        "k": code.k,
        "distance_input": distance,
        "rounds": rounds,
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "monte_carlo_backend": protocol["monte_carlo"].get("backend", "sinter"),
        "monte_carlo_workers": int(protocol["monte_carlo"]["num_workers"]),
    }
    manifest["package_versions"] = {}
    for package in ("numpy", "scipy", "stim", "sinter", "ldpc"):
        try:
            manifest["package_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            manifest["package_versions"][package] = None
    write_json(output_dir / "run_manifest.json", manifest)
    audit = audit_code(code)
    write_json(output_dir / "code_audit.json", audit)
    np.savez_compressed(output_dir / "logical_basis.npz", Lx=code.lx, Lz=code.lz)

    code_capacity_result = None
    if not skip_code_capacity:
        code_capacity_result = run_code_capacity_development(code, protocol, output_dir=output_dir)
        if code_capacity_result is not None:
            write_json(
                output_dir / "code_capacity_summary.json",
                {
                    "run_dir": str(code_capacity_result.get("run_dir"))
                    if isinstance(code_capacity_result, dict) and code_capacity_result.get("run_dir") is not None
                    else None,
                    "protocol_hash": code_capacity_result.get("protocol_hash") if isinstance(code_capacity_result, dict) else None,
                    "rows": code_capacity_result.get("rows") if isinstance(code_capacity_result, dict) else None,
                    "skipped": code_capacity_result.get("skipped", False) if isinstance(code_capacity_result, dict) else False,
                    "reason": code_capacity_result.get("reason") if isinstance(code_capacity_result, dict) else None,
                },
            )

    schedules, circuit_reports = compile_and_screen_schedules(
        code,
        protocol,
        rounds=rounds,
        output_dir=output_dir,
    )
    write_json(output_dir / "circuit_reports.json", circuit_reports)

    rows: list[dict[str, Any]] = []
    combined: list[dict[str, Any]] = []
    existing_results_path = output_dir / "circuit_level_results.json"
    if skip_monte_carlo and existing_results_path.is_file():
        existing_results = json.loads(existing_results_path.read_text(encoding="utf-8"))
        rows = list(existing_results.get("basis_rows", []))
        combined = list(existing_results.get("combined_rows", []))
    elif not skip_monte_carlo:
        rows = _task_rows(
            code=code,
            protocol=protocol,
            schedules=schedules,
            rounds=rounds,
            output_dir=output_dir,
        )
        combined = _combined_rows(rows, float(protocol["monte_carlo"]["confidence_level"]))
        write_json(existing_results_path, {"basis_rows": rows, "combined_rows": combined})
        _write_csv(output_dir / "circuit_level_results.csv", rows)
        _write_csv(output_dir / "circuit_level_combined.csv", combined)
        _plot(combined, output_dir / "circuit_level_ler.png", f"{code.code_id} circuit-level memory")

    summary = {
        "output_dir": str(output_dir),
        "manifest": manifest,
        "audit": audit,
        "schedules": list(schedules),
        "circuit_level_rows": len(rows),
        "combined_rows": combined,
        "development_only": "development" in protocol["protocol_id"],
    }
    write_json(output_dir / "summary.json", summary)
    return summary
