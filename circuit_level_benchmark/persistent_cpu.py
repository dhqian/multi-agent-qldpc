from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Iterable


_WORKER: dict[str, Any] = {}
_MEASUREMENT_BASIS = {"M": "Z", "MR": "Z", "MX": "X", "MRX": "X"}


def detector_bases(circuit: Any) -> list[str]:
    """Return 'X' or 'Z' for every detector, from the bases of the measurements it compares."""
    measurements: list[str] = []
    bases: list[str] = []
    for instruction in circuit.flattened():
        if instruction.name in _MEASUREMENT_BASIS:
            measurements += [_MEASUREMENT_BASIS[instruction.name]] * len(instruction.targets_copy())
        elif instruction.name == "DETECTOR":
            kinds = {measurements[target.value] for target in instruction.targets_copy()}
            if len(kinds) != 1:
                raise ValueError(f"detector {len(bases)} compares measurements in bases {sorted(kinds)}")
            bases.append(kinds.pop())
    if len(measurements) != circuit.num_measurements:
        raise ValueError("circuit contains measurements other than M, MR, MX and MRX")
    return bases


def restrict_to_detectors(check_matrix: Any, observables_matrix: Any, priors: Iterable[float], rows: Any):
    """Keep only the detector rows ``rows`` of a DEM check matrix.

    Columns that touch neither a kept detector nor an observable are dropped;
    columns with identical kept detectors and observables are merged as
    independent flips, q <- q(1-p) + p(1-q).
    """
    import numpy as np
    from scipy.sparse import csc_matrix

    checks = csc_matrix(check_matrix[rows, :])
    observables = csc_matrix(observables_matrix)
    checks.sort_indices()
    observables.sort_indices()
    merged: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for column, prior in enumerate(priors):
        key = (
            tuple(checks.indices[checks.indptr[column]:checks.indptr[column + 1]].tolist()),
            tuple(observables.indices[observables.indptr[column]:observables.indptr[column + 1]].tolist()),
        )
        if key[0] or key[1]:
            q = merged.get(key, 0.0)
            merged[key] = q * (1 - prior) + prior * (1 - q)
    keys = list(merged)

    def matrix(part: int, height: int) -> Any:
        indptr = np.cumsum([0] + [len(key[part]) for key in keys])
        indices = np.fromiter((i for key in keys for i in key[part]), dtype=np.int64)
        data = np.ones(len(indices), dtype=np.uint8)
        return csc_matrix((data, indices, indptr), shape=(height, len(keys)))

    return matrix(0, len(rows)), matrix(1, observables_matrix.shape[0]), [merged[key] for key in keys]


def persistent_task_id(task: dict[str, Any]) -> str:
    """Return a stable id for a circuit/decoder/protocol combination."""
    identity = {
        "circuit_hash": task["circuit_hash"],
        "dem_hash": task["dem_hash"],
        "decoder": task["decoder"],
        "decoder_config": task["decoder_config"],
        "metadata": task["metadata"],
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_resume(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"format_version": 1, "tasks": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"persistent CPU resume file is unreadable: {path}") from exc
    if value.get("format_version") != 1 or not isinstance(value.get("tasks"), dict):
        raise RuntimeError(f"unsupported persistent CPU resume format: {path}")
    return value


def _new_state(task: dict[str, Any], task_id: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "decoder": task["decoder"],
        "metadata": task["metadata"],
        "shots": 0,
        "failures": 0,
        "observable_errors": 0,
        "bp_converged_shots": 0,
        "fallback_shots": 0,
        "invalid_corrections": 0,
        "completed_batches": 0,
        "next_batch_id": 0,
        "next_batch_size": 0,
        "worker_seconds": 0.0,
        "wall_seconds": 0.0,
    }


def _set_thread_environment(threads: int) -> dict[str, str | None]:
    """Limit native thread pools before spawning decoder worker processes."""
    value = str(max(1, int(threads)))
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    for name in names:
        os.environ[name] = value
    return previous


def _restore_environment(previous: dict[str, str | None]) -> None:
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _init_worker(task: dict[str, Any]) -> None:
    """Build the expensive DEM matrices and decoder once in each process."""
    import numpy as np
    import stim
    from ldpc.ckt_noise.dem_matrices import detector_error_model_to_check_matrices

    circuit = stim.Circuit.from_file(task["circuit_path"])
    dem = stim.DetectorErrorModel.from_file(task["dem_path"])
    matrices = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
    config = dict(task["decoder_config"])
    kind = config.pop("kind")
    detectors = config.pop("detectors", "all")
    check_matrix = matrices.check_matrix
    observables_matrix = matrices.observables_matrix
    priors = list(matrices.priors)
    rows = None
    if detectors == "memory_basis":
        # Decode X and Z errors separately (IBM, arXiv:2308.07915): an X memory
        # keeps only its X detectors, a Z memory only its Z detectors.
        rows = np.flatnonzero(np.array(detector_bases(circuit)) == task["metadata"]["basis"])
        check_matrix, observables_matrix, priors = restrict_to_detectors(
            check_matrix, observables_matrix, priors, rows
        )
    elif detectors != "all":
        raise ValueError(f"unsupported decoder detector set {detectors!r}")
    del dem, matrices
    if kind == "bp_lsd":
        from ldpc.bplsd_decoder import BpLsdDecoder

        decoder = BpLsdDecoder(
            check_matrix,
            error_channel=priors,
            **config,
        )
    elif kind == "bp_osd0":
        from ldpc.bposd_decoder import BpOsdDecoder

        decoder = BpOsdDecoder(
            check_matrix,
            error_channel=priors,
            **config,
        )
    else:
        raise ValueError(f"unsupported persistent CPU decoder kind {kind!r}")
    _WORKER.clear()
    _WORKER.update(
        circuit=circuit,
        check_matrix=check_matrix,
        observables_matrix=observables_matrix,
        rows=rows,
        decoder=decoder,
        validate_corrections=bool(task.get("validate_corrections", True)),
    )


def _decode_batch(job: tuple[int, int, int]) -> dict[str, Any]:
    """Sample and decode one deterministic batch using process-local state."""
    import numpy as np

    batch_id, shots, seed = job
    started = time.perf_counter()
    sampler = _WORKER["circuit"].compile_detector_sampler(seed=seed)
    detection_events, actual_observables = sampler.sample(
        shots=shots,
        separate_observables=True,
    )
    if _WORKER["rows"] is not None:
        detection_events = detection_events[:, _WORKER["rows"]]
    check_matrix = _WORKER["check_matrix"]
    observables_matrix = _WORKER["observables_matrix"]
    decoder = _WORKER["decoder"]
    failures = 0
    observable_errors = 0
    bp_converged = 0
    invalid = 0
    for index in range(shots):
        syndrome = detection_events[index]
        correction = decoder.decode(syndrome)
        if bool(getattr(decoder, "converge", False)):
            bp_converged += 1
        if _WORKER["validate_corrections"]:
            reconstructed = np.asarray(check_matrix @ correction).reshape(-1) & 1
            if not np.array_equal(reconstructed.astype(bool), syndrome.astype(bool)):
                invalid += 1
                continue
        prediction = np.asarray(observables_matrix @ correction).reshape(-1) & 1
        logical_difference = prediction.astype(bool) ^ actual_observables[index].astype(bool)
        failures += int(bool(np.any(logical_difference)))
        observable_errors += int(np.count_nonzero(logical_difference))
    if invalid:
        raise RuntimeError(
            f"decoder returned {invalid} correction(s) inconsistent with the detector syndrome"
        )
    return {
        "batch_id": batch_id,
        "shots": shots,
        "failures": failures,
        "observable_errors": observable_errors,
        "bp_converged_shots": bp_converged,
        "fallback_shots": shots - bp_converged,
        "invalid_corrections": invalid,
        "worker_seconds": time.perf_counter() - started,
    }


def _batch_seed(base_seed: int, task_id: str, batch_id: int) -> int:
    """Derive a reproducible non-zero 64-bit Stim seed without seed reuse."""
    mask = (1 << 64) - 1
    value = (int(task_id[:16], 16) ^ int(base_seed)) & mask
    value = (value + 0x9E3779B97F4A7C15 * (batch_id + 1)) & mask
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & mask
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & mask
    value ^= value >> 31
    return value or 1


def _jobs_for_wave(
    *,
    state: dict[str, Any],
    task_id: str,
    base_seed: int,
    workers: int,
    batch_size: int,
    max_shots: int,
) -> list[tuple[int, int, int]]:
    remaining = max_shots - int(state["shots"])
    jobs: list[tuple[int, int, int]] = []
    for offset in range(workers):
        size = min(batch_size, remaining)
        if size <= 0:
            break
        batch_id = int(state["next_batch_id"]) + offset
        jobs.append((batch_id, size, _batch_seed(base_seed, task_id, batch_id)))
        remaining -= size
    return jobs


def _is_complete(state: dict[str, Any], *, max_shots: int, max_errors: int | None) -> bool:
    return int(state["shots"]) >= max_shots or (
        max_errors is not None and int(state["failures"]) >= max_errors
    )


def _merge_wave(state: dict[str, Any], results: Iterable[dict[str, Any]], wall_seconds: float) -> None:
    values = list(results)
    for result in values:
        for key in (
            "shots",
            "failures",
            "observable_errors",
            "bp_converged_shots",
            "fallback_shots",
            "invalid_corrections",
        ):
            state[key] = int(state[key]) + int(result[key])
        state["worker_seconds"] = float(state["worker_seconds"]) + float(result["worker_seconds"])
    state["completed_batches"] = int(state["completed_batches"]) + len(values)
    state["next_batch_id"] = int(state["next_batch_id"]) + len(values)
    state["wall_seconds"] = float(state["wall_seconds"]) + wall_seconds


def _progress(task_index: int, task_count: int, state: dict[str, Any]) -> None:
    shots = int(state["shots"])
    failures = int(state["failures"])
    rate = shots / float(state["wall_seconds"]) if state["wall_seconds"] else 0.0
    bp_converged = int(state["bp_converged_shots"])
    fallback = int(state["fallback_shots"])
    metadata = state["metadata"]
    print(
        "[persistent_cpu] "
        f"task {task_index}/{task_count} "
        f"{metadata['schedule']}/{metadata['basis']} p={metadata['p']:.6g} "
        f"{state['decoder']}: shots={shots} failures={failures} "
        f"LER={failures / shots if shots else 0.0:.4g} "
        f"BP_converged={bp_converged}/{shots} "
        f"({bp_converged / shots if shots else 0.0:.2%}) "
        f"fallback={fallback} rate={rate:.2f} shot/s",
        flush=True,
    )


def run_persistent_tasks(
    tasks: list[dict[str, Any]],
    *,
    monte_carlo: dict[str, Any],
    resume_path: str | Path,
) -> list[dict[str, Any]]:
    """Run circuit-level tasks with one persistent decoder per CPU process.

    Tasks are processed sequentially, while all configured workers collaborate
    on the current task. This lets a small number of circuit tasks saturate a
    many-core server and amortizes DEM conversion and decoder initialization.
    Progress is atomically checkpointed after each worker wave.
    """
    if not tasks:
        return []
    resume_path = Path(resume_path).resolve()
    resume = _read_resume(resume_path)
    max_shots = int(monte_carlo["max_shots"])
    max_errors_value = monte_carlo.get("max_errors")
    max_errors = None if max_errors_value is None else int(max_errors_value)
    requested_workers = max(1, int(monte_carlo["num_workers"]))
    start_batch_size = max(1, int(monte_carlo.get("start_batch_size", 1)))
    max_batch_size = max(start_batch_size, int(monte_carlo.get("max_batch_size", start_batch_size)))
    base_seed = int(monte_carlo.get("seed", 0))
    start_method = str(monte_carlo.get("start_method", "spawn"))
    validate_corrections = bool(monte_carlo.get("validate_corrections", True))
    if max_shots <= 0:
        raise ValueError("monte_carlo.max_shots must be positive")
    if max_errors is not None and max_errors <= 0:
        raise ValueError("monte_carlo.max_errors must be positive or null")
    if start_method not in mp.get_all_start_methods():
        raise ValueError(
            f"multiprocessing start method {start_method!r} is unavailable; "
            f"choose from {mp.get_all_start_methods()}"
        )

    decoder_threads = max(
        int(task["decoder_config"].get("omp_thread_count", 1)) for task in tasks
    )
    previous_environment = _set_thread_environment(decoder_threads)
    try:
        for task_index, original_task in enumerate(tasks, start=1):
            task = dict(original_task)
            task["validate_corrections"] = validate_corrections
            task_id = persistent_task_id(task)
            state = resume["tasks"].setdefault(task_id, _new_state(task, task_id))
            if _is_complete(state, max_shots=max_shots, max_errors=max_errors):
                _progress(task_index, len(tasks), state)
                continue

            remaining_shots = max_shots - int(state["shots"])
            batch_size = max(
                start_batch_size,
                min(max_batch_size, int(state.get("next_batch_size", 0) or start_batch_size)),
            )
            active_workers = min(
                requested_workers,
                max(1, math.ceil(remaining_shots / batch_size)),
            )
            last_checkpoint = time.perf_counter()

            if active_workers == 1:
                _init_worker(task)
                while not _is_complete(state, max_shots=max_shots, max_errors=max_errors):
                    jobs = _jobs_for_wave(
                        state=state,
                        task_id=task_id,
                        base_seed=base_seed,
                        workers=1,
                        batch_size=batch_size,
                        max_shots=max_shots,
                    )
                    results = [_decode_batch(job) for job in jobs]
                    now = time.perf_counter()
                    _merge_wave(state, results, now - last_checkpoint)
                    last_checkpoint = now
                    batch_size = min(max_batch_size, batch_size * 2)
                    state["next_batch_size"] = batch_size
                    _atomic_write_json(resume_path, resume)
                    _progress(task_index, len(tasks), state)
            else:
                context = mp.get_context(start_method)
                pool = context.Pool(
                    processes=active_workers,
                    initializer=_init_worker,
                    initargs=(task,),
                )
                try:
                    while not _is_complete(state, max_shots=max_shots, max_errors=max_errors):
                        jobs = _jobs_for_wave(
                            state=state,
                            task_id=task_id,
                            base_seed=base_seed,
                            workers=active_workers,
                            batch_size=batch_size,
                            max_shots=max_shots,
                        )
                        results = pool.map(_decode_batch, jobs, chunksize=1)
                        now = time.perf_counter()
                        _merge_wave(state, results, now - last_checkpoint)
                        last_checkpoint = now
                        batch_size = min(max_batch_size, batch_size * 2)
                        state["next_batch_size"] = batch_size
                        _atomic_write_json(resume_path, resume)
                        _progress(task_index, len(tasks), state)
                except BaseException:
                    pool.terminate()
                    pool.join()
                    raise
                else:
                    pool.close()
                    pool.join()
            # Worker shutdown is not part of sampling throughput and all
            # decoded batches are already checkpointed.
    finally:
        _restore_environment(previous_environment)

    current_ids = {persistent_task_id({**task, "validate_corrections": validate_corrections}) for task in tasks}
    return [resume["tasks"][task_id] for task_id in current_ids]
