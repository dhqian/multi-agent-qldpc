from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Any

import numpy as np


@dataclasses.dataclass(frozen=True)
class DemFault:
    index: int
    probability: float
    detectors: tuple[int, ...]
    observables: tuple[int, ...]
    instruction: str


def dem_faults(dem: Any) -> list[DemFault]:
    """Flatten a Stim DEM without merging distinct physical fault mechanisms."""
    result: list[DemFault] = []
    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        detectors: set[int] = set()
        observables: set[int] = set()
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                value = int(target.val)
                detectors.symmetric_difference_update([value])
            elif target.is_logical_observable_id():
                value = int(target.val)
                observables.symmetric_difference_update([value])
            elif target.is_separator():
                # Separator components belong to the same physical fault. The
                # total detector/logical effect is their XOR.
                continue
        result.append(
            DemFault(
                index=len(result),
                probability=float(instruction.args_copy()[0]),
                detectors=tuple(sorted(detectors)),
                observables=tuple(sorted(observables)),
                instruction=str(instruction),
            )
        )
    return result


def _pack_indices(indices: tuple[int, ...], width: int) -> bytes:
    bits = np.zeros(width, dtype=np.uint8)
    if indices:
        bits[np.asarray(indices, dtype=int)] = 1
    return np.packbits(bits, bitorder="little").tobytes()


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def _nonzero(value: bytes) -> bool:
    return any(value)


def low_weight_harmful_fault_search(
    dem: Any,
    *,
    max_exact_weight: int = 2,
    random_weight3_trials: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Search the full correlated DEM for harmful faults of weight 1/2/3.

    Weight 1 and 2 are exhaustive. Weight 3 is randomized when requested.
    Each DEM error instruction counts as one circuit fault mechanism.
    """
    if max_exact_weight not in (0, 1, 2):
        raise ValueError("max_exact_weight must be 0, 1, or 2")
    faults = dem_faults(dem)
    detector_width = int(dem.num_detectors)
    observable_width = int(dem.num_observables)
    syndromes = [_pack_indices(f.detectors, detector_width) for f in faults]
    logicals = [_pack_indices(f.observables, observable_width) for f in faults]
    zero_syndrome = bytes((detector_width + 7) // 8)

    witness: list[int] | None = None
    witness_weight: int | None = None
    if max_exact_weight >= 1:
        for index, (syndrome, logical) in enumerate(zip(syndromes, logicals)):
            if syndrome == zero_syndrome and _nonzero(logical):
                witness = [index]
                witness_weight = 1
                break

    exact_checked_through = min(max_exact_weight, 1)
    by_syndrome: dict[bytes, dict[bytes, int]] = defaultdict(dict)
    if witness is None and max_exact_weight >= 2:
        for index, (syndrome, logical) in enumerate(zip(syndromes, logicals)):
            classes = by_syndrome[syndrome]
            for other_logical, other_index in classes.items():
                if other_logical != logical:
                    witness = [other_index, index]
                    witness_weight = 2
                    break
            if witness is not None:
                break
            classes.setdefault(logical, index)
        exact_checked_through = 2
    else:
        for index, (syndrome, logical) in enumerate(zip(syndromes, logicals)):
            by_syndrome[syndrome].setdefault(logical, index)

    randomized_trials_completed = 0
    if witness is None and random_weight3_trials > 0 and len(faults) >= 3:
        rng = np.random.default_rng(seed)
        for _ in range(int(random_weight3_trials)):
            i, j = (int(v) for v in rng.choice(len(faults), size=2, replace=False))
            target_syndrome = _xor_bytes(syndromes[i], syndromes[j])
            pair_logical = _xor_bytes(logicals[i], logicals[j])
            for third_logical, k in by_syndrome.get(target_syndrome, {}).items():
                if k != i and k != j and _xor_bytes(pair_logical, third_logical) != bytes(
                    len(pair_logical)
                ):
                    witness = [i, j, k]
                    witness_weight = 3
                    break
            randomized_trials_completed += 1
            if witness is not None:
                break

    witness_payload = None
    if witness is not None:
        witness_payload = [dataclasses.asdict(faults[index]) for index in witness]
    return {
        "fault_mechanisms": len(faults),
        "num_detectors": detector_width,
        "num_observables": observable_width,
        "exact_checked_through_weight": exact_checked_through,
        "random_weight3_trials_requested": int(random_weight3_trials),
        "random_weight3_trials_completed": randomized_trials_completed,
        "harmful_witness_weight": witness_weight,
        "harmful_witness": witness_payload,
        "conclusion": (
            f"found harmful fault pattern of weight {witness_weight}"
            if witness_weight is not None
            else f"no harmful fault of weight <= {exact_checked_through} found exactly"
        ),
    }


def graphlike_distance_upper_bound(circuit: Any) -> dict[str, Any]:
    """Ask Stim for a physical circuit-fault witness using graphlike errors.

    With ignore_ungraphlike_errors=True, each returned item has at least one
    matching circuit error and therefore its length is a valid upper bound on
    the true circuit distance. It may miss shorter ungraphlike hook errors.
    """
    try:
        explained = circuit.shortest_graphlike_error(
            ignore_ungraphlike_errors=True,
            canonicalize_circuit_errors=True,
        )
    except ValueError as exc:
        return {
            "available": False,
            "upper_bound": None,
            "error": str(exc),
            "evidence": "none",
        }
    return {
        "available": True,
        "upper_bound": len(explained),
        "evidence": "stim graphlike circuit-fault witness; valid upper bound, not a lower bound",
        "explained_errors": [str(error) for error in explained],
    }


def estimate_circuit_distance(
    circuit: Any,
    *,
    max_exact_weight: int = 2,
    random_weight3_trials: int = 0,
    seed: int = 0,
    include_graphlike: bool = True,
) -> dict[str, Any]:
    dem = circuit.detector_error_model(
        decompose_errors=False,
        allow_gauge_detectors=False,
        approximate_disjoint_errors=False,
    )
    result = {
        "definition": "minimum number of DEM physical fault mechanisms e with H e=0 and L e!=0",
        "full_dem_low_weight_search": low_weight_harmful_fault_search(
            dem,
            max_exact_weight=max_exact_weight,
            random_weight3_trials=random_weight3_trials,
            seed=seed,
        ),
    }
    if include_graphlike:
        result["graphlike_distance"] = graphlike_distance_upper_bound(circuit)
    return result

