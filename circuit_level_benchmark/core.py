from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np

from qec_score import gf2


Sector = Literal["X", "Z"]
Basis = Literal["X", "Z"]
Edge = tuple[Sector, int, int]


@dataclasses.dataclass(frozen=True)
class CodeData:
    code_id: str
    path: Path
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    metadata: dict[str, Any]
    matrix_hash: str

    @property
    def n(self) -> int:
        return int(self.hx.shape[1])

    @property
    def k(self) -> int:
        return int(self.lx.shape[0])


@dataclasses.dataclass(frozen=True)
class Schedule:
    name: str
    layers: tuple[tuple[Edge, ...], ...]
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def depth(self) -> int:
        return len(self.layers)

    @property
    def cnot_count(self) -> int:
        return sum(len(layer) for layer in self.layers)


@dataclasses.dataclass(frozen=True)
class CompiledMemoryCircuit:
    basis: Basis
    rounds: int
    p: float
    circuit: Any
    schedule: Schedule
    metrics: dict[str, Any]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(_canonical_json(value).encode("utf-8"))


def _matrix_hash(hx: np.ndarray, hz: np.ndarray) -> str:
    h = hashlib.sha256()
    for label, matrix in ((b"Hx", hx), (b"Hz", hz)):
        a = np.ascontiguousarray(matrix, dtype=np.uint8)
        h.update(label)
        h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def _gf2_inverse(matrix: np.ndarray) -> np.ndarray:
    a = gf2.as_gf2(matrix)
    if a.shape[0] != a.shape[1]:
        raise ValueError("GF(2) inverse requires a square matrix")
    n = a.shape[0]
    aug = np.concatenate([a.copy(), np.eye(n, dtype=np.uint8)], axis=1)
    row = 0
    for col in range(n):
        candidates = np.flatnonzero(aug[row:, col])
        if candidates.size == 0:
            raise ValueError("logical pairing matrix is singular")
        pivot = row + int(candidates[0])
        if pivot != row:
            aug[[row, pivot]] = aug[[pivot, row]]
        for other in np.flatnonzero(aug[:, col]):
            if other != row:
                aug[other] ^= aug[row]
        row += 1
    if not np.array_equal(aug[:, :n], np.eye(n, dtype=np.uint8)):
        raise ValueError("failed to invert logical pairing matrix over GF(2)")
    return aug[:, n:]


def canonical_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lx, lz = gf2.css_logicals(hx, hz)
    if lx.shape != lz.shape:
        raise ValueError(f"logical basis dimensions disagree: {lx.shape} vs {lz.shape}")
    if lx.shape[0] == 0:
        return lx, lz
    pairing = (lx @ lz.T) & 1
    inverse = _gf2_inverse(pairing)
    lz = (inverse.T @ lz) & 1
    if not np.array_equal((lx @ lz.T) & 1, np.eye(lx.shape[0], dtype=np.uint8)):
        raise AssertionError("canonical logical pairing failed")
    return lx.astype(np.uint8), lz.astype(np.uint8)


def _validate_logicals(
    hx: np.ndarray,
    hz: np.ndarray,
    lx: np.ndarray,
    lz: np.ndarray,
    expected_k: int,
) -> None:
    n = hx.shape[1]
    if lx.shape != (expected_k, n) or lz.shape != (expected_k, n):
        raise ValueError(
            f"logical arrays must both have shape {(expected_k, n)}, got {lx.shape}/{lz.shape}"
        )
    if np.any((hz @ lx.T) & 1):
        raise ValueError("Lx does not commute with all Z checks")
    if np.any((hx @ lz.T) & 1):
        raise ValueError("Lz does not commute with all X checks")
    pairing = (lx @ lz.T) & 1
    if gf2.rank(pairing) != expected_k:
        raise ValueError("Lx/Lz symplectic pairing is singular")


def _canonicalize_supplied_logicals(
    hx: np.ndarray,
    hz: np.ndarray,
    lx: np.ndarray,
    lz: np.ndarray,
    expected_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    lx = gf2.as_gf2(lx)
    lz = gf2.as_gf2(lz)
    _validate_logicals(hx, hz, lx, lz, expected_k)
    pairing = (lx @ lz.T) & 1
    lz = (_gf2_inverse(pairing).T @ lz) & 1
    _validate_logicals(hx, hz, lx, lz, expected_k)
    return lx.astype(np.uint8), lz.astype(np.uint8)


def load_code(path: str | Path) -> CodeData:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        if "Hx" not in archive or "Hz" not in archive:
            raise ValueError(f"{path} must contain Hx and Hz")
        hx = gf2.as_gf2(archive["Hx"])
        hz = gf2.as_gf2(archive["Hz"])
        raw_metadata = archive["metadata_json"].item() if "metadata_json" in archive else "{}"
        try:
            metadata = json.loads(str(raw_metadata))
        except json.JSONDecodeError:
            metadata = {"raw_metadata_json": str(raw_metadata)}
        if not isinstance(metadata, dict):
            metadata = {"metadata": metadata}

        if hx.shape[1] != hz.shape[1]:
            raise ValueError(f"Hx/Hz column mismatch: {hx.shape} vs {hz.shape}")
        if not gf2.css_check_commute(hx, hz):
            raise ValueError("CSS commutation failed: Hx @ Hz.T != 0 mod 2")
        n, k, _, _ = gf2.css_params(hx, hz)
        if n <= 0 or k <= 0:
            raise ValueError(f"invalid CSS parameters n={n}, k={k}")

        if "Lx" in archive and "Lz" in archive:
            lx, lz = _canonicalize_supplied_logicals(hx, hz, archive["Lx"], archive["Lz"], k)
            metadata = {**metadata, "logical_basis_source": "npz"}
        else:
            lx, lz = canonical_logicals(hx, hz)
            metadata = {**metadata, "logical_basis_source": "computed_canonical"}
        _validate_logicals(hx, hz, lx, lz, k)

    return CodeData(
        code_id=path.stem,
        path=path,
        hx=hx,
        hz=hz,
        lx=lx,
        lz=lz,
        metadata=metadata,
        matrix_hash=_matrix_hash(hx, hz),
    )


def _row_duplicates(matrix: np.ndarray) -> int:
    rows = [np.ascontiguousarray(row, dtype=np.uint8).tobytes() for row in matrix]
    return len(rows) - len(set(rows))


def _tanner_components_and_girth(matrix: np.ndarray) -> tuple[int, int | None]:
    rows, cols = matrix.shape
    adjacency: list[list[int]] = [[] for _ in range(rows + cols)]
    for r, c in np.argwhere(matrix):
        u = int(r)
        v = rows + int(c)
        adjacency[u].append(v)
        adjacency[v].append(u)
    for neighbors in adjacency:
        neighbors.sort()

    seen: set[int] = set()
    components = 0
    for start, neighbors in enumerate(adjacency):
        if not neighbors or start in seen:
            continue
        components += 1
        queue = [start]
        seen.add(start)
        while queue:
            u = queue.pop()
            for v in adjacency[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)

    best: int | None = None
    for start in range(len(adjacency)):
        if not adjacency[start]:
            continue
        distance = [-1] * len(adjacency)
        parent = [-1] * len(adjacency)
        distance[start] = 0
        queue: deque[int] = deque([start])
        while queue:
            u = queue.popleft()
            if best is not None and 2 * distance[u] + 1 >= best:
                continue
            for v in adjacency[u]:
                if distance[v] < 0:
                    distance[v] = distance[u] + 1
                    parent[v] = u
                    queue.append(v)
                elif parent[u] != v:
                    cycle = distance[u] + distance[v] + 1
                    if best is None or cycle < best:
                        best = cycle
    return components, best


def audit_code(code: CodeData) -> dict[str, Any]:
    n, k, rank_x, rank_z = gf2.css_params(code.hx, code.hz)
    row_x = code.hx.sum(axis=1).astype(int)
    row_z = code.hz.sum(axis=1).astype(int)
    col_x = code.hx.sum(axis=0).astype(int)
    col_z = code.hz.sum(axis=0).astype(int)
    components_x, girth_x = _tanner_components_and_girth(code.hx)
    components_z, girth_z = _tanner_components_and_girth(code.hz)
    return {
        "code_id": code.code_id,
        "source_path": str(code.path),
        "matrix_hash": code.matrix_hash,
        "n": n,
        "k": k,
        "rate": k / n,
        "num_x_checks": int(code.hx.shape[0]),
        "num_z_checks": int(code.hz.shape[0]),
        "rank_x": rank_x,
        "rank_z": rank_z,
        "redundant_x_checks": int(code.hx.shape[0] - rank_x),
        "redundant_z_checks": int(code.hz.shape[0] - rank_z),
        "css_commutes": bool(gf2.css_check_commute(code.hx, code.hz)),
        "logical_pairing_identity": bool(
            np.array_equal((code.lx @ code.lz.T) & 1, np.eye(k, dtype=np.uint8))
        ),
        "logical_basis_source": code.metadata.get("logical_basis_source", "unknown"),
        "row_weight_x": {"min": int(row_x.min()), "max": int(row_x.max())},
        "row_weight_z": {"min": int(row_z.min()), "max": int(row_z.max())},
        "column_weight_x": {"min": int(col_x.min()), "max": int(col_x.max())},
        "column_weight_z": {"min": int(col_z.min()), "max": int(col_z.max())},
        "combined_column_weight": {
            "min": int((col_x + col_z).min()),
            "max": int((col_x + col_z).max()),
        },
        "zero_rows_x": int(np.count_nonzero(row_x == 0)),
        "zero_rows_z": int(np.count_nonzero(row_z == 0)),
        "duplicate_rows_x": _row_duplicates(code.hx),
        "duplicate_rows_z": _row_duplicates(code.hz),
        "tanner_components_x": components_x,
        "tanner_components_z": components_z,
        "girth_x": girth_x,
        "girth_z": girth_z,
    }


def _deterministic_perfect_matching(
    counts: list[Counter[int]],
    size: int,
) -> list[int]:
    match_right = [-1] * size

    def augment(left: int, seen_right: list[bool]) -> bool:
        for right in sorted(r for r, count in counts[left].items() if count > 0):
            if seen_right[right]:
                continue
            seen_right[right] = True
            owner = match_right[right]
            if owner < 0 or augment(owner, seen_right):
                match_right[right] = left
                return True
        return False

    for left in range(size):
        if not augment(left, [False] * size):
            raise RuntimeError("failed to find a perfect matching in regularized bipartite graph")
    match_left = [-1] * size
    for right, left in enumerate(match_right):
        if left >= 0:
            match_left[left] = right
    if any(right < 0 for right in match_left):
        raise RuntimeError("perfect matching did not cover the left partition")
    return match_left


def bipartite_edge_coloring(matrix: np.ndarray) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Exactly color a binary bipartite graph with Delta deterministic matchings."""
    matrix = gf2.as_gf2(matrix)
    n_left, n_right = matrix.shape
    delta = int(max(matrix.sum(axis=1).max(initial=0), matrix.sum(axis=0).max(initial=0)))
    if delta == 0:
        return tuple()
    size = max(n_left, n_right)
    counts: list[Counter[int]] = [Counter() for _ in range(size)]
    original_counts: list[Counter[int]] = [Counter() for _ in range(size)]
    for left, right in np.argwhere(matrix):
        l = int(left)
        r = int(right)
        counts[l][r] += 1
        original_counts[l][r] += 1

    left_deficits: list[int] = []
    right_degrees = [0] * size
    for left in range(size):
        degree = sum(counts[left].values())
        left_deficits.extend([left] * (delta - degree))
        for right, count in counts[left].items():
            right_degrees[right] += count
    right_deficits: list[int] = []
    for right in range(size):
        right_deficits.extend([right] * (delta - right_degrees[right]))
    if len(left_deficits) != len(right_deficits):
        raise AssertionError("bipartite regularization deficit mismatch")
    for left, right in zip(left_deficits, right_deficits):
        counts[left][right] += 1

    layers: list[tuple[tuple[int, int], ...]] = []
    for _ in range(delta):
        matching = _deterministic_perfect_matching(counts, size)
        layer: list[tuple[int, int]] = []
        for left, right in enumerate(matching):
            if counts[left][right] <= 0:
                raise AssertionError("matching used a missing regularization edge")
            counts[left][right] -= 1
            if counts[left][right] == 0:
                del counts[left][right]
            if left < n_left and right < n_right and original_counts[left][right] > 0:
                original_counts[left][right] -= 1
                layer.append((left, right))
        layers.append(tuple(sorted(layer)))

    expected = {(int(r), int(c)) for r, c in np.argwhere(matrix)}
    actual = {edge for layer in layers for edge in layer}
    if actual != expected or sum(map(len, layers)) != len(expected):
        raise AssertionError("edge coloring did not cover each Tanner edge exactly once")
    return tuple(layers)


def generic_schedule(code: CodeData) -> Schedule:
    x_layers = bipartite_edge_coloring(code.hx)
    z_layers = bipartite_edge_coloring(code.hz)
    layers: list[tuple[Edge, ...]] = []
    for layer in x_layers:
        layers.append(tuple(("X", check, data) for check, data in layer))
    for layer in z_layers:
        layers.append(tuple(("Z", check, data) for check, data in layer))
    schedule = Schedule(
        name="generic_separate_edge_coloring",
        layers=tuple(layers),
        metadata={
            "x_layers": len(x_layers),
            "z_layers": len(z_layers),
            "sector_order": ["X", "Z"],
            "coloring": "deterministic_delta_edge_coloring",
        },
    )
    validate_schedule(code, schedule)
    return schedule


def _circulant_block_layers(block: np.ndarray) -> list[tuple[int, tuple[tuple[int, int], ...]]]:
    block = gf2.as_gf2(block)
    rows, cols = block.shape
    if rows != cols:
        raise ValueError("circulant group-layer decomposition requires square blocks")
    shifts = sorted(int(v) for v in np.flatnonzero(block[0]))
    expected_weight = len(shifts)
    for row in range(rows):
        observed = set(int(v) for v in np.flatnonzero(block[row]))
        expected = {(row + shift) % rows for shift in shifts}
        if observed != expected:
            raise ValueError("matrix block is not a binary circulant sum of shift permutations")
        if len(observed) != expected_weight:
            raise ValueError("circulant block contains a duplicate shift")
    return [
        (shift, tuple((row, (row + shift) % rows) for row in range(rows)))
        for shift in shifts
    ]


def cyclic_group_layers(code: CodeData) -> dict[Sector, dict[int, list[dict[str, Any]]]]:
    """Recover shift-permutation layers for 1x1 cyclic GB codes H=[A|B]."""
    m_x, n = code.hx.shape
    m_z = code.hz.shape[0]
    if m_x != m_z or n != 2 * m_x:
        raise ValueError("cyclic group schedule currently requires Hx/Hz shapes (m, 2m)")
    m = m_x
    result: dict[Sector, dict[int, list[dict[str, Any]]]] = {"X": {}, "Z": {}}
    for sector, matrix in (("X", code.hx), ("Z", code.hz)):
        for block_index in (0, 1):
            block = matrix[:, block_index * m : (block_index + 1) * m]
            entries: list[dict[str, Any]] = []
            for shift, local_edges in _circulant_block_layers(block):
                entries.append(
                    {
                        "sector": sector,
                        "block": block_index,
                        "shift": shift,
                        "edges": tuple(
                            (sector, check, block_index * m + data)
                            for check, data in local_edges
                        ),
                    }
                )
            result[sector][block_index] = entries
    return result


def cyclic_group_candidate_schedules(
    code: CodeData,
    *,
    seed: int,
    candidates: int,
) -> Iterable[Schedule]:
    layers = cyclic_group_layers(code)
    rng = np.random.default_rng(seed)
    seen: set[str] = set()
    requested = max(1, int(candidates))
    produced = 0
    ordering_index = 0
    while produced < requested:
        ordered: dict[tuple[Sector, int], list[dict[str, Any]]] = {}
        for sector in ("X", "Z"):
            for block in (0, 1):
                values = list(layers[sector][block])
                if ordering_index:
                    rng.shuffle(values)
                ordered[(sector, block)] = values

        paired_layers: list[tuple[Edge, ...]] = []
        pairings = [(("X", 0), ("Z", 1)), (("X", 1), ("Z", 0))]
        if ordering_index and int(rng.integers(2)):
            pairings.reverse()
        for first, second in pairings:
            a = ordered[first]
            b = ordered[second]
            width = max(len(a), len(b))
            for index in range(width):
                edges: list[Edge] = []
                if index < len(a):
                    edges.extend(a[index]["edges"])
                if index < len(b):
                    edges.extend(b[index]["edges"])
                paired_layers.append(tuple(edges))
        if ordering_index:
            rng.shuffle(paired_layers)
        schedule_layers = paired_layers

        # A depth-10 pairing obeys endpoint conflicts but can still entangle X
        # and Z ancillas through shared data. Also try all ways of splitting one
        # paired layer. For this 1x1 cyclic GB structure this yields the known
        # depth-11 search space without abandoning atomic group-element layers.
        variants: list[tuple[list[tuple[Edge, ...]], dict[str, Any]]] = [
            (schedule_layers, {"split_layer": None, "split_order": None})
        ]
        for split_index, layer in enumerate(schedule_layers):
            x_edges = tuple(edge for edge in layer if edge[0] == "X")
            z_edges = tuple(edge for edge in layer if edge[0] == "Z")
            if not x_edges or not z_edges:
                continue
            for split_order, pair in (("XZ", (x_edges, z_edges)), ("ZX", (z_edges, x_edges))):
                split_layers = list(schedule_layers[:split_index])
                split_layers.extend(pair)
                split_layers.extend(schedule_layers[split_index + 1 :])
                if ordering_index:
                    rng.shuffle(split_layers)
                variants.append(
                    (
                        split_layers,
                        {"split_layer": split_index, "split_order": split_order},
                    )
                )

        for variant_layers, variant_metadata in variants:
            key = sha256_json([[list(edge) for edge in layer] for layer in variant_layers])
            if key in seen:
                continue
            seen.add(key)
            schedule = Schedule(
                name="cyclic_group_interleaved",
                layers=tuple(variant_layers),
                metadata={
                    "ordering_index": ordering_index,
                    "seed": seed,
                    "layer_hash": key,
                    "group_model": "cyclic_shift_permutations",
                    **variant_metadata,
                },
            )
            validate_schedule(code, schedule)
            yield schedule
            produced += 1
            if produced >= requested:
                break
        ordering_index += 1


def validate_schedule(code: CodeData, schedule: Schedule) -> None:
    expected: set[Edge] = set()
    for sector, matrix in (("X", code.hx), ("Z", code.hz)):
        expected.update((sector, int(r), int(c)) for r, c in np.argwhere(matrix))
    actual: list[Edge] = []
    for layer_index, layer in enumerate(schedule.layers):
        used_checks: set[tuple[Sector, int]] = set()
        used_data: set[int] = set()
        for sector, check, data in layer:
            check_key = (sector, check)
            if check_key in used_checks:
                raise ValueError(f"schedule layer {layer_index} reuses check ancilla {check_key}")
            if data in used_data:
                raise ValueError(f"schedule layer {layer_index} reuses data qubit {data}")
            used_checks.add(check_key)
            used_data.add(data)
            actual.append((sector, int(check), int(data)))
    if len(actual) != len(set(actual)):
        raise ValueError("schedule contains duplicate Tanner edges")
    if set(actual) != expected:
        missing = len(expected - set(actual))
        extra = len(set(actual) - expected)
        raise ValueError(f"schedule edge coverage mismatch: missing={missing}, extra={extra}")


def css_schedule_order_violations(code: CodeData, schedule: Schedule) -> list[tuple[int, int]]:
    """Return X/Z check pairs whose interleaving measures the wrong operators.

    For each overlapping X/Z check pair, the parity of shared data locations
    where the X-check CNOT precedes the Z-check CNOT must be even. CSS
    commutation guarantees this for a sector-separated schedule, but not for an
    arbitrary conflict-free interleaving.
    """
    times: dict[Edge, int] = {}
    for time, layer in enumerate(schedule.layers):
        for edge in layer:
            times[edge] = time
    parity: dict[tuple[int, int], int] = {}
    for data in range(code.n):
        x_checks = [int(v) for v in np.flatnonzero(code.hx[:, data])]
        z_checks = [int(v) for v in np.flatnonzero(code.hz[:, data])]
        for x_check in x_checks:
            tx = times[("X", x_check, data)]
            for z_check in z_checks:
                tz = times[("Z", z_check, data)]
                if tx < tz:
                    key = (x_check, z_check)
                    parity[key] = parity.get(key, 0) ^ 1
    return sorted(key for key, value in parity.items() if value)


def validate_css_schedule_order(code: CodeData, schedule: Schedule) -> None:
    violations = css_schedule_order_violations(code, schedule)
    if violations:
        preview = ", ".join(f"X{x}/Z{z}" for x, z in violations[:5])
        raise ValueError(
            f"schedule violates CSS X/Z CNOT ordering for {len(violations)} check pairs"
            + (f" ({preview})" if preview else "")
        )


def compile_schedule(
    code: CodeData,
    kind: str,
    *,
    seed: int = 0,
    candidates: int = 1,
) -> Schedule | list[Schedule]:
    if kind == "generic":
        return generic_schedule(code)
    if kind == "cyclic_group":
        return list(cyclic_group_candidate_schedules(code, seed=seed, candidates=candidates))
    raise ValueError(f"unknown schedule kind {kind!r}")


class _MeasurementTracker:
    def __init__(self) -> None:
        self.count = 0

    def record_batch(self, size: int) -> list[int]:
        result = list(range(self.count, self.count + size))
        self.count += size
        return result

    def rec_targets(self, indices: Sequence[int], stim_module: Any) -> list[Any]:
        return [stim_module.target_rec(int(index) - self.count) for index in indices]


def _append_noise1(circuit: Any, qubits: Sequence[int], p: float) -> None:
    if p > 0 and qubits:
        circuit.append("DEPOLARIZE1", list(qubits), p)


def _append_detector(circuit: Any, tracker: _MeasurementTracker, indices: Sequence[int], stim: Any) -> None:
    if not indices:
        raise ValueError("a detector must reference at least one measurement")
    circuit.append("DETECTOR", tracker.rec_targets(indices, stim))


def _left_relations(matrix: np.ndarray) -> np.ndarray:
    return gf2.nullspace(matrix.T)


def compile_memory_circuit(
    code: CodeData,
    schedule: Schedule,
    *,
    basis: Basis,
    rounds: int,
    p: float,
    idle_noise_factor: float = 0.0,
) -> CompiledMemoryCircuit:
    if basis not in ("X", "Z"):
        raise ValueError("basis must be X or Z")
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    if not 0 <= p < 1:
        raise ValueError("p must satisfy 0 <= p < 1")
    if idle_noise_factor < 0:
        raise ValueError("idle_noise_factor must be non-negative")
    validate_schedule(code, schedule)
    validate_css_schedule_order(code, schedule)

    import stim

    n = code.n
    mx = code.hx.shape[0]
    mz = code.hz.shape[0]
    data = list(range(n))
    x_ancillas = list(range(n, n + mx))
    z_ancillas = list(range(n + mx, n + mx + mz))
    all_qubits = data + x_ancillas + z_ancillas
    # Idle-noise sensitivity model: after each two-qubit gate
    # layer, every qubit not touched by that layer's CNOTs receives
    # DEPOLARIZE1(idle_noise_factor * p). idle_noise_factor=0 must leave the
    # instruction stream byte-identical to the protocol without idle noise.
    idle_p = idle_noise_factor * p
    layer_idle: list[list[int]] = []
    for layer in schedule.layers:
        participants: set[int] = set()
        for sector, check, data_qubit in layer:
            participants.add(x_ancillas[check] if sector == "X" else z_ancillas[check])
            participants.add(data_qubit)
        layer_idle.append(
            [q for q in all_qubits if q not in participants] if participants else []
        )
    circuit = stim.Circuit()
    tracker = _MeasurementTracker()

    circuit.append("RX" if basis == "X" else "R", data)
    _append_noise1(circuit, data, p)
    circuit.append("TICK")

    x_measurements: list[list[int]] = []
    z_measurements: list[list[int]] = []

    for round_index in range(rounds):
        circuit.append("RX", x_ancillas)
        circuit.append("R", z_ancillas)
        _append_noise1(circuit, x_ancillas, p)
        _append_noise1(circuit, z_ancillas, p)
        circuit.append("TICK")

        for layer, idle in zip(schedule.layers, layer_idle):
            targets: list[int] = []
            for sector, check, data_qubit in layer:
                if sector == "X":
                    targets.extend([x_ancillas[check], data_qubit])
                else:
                    targets.extend([data_qubit, z_ancillas[check]])
            if targets:
                circuit.append("CX", targets)
                if p > 0:
                    circuit.append("DEPOLARIZE2", targets, p)
                if idle_p > 0:
                    _append_noise1(circuit, idle, idle_p)
            circuit.append("TICK")

        _append_noise1(circuit, x_ancillas, p)
        _append_noise1(circuit, z_ancillas, p)
        circuit.append("MX", x_ancillas)
        x_current = tracker.record_batch(mx)
        circuit.append("M", z_ancillas)
        z_current = tracker.record_batch(mz)
        x_measurements.append(x_current)
        z_measurements.append(z_current)

        if round_index == 0:
            deterministic = x_current if basis == "X" else z_current
            for measurement in deterministic:
                _append_detector(circuit, tracker, [measurement], stim)
            random_measurements = z_current if basis == "X" else x_current
            random_matrix = code.hz if basis == "X" else code.hx
            for relation in _left_relations(random_matrix):
                indices = [random_measurements[i] for i in np.flatnonzero(relation)]
                _append_detector(circuit, tracker, indices, stim)
        else:
            for previous, current in zip(x_measurements[-2], x_current):
                _append_detector(circuit, tracker, [previous, current], stim)
            for previous, current in zip(z_measurements[-2], z_current):
                _append_detector(circuit, tracker, [previous, current], stim)
        circuit.append("SHIFT_COORDS", [], [0, 0, 1])
        circuit.append("TICK")

    _append_noise1(circuit, data, p)
    circuit.append("MX" if basis == "X" else "M", data)
    data_measurements = tracker.record_batch(n)

    closing_matrix = code.hx if basis == "X" else code.hz
    closing_checks = x_measurements[-1] if basis == "X" else z_measurements[-1]
    for check_index, row in enumerate(closing_matrix):
        indices = [closing_checks[check_index]]
        indices.extend(data_measurements[int(q)] for q in np.flatnonzero(row))
        _append_detector(circuit, tracker, indices, stim)

    logicals = code.lx if basis == "X" else code.lz
    for observable_index, logical in enumerate(logicals):
        indices = [data_measurements[int(q)] for q in np.flatnonzero(logical)]
        circuit.append(
            "OBSERVABLE_INCLUDE",
            tracker.rec_targets(indices, stim),
            observable_index,
        )

    circuit_text = str(circuit)
    metrics = {
        "basis": basis,
        "rounds": rounds,
        "p": p,
        "data_qubits": n,
        "x_check_ancillas": mx,
        "z_check_ancillas": mz,
        "total_qubits": n + mx + mz,
        "logical_observables": code.k,
        "cnot_layers_per_round": schedule.depth,
        "cnots_per_round": schedule.cnot_count,
        "idle_noise_factor": idle_noise_factor,
        "idle_noise_p": idle_p,
        "idle_qubit_slots_per_round": sum(len(idle) for idle in layer_idle),
        "schedule_name": schedule.name,
        "schedule_hash": sha256_json([[list(edge) for edge in layer] for layer in schedule.layers]),
        "stim_circuit_hash": sha256_bytes(circuit_text.encode("utf-8")),
        "num_detectors": circuit.num_detectors,
        "num_measurements": circuit.num_measurements,
    }
    return CompiledMemoryCircuit(
        basis=basis,
        rounds=rounds,
        p=p,
        circuit=circuit,
        schedule=schedule,
        metrics=metrics,
    )


def validate_compiled_circuit(compiled: CompiledMemoryCircuit, *, shots: int = 8) -> dict[str, Any]:
    circuit = compiled.circuit
    noiseless = circuit.without_noise()
    detector_samples, observable_samples = noiseless.compile_detector_sampler().sample(
        shots=shots,
        separate_observables=True,
    )
    if np.any(detector_samples):
        raise ValueError("noiseless circuit produced detection events")
    if np.any(observable_samples):
        raise ValueError("noiseless circuit flipped a declared logical observable")
    dem = circuit.detector_error_model(
        decompose_errors=False,
        allow_gauge_detectors=False,
        approximate_disjoint_errors=False,
    )
    return {
        "noiseless_validation_shots": shots,
        "noiseless_detection_events": int(np.count_nonzero(detector_samples)),
        "noiseless_observable_flips": int(np.count_nonzero(observable_samples)),
        "dem_detectors": dem.num_detectors,
        "dem_observables": dem.num_observables,
        "dem_errors": dem.num_errors,
    }


def schedule_to_json(schedule: Schedule) -> dict[str, Any]:
    return {
        "name": schedule.name,
        "depth": schedule.depth,
        "cnot_count": schedule.cnot_count,
        "metadata": schedule.metadata,
        "layers": [
            [
                {"sector": sector, "check": check, "data": data}
                for sector, check, data in layer
            ]
            for layer in schedule.layers
        ],
    }


def schedule_from_json(value: dict[str, Any]) -> Schedule:
    layers: list[tuple[Edge, ...]] = []
    for layer in value["layers"]:
        layers.append(
            tuple(
                (str(edge["sector"]), int(edge["check"]), int(edge["data"]))  # type: ignore[arg-type]
                for edge in layer
            )
        )
    return Schedule(
        name=str(value["name"]),
        layers=tuple(layers),
        metadata=dict(value.get("metadata", {})),
    )


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)
