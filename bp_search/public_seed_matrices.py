"""Trusted deterministic matrix adapters for the public seeds of the controlled comparison.

The search grammar generates two-block balanced-product families.  Two public
cover-code anchors and the trivariate-tricycle anchor do not fit that grammar,
so they enter only through this seed-only adapter.  Workers still have to emit
ordinary search-grammar candidates; this module is never exposed as an agent
tool.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


_DATA = Path(__file__).resolve().parent / "data"
_ARTIFACTS = {
    "w7_cover_248_10": (
        _DATA / "cover_248_10.npz"
    ),
    "w8_cover_306_22": (
        _DATA / "cover_306_22.npz"
    ),
}


def _public_artifact(name: str) -> tuple[np.ndarray, np.ndarray]:
    path = _ARTIFACTS[name]
    if not path.is_file():
        raise FileNotFoundError(f"registered public seed matrix missing: {path}")
    with np.load(path, allow_pickle=False) as data:
        return (np.asarray(data["Hx"], dtype=np.uint8),
                np.asarray(data["Hz"], dtype=np.uint8))


def _shift(l: int, m: int, p: int, a: int, b: int, c: int) -> np.ndarray:
    """Permutation for x^a y^b z^c on Z_l x Z_m x Z_p."""
    q = l * m * p
    out = np.zeros((q, q), dtype=np.uint8)
    for x in range(l):
        for y in range(m):
            for z in range(p):
                src = (x * m + y) * p + z
                dst = (((x + a) % l) * m + (y + b) % m) * p + (z + c) % p
                out[src, dst] = 1
    return out


def _poly(l: int, m: int, p: int,
          terms: tuple[tuple[int, int, int], ...]) -> np.ndarray:
    out = np.zeros((l * m * p, l * m * p), dtype=np.uint8)
    for term in terms:
        out ^= _shift(l, m, p, *term)
    return out


def _trivariate_tricycle_180_12() -> tuple[np.ndarray, np.ndarray]:
    """Table-I [[180,12,d<=8]] anchor from arXiv:2508.08191."""
    l, m, p = 5, 4, 3
    A = _poly(l, m, p, ((0, 0, 0), (2, 3, 1), (4, 1, 0)))
    B = _poly(l, m, p, ((0, 0, 0), (3, 0, 0), (4, 0, 2)))
    C = _poly(l, m, p, ((0, 0, 0), (3, 3, 0), (4, 1, 2)))
    zero = np.zeros_like(A)
    Hx = np.hstack((A, B, C))
    Hz = np.block([
        [zero, C.T, B.T],
        [C.T, zero, A.T],
        [B.T, A.T, zero],
    ])
    return Hx.astype(np.uint8), Hz.astype(np.uint8)


def build_public_seed_matrix(name: str, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Return one frozen public seed matrix; ``t=1`` is the only legal point."""
    if int(t) != 1:
        raise ValueError(f"fixed public seed {name!r} is defined only at t=1")
    if name == "w9_tricycle_180_12":
        return _trivariate_tricycle_180_12()
    if name in _ARTIFACTS:
        return _public_artifact(name)
    raise KeyError(f"unknown public seed matrix {name!r}")


def public_seed_artifacts() -> dict[str, Path]:
    """Files that the immutable run manifest must hash."""
    return dict(_ARTIFACTS)
