"""Minimal, dependency-free GF(2) linear algebra for CSS codes.

Everything here works on numpy uint8 arrays whose entries are 0/1 and is exact
(no floating point). Used to compute n, k, and CSS logical operators.
"""
from __future__ import annotations

import numpy as np


def as_gf2(M) -> np.ndarray:
    """Return a 2-D uint8 array reduced mod 2."""
    A = np.asarray(M)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    return (A.astype(np.uint8) & 1)


def row_reduce(M):
    """Gaussian elimination over GF(2) to reduced row echelon form.

    Returns (R, pivots) where R is the RREF (rows that became zero are kept at
    the bottom) and pivots is the list of pivot column indices, in order.
    """
    A = as_gf2(M).copy()
    m, n = A.shape
    pivots = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        col = np.nonzero(A[r:, c])[0]
        if col.size == 0:
            continue
        pr = r + int(col[0])
        if pr != r:
            A[[r, pr]] = A[[pr, r]]
        # eliminate this column from every other row (full reduction)
        rows = np.nonzero(A[:, c])[0]
        for rr in rows:
            if rr != r:
                A[rr] ^= A[r]
        pivots.append(c)
        r += 1
    return A, pivots


def rank(M) -> int:
    A = as_gf2(M)
    if A.shape[0] == 0 or A.shape[1] == 0:
        return 0
    _, piv = row_reduce(A)
    return len(piv)


def nullspace(M) -> np.ndarray:
    """Basis (as rows) of {v : M v = 0 mod 2}."""
    A = as_gf2(M)
    m, n = A.shape
    if m == 0:
        return np.eye(n, dtype=np.uint8)
    R, pivots = row_reduce(A)
    pivset = set(pivots)
    free = [c for c in range(n) if c not in pivset]
    basis = []
    for f in free:
        v = np.zeros(n, dtype=np.uint8)
        v[f] = 1
        for i, pc in enumerate(pivots):
            if R[i, f]:
                v[pc] = 1
        basis.append(v)
    if not basis:
        return np.zeros((0, n), dtype=np.uint8)
    return np.array(basis, dtype=np.uint8)


class _TriangularBasis:
    """Incremental triangular GF(2) basis for independence / membership tests."""

    def __init__(self, n):
        self.n = n
        self.rows = []     # stored reduced rows
        self.pivots = []   # leading pivot column of each stored row

    def reduce(self, v):
        v = as_gf2(v).reshape(-1).copy()
        for row, pc in zip(self.rows, self.pivots):
            if v[pc]:
                v ^= row
        return v

    def add(self, v):
        """Try to add v; return the reduced remainder if it was independent,
        else None (v already in span)."""
        rem = self.reduce(v)
        nz = np.nonzero(rem)[0]
        if nz.size == 0:
            return None
        self.rows.append(rem)
        self.pivots.append(int(nz[0]))
        return rem


def quotient_basis(A, B) -> np.ndarray:
    """Rows of A that are independent modulo rowspace(B).

    Returns reduced representatives (each lies in span(A) and, by construction,
    is non-zero modulo rowspace(B)). Length equals dim(span(A)/ (span(A) n span(B)))
    when span(B) subset span(A); for CSS logicals B's rows lie inside span(A).
    """
    A = as_gf2(A)
    B = as_gf2(B)
    n = A.shape[1] if A.shape[0] else B.shape[1]
    tb = _TriangularBasis(n)
    for row in B:
        tb.add(row)
    out = []
    for row in A:
        rem = tb.add(row)
        if rem is not None:
            out.append(rem.copy())
    if not out:
        return np.zeros((0, n), dtype=np.uint8)
    return np.array(out, dtype=np.uint8)


def in_rowspace(B, v) -> bool:
    """Is vector v in rowspace(B) over GF(2)?"""
    tb = _TriangularBasis(as_gf2(B).shape[1] if as_gf2(B).shape[0] else len(np.ravel(v)))
    for row in as_gf2(B):
        tb.add(row)
    return tb.reduce(v).sum() == 0


def css_check_commute(Hx, Hz) -> bool:
    """CSS condition Hx Hz^T = 0 (mod 2)."""
    Hx = as_gf2(Hx)
    Hz = as_gf2(Hz)
    if Hx.shape[1] != Hz.shape[1]:
        return False
    return int(((Hx @ Hz.T) & 1).sum()) == 0


def css_params(Hx, Hz):
    """Return (n, k, rank_x, rank_z) for a CSS code with k = n - rx - rz."""
    Hx = as_gf2(Hx)
    Hz = as_gf2(Hz)
    n = Hx.shape[1]
    rx = rank(Hx)
    rz = rank(Hz)
    k = n - rx - rz
    return n, k, rx, rz


def css_logicals(Hx, Hz):
    """Return (lx, lz): bases (k x n each) of the X- and Z-logical operators.

    lz = ker(Hx) / rowspace(Hz)   (Z-type logicals, commute with all X checks)
    lx = ker(Hz) / rowspace(Hx)   (X-type logicals, commute with all Z checks)

    Any complete basis suffices for the logical-failure test: a residual X-type
    operator r in ker(Hz) is a nontrivial logical iff (lz @ r) % 2 != 0, because
    rowspace(Hx) commutes with every Z-logical and the symplectic pairing
    between the X- and Z-logical spaces is non-degenerate.
    """
    Hx = as_gf2(Hx)
    Hz = as_gf2(Hz)
    lz = quotient_basis(nullspace(Hx), Hz)
    lx = quotient_basis(nullspace(Hz), Hx)
    return lx, lz
