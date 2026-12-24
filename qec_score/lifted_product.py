"""Lifted-product CSS codes over finite groups (SCE paper, arXiv:2606.24808).

A lifted-product code is built from two small matrices A, B whose entries are
elements of the group algebra F_2[G] of a finite group G. Each entry is lifted
to a q*q permutation-block sum (q = |G|) using the LEFT regular representation
for A and the RIGHT regular representation for B, then combined by the
hypergraph-product rule (SCE Supplemental Eq. S4):

    Hx = [ A~ (x) I_nB | I_mA (x) B~^T ]
    Hz = [ I_nA (x) B~  | A~^T (x) I_mB ]

with A~ of size (mA*q, nA*q) and B~ of size (mB*q, nB*q). The left-right
commutation of the regular representations guarantees Hx Hz^T = 0 for ANY group.
n = q * (nA*nB + mA*mB).

Bivariate-bicycle codes are the special case: G abelian (Z_l x Z_m), 1x1
protographs. This module reproduces them and, over non-abelian groups (dihedral,
dicyclic) or non-bivariate abelian groups, produces genuinely non-BB codes --
the class SCE searches over.

Group-algebra entries are given as lists of group-element indices (an F_2 sum of
those elements); [] is the zero entry.
"""
from __future__ import annotations

import itertools

import numpy as np


class Group:
    """Finite group from an element list + multiply function.

    Builds the multiplication table, identity, inverses, and the left/right
    regular representations. |G| is assumed small (<= a few hundred).
    """

    def __init__(self, elements, mult, abelian=None, inv_fn=None):
        # abelian / inv_fn are accepted but **ignored**: the table-based Group computes the
        # ground truth from the table (the reference for bp_search's LazyGroup equivalence
        # tests). The constructors always pass both, so the two backends share one signature.
        self.elements = list(elements)
        self.q = len(self.elements)
        self.index = {e: i for i, e in enumerate(self.elements)}
        self.mult_table = np.array(
            [[self.index[mult(a, b)] for b in self.elements] for a in self.elements],
            dtype=int)
        # identity
        self.e = next(i for i in range(self.q)
                      if all(self.mult_table[i, h] == h for h in range(self.q)))
        # inverses
        self.inv = np.array(
            [next(j for j in range(self.q) if self.mult_table[i, j] == self.e)
             for i in range(self.q)], dtype=int)
        # commutativity (from the table; used by construction.is_abelian, same meaning as LazyGroup.abelian)
        self.abelian = bool(np.array_equal(self.mult_table, self.mult_table.T))

    # Multiplication interface shared with bp_search.group.LazyGroup (construction accepts either backend).
    def mul(self, a, b):
        return int(self.mult_table[a, b])

    def mul_row(self, a, barr):
        return self.mult_table[a, barr]

    def left_reg(self, i):
        """lambda(g_i): e_h -> e_{g_i g_h}; permutation matrix."""
        P = np.zeros((self.q, self.q), dtype=np.uint8)
        P[self.mult_table[i], np.arange(self.q)] = 1
        return P

    def right_reg(self, i):
        """rho(g_i): e_h -> e_{h g_i^{-1}}; permutation matrix."""
        P = np.zeros((self.q, self.q), dtype=np.uint8)
        gi = self.inv[i]
        P[self.mult_table[np.arange(self.q), gi], np.arange(self.q)] = 1
        return P

    def algebra_left(self, terms):
        M = np.zeros((self.q, self.q), dtype=np.uint8)
        for i in terms:
            M ^= self.left_reg(i)
        return M

    def algebra_right(self, terms):
        M = np.zeros((self.q, self.q), dtype=np.uint8)
        for i in terms:
            M ^= self.right_reg(i)
        return M


# --------------------------------------------------------------------------- #
# Group constructors                                                          #
# --------------------------------------------------------------------------- #
# cls: group backend class (default: the table-based Group; bp_search passes LazyGroup
# for the lazy backend). abelian / inv_fn (closed-form inverse, keeps O(q)): see
# bp_search/group.py.
def cyclic_group(n, cls=Group):
    """Z_n."""
    return cls(range(n), lambda a, b: (a + b) % n,
               abelian=True, inv_fn=lambda a: (-a) % n)


def abelian_group(mods, cls=Group):
    """Z_{mods[0]} x Z_{mods[1]} x ..."""
    els = list(itertools.product(*[range(m) for m in mods]))
    return cls(els, lambda a, b: tuple((x + y) % m for x, y, m in zip(a, b, mods)),
               abelian=True,
               inv_fn=lambda a: tuple((-x) % m for x, m in zip(a, mods)))


def dihedral_group(m, cls=Group):
    """D_m = <r,f | r^m = f^2 = 1, f r f = r^-1>. Elements (a, s) = r^a f^s. |G|=2m."""
    els = [(a, s) for s in (0, 1) for a in range(m)]

    def mult(x, y):
        a, s = x
        b, t = y
        return ((a + (-1) ** s * b) % m, (s + t) % 2)

    def inv(x):
        a, s = x
        return ((-a) % m, 0) if s == 0 else (a, 1)      # reflections r^a f are involutions

    return cls(els, mult, abelian=(m <= 2), inv_fn=inv)


def dicyclic_group(m, cls=Group):
    """Dic_m = <r,s | r^{2m}=1, s^2=r^m, s r s^-1 = r^-1>. Elements (a,b)=r^a s^b. |G|=4m."""
    els = [(a, b) for b in (0, 1) for a in range(2 * m)]

    def mult(x, y):
        a, b = x
        c, d = y
        e = a + (-1) ** b * c
        if b + d >= 2:          # s^2 = r^m
            e += m
        return (e % (2 * m), (b + d) % 2)

    def inv(x):
        a, b = x
        return ((-a) % (2 * m), 0) if b == 0 else ((a + m) % (2 * m), 1)

    return cls(els, mult, abelian=(m <= 1), inv_fn=inv)


# --------------------------------------------------------------------------- #
# Lifted product                                                              #
# --------------------------------------------------------------------------- #
def lifted_product(group, A, B):
    """Build (Hx, Hz) from protograph matrices A, B over F_2[G].

    A: mA x nA nested list; A[i][j] is a list of group-element indices (F_2 sum).
    B: mB x nB likewise. Returns uint8 (Hx, Hz) with Hx Hz^T = 0 for ANY group.

    Hypergraph product at the protograph level, lifted with the LEFT regular
    representation for A and the RIGHT regular representation for B; the group
    index is placed innermost and the B-in-transpose / A-in-transpose blocks use
    the group-algebra adjoint (matrix transpose of the lifted block, since
    rho(g)^T = rho(g^-1)). This is what makes [lambda(a), rho(b)] = 0 cancel.
    """
    q = group.q
    mA, nA = len(A), len(A[0])
    mB, nB = len(B), len(B[0])
    lamA = [[group.algebra_left(A[i][j]) for j in range(nA)] for i in range(mA)]   # q x q
    rhoB = [[group.algebra_right(B[i][j]) for j in range(nB)] for i in range(mB)]  # q x q

    L = nA * nB * q          # left ("data") qubit block:   index (j, b, g)
    R = mA * mB * q          # right qubit block:            index (i, c, g)
    Li = lambda j, b: (j * nB + b) * q
    Ri = lambda i, c: (i * mB + c) * q

    # ---- Hx: rows (i in mA, b in nB, g) ---------------------------------- #
    Hx = np.zeros((mA * nB * q, L + R), dtype=np.uint8)
    for i in range(mA):
        for b in range(nB):
            r0 = (i * nB + b) * q
            for j in range(nA):                 # left block: lambda(A[i][j]), delta(b,b')
                Hx[r0:r0 + q, Li(j, b):Li(j, b) + q] ^= lamA[i][j]
            for c in range(mB):                 # right block: rho(B[c][b]), delta(i,i')
                Hx[r0:r0 + q, L + Ri(i, c):L + Ri(i, c) + q] ^= rhoB[c][b]

    # ---- Hz: rows (a in nA, c in mB, g) ---------------------------------- #
    Hz = np.zeros((nA * mB * q, L + R), dtype=np.uint8)
    for a in range(nA):
        for c in range(mB):
            r0 = (a * mB + c) * q
            for b in range(nB):                 # left block: rho(B[c][b])^T, delta(a,j)
                Hz[r0:r0 + q, Li(a, b):Li(a, b) + q] ^= rhoB[c][b].T
            for i in range(mA):                 # right block: lambda(A[i][a])^T, delta(c,c')
                Hz[r0:r0 + q, L + Ri(i, c):L + Ri(i, c) + q] ^= lamA[i][a].T

    return Hx & 1, Hz & 1
