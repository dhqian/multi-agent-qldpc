"""A few known CSS codes, used for self-tests and as Python-callable inputs.

Each constructor returns (Hx, Hz) as uint8 numpy arrays with shapes
(m_x, n) and (m_z, n) satisfying Hx Hz^T = 0.
"""
from __future__ import annotations

import numpy as np

from .gf2 import as_gf2
from . import lifted_product as _lp


def steane():
    """[[7,1,3]] Steane code: Hx = Hz = [7,4,3] Hamming parity check."""
    H = np.array([
        [0, 0, 0, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1],
    ], dtype=np.uint8)
    return H.copy(), H.copy()


def code_422():
    """[[4,2,2]] code: Hx = Hz = [[1,1,1,1]]. n=4, k=2, d=2."""
    H = np.array([[1, 1, 1, 1]], dtype=np.uint8)
    return H.copy(), H.copy()


def _rep_parity(L):
    """Path/repetition parity check H: (L-1) x L, rows = [.. ,1,1, ..]."""
    H = np.zeros((L - 1, L), dtype=np.uint8)
    for i in range(L - 1):
        H[i, i] = 1
        H[i, i + 1] = 1
    return H


def hypergraph_product(H1, H2):
    """Hypergraph product of two classical parity-check matrices.

    Hx = [ H1 (x) I_{n2} | I_{m1} (x) H2^T ]
    Hz = [ I_{n1} (x) H2 | H1^T (x) I_{m2} ]
    Guarantees Hx Hz^T = 0. n = n1*n2 + m1*m2.
    """
    H1 = as_gf2(H1)
    H2 = as_gf2(H2)
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    I_n2 = np.eye(n2, dtype=np.uint8)
    I_m1 = np.eye(m1, dtype=np.uint8)
    I_n1 = np.eye(n1, dtype=np.uint8)
    I_m2 = np.eye(m2, dtype=np.uint8)
    Hx = np.hstack([np.kron(H1, I_n2), np.kron(I_m1, H2.T)]).astype(np.uint8)
    Hz = np.hstack([np.kron(I_n1, H2), np.kron(H1.T, I_m2)]).astype(np.uint8)
    return Hx & 1, Hz & 1


def surface(L=3):
    """Distance-L surface code as the hypergraph product of two length-L
    repetition codes: [[L^2 + (L-1)^2, 1, L]]."""
    H = _rep_parity(L)
    return hypergraph_product(H, H)


def _cyclic_shift(n):
    S = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        S[i, (i + 1) % n] = 1
    return S


def _matpow2(M, e):
    out = np.eye(M.shape[0], dtype=np.uint8)
    for _ in range(e):
        out = (out @ M) & 1
    return out


def bivariate_bicycle(l, m, A_terms, B_terms):
    """Bivariate-bicycle CSS code (Bravyi et al. 2024).

    x = S_l (x) I_m, y = I_l (x) S_m;  A = sum of x^a y^b in A_terms (similarly B).
    Hx = [A | B], Hz = [B^T | A^T];  n = 2*l*m. CSS holds since A, B commute.
    A_terms / B_terms are lists of (a, b) exponents.
    """
    Il, Im = np.eye(l, dtype=np.uint8), np.eye(m, dtype=np.uint8)
    x = np.kron(_cyclic_shift(l), Im)
    y = np.kron(Il, _cyclic_shift(m))

    def poly(terms):
        acc = np.zeros((l * m, l * m), dtype=np.uint8)
        for a, b in terms:
            acc = (acc + (_matpow2(x, a) @ _matpow2(y, b))) & 1
        return acc

    A, B = poly(A_terms), poly(B_terms)
    Hx = np.hstack([A, B]).astype(np.uint8) & 1
    Hz = np.hstack([B.T, A.T]).astype(np.uint8) & 1
    return Hx, Hz


def bb_72():
    """[[72,12,6]] bivariate-bicycle code: l=m=6, A=x^3+y+y^2, B=y^3+x+x^2."""
    return bivariate_bicycle(6, 6,
                             A_terms=[(3, 0), (0, 1), (0, 2)],
                             B_terms=[(0, 3), (1, 0), (2, 0)])


def bb_144():
    """[[144,12,12]] 'gross' bivariate-bicycle code (Bravyi et al. 2024):
    l=12, m=6, A=x^3+y+y^2, B=y^3+x+x^2."""
    return bivariate_bicycle(12, 6,
                             A_terms=[(3, 0), (0, 1), (0, 2)],
                             B_terms=[(0, 3), (1, 0), (2, 0)])


def bb_288():
    """[[288,12,18]] bivariate-bicycle code (Bravyi et al. 2024):
    l=m=12, A=x^3+y^2+y^7, B=y^3+x+x^2."""
    return bivariate_bicycle(12, 12,
                             A_terms=[(3, 0), (0, 2), (0, 7)],
                             B_terms=[(0, 3), (1, 0), (2, 0)])


def bb_360():
    """[[360,12,<=24]] bivariate-bicycle code (Bravyi et al. 2024):
    l=30, m=6, A=x^9+y+y^2, B=y^3+x^25+x^26."""
    return bivariate_bicycle(30, 6,
                             A_terms=[(9, 0), (0, 1), (0, 2)],
                             B_terms=[(0, 3), (25, 0), (26, 0)])


def bb_756():
    """[[756,16,<=34]] bivariate-bicycle code (Bravyi et al. 2024):
    l=21, m=18, A=x^3+y^10+y^17, B=y^5+x^3+x^19."""
    return bivariate_bicycle(21, 18,
                             A_terms=[(3, 0), (0, 10), (0, 17)],
                             B_terms=[(0, 5), (3, 0), (19, 0)])


def bb_144_variant():
    """Another n=144 BB code on the SAME (12,6) lattice/family as the gross code
    but different polynomials: A=x^3+y+y^2, B=y^3+x^2+x^4. (For the novelty demo.)"""
    return bivariate_bicycle(12, 6,
                             A_terms=[(3, 0), (0, 1), (0, 2)],
                             B_terms=[(0, 3), (2, 0), (4, 0)])


def bb_144_alt_lattice():
    """An n=144 BB code on a DIFFERENT (24,3) lattice -- very different local
    geometry from the (12,6) gross code. (For the novelty demo.)"""
    return bivariate_bicycle(24, 3,
                             A_terms=[(3, 0), (0, 1), (0, 2)],
                             B_terms=[(0, 1), (1, 0), (2, 0)])


# --------------------------------------------------------------------------- #
# Non-BB lifted-product codes over NON-ABELIAN groups (SCE paper, 2606.24808). #
# BB codes are the abelian special case; these use dicyclic / dihedral groups. #
# --------------------------------------------------------------------------- #
def lp_dihedral_64():
    """[[64,6,4]] lifted-product code over the dihedral group D_4 (NON-abelian,
    NON-BB). 2x2 protographs; exact d=4 (MILP-proven)."""
    G = _lp.dihedral_group(4)
    J = G.index
    rr = lambda a: J[(a % 4, 0)]   # r^a
    ff = lambda a: J[(a % 4, 1)]   # r^a f
    A = [[[rr(1)], [ff(0)]], [[rr(2)], [rr(0)]]]
    B = [[[rr(0)], [ff(1)]], [[rr(3)], [rr(1)]]]
    return _lp.lifted_product(G, A, B)


def lp_dicyclic_96():
    """[[96,4,4]] lifted-product code over the dicyclic group Dic_3 (NON-abelian,
    NON-BB). 2x2 protographs; exact d=4 (MILP-proven)."""
    G = _lp.dicyclic_group(3)
    I = G.index
    r = lambda a: I[(a % 6, 0)]    # r^a
    s = lambda a: I[(a % 6, 1)]    # r^a s
    A = [[[r(1)], [s(0)]], [[r(2)], [r(0)]]]
    B = [[[r(0)], [s(1)]], [[r(3)], [r(1)]]]
    return _lp.lifted_product(G, A, B)


def lp_dicyclic_600():
    """[[600,43,<=4]] lifted-product code over the dicyclic group Dic_6 (NON-abelian,
    NON-BB), a larger example. 3x4 protographs, check-row weight 7. NOTE: the A,B
    here were hand-picked, not searched -- the distance is poor (QDistEvol upper
    bound d<=4 in ~247s). A good large code needs a search (the point of SCE)."""
    G = _lp.dicyclic_group(6)
    I = G.index
    r = lambda a: I[(a % 12, 0)]
    s = lambda a: I[(a % 12, 1)]
    A = [[[r(1)], [s(0)], [r(3)], [r(5)]],
         [[r(2)], [r(7)], [s(2)], [r(0)]],
         [[s(4)], [r(9)], [r(1)], [s(6)]]]
    B = [[[r(0)], [r(4)], [s(1)], [r(8)]],
         [[s(3)], [r(6)], [r(2)], [r(10)]],
         [[r(5)], [s(5)], [r(11)], [r(3)]]]
    return _lp.lifted_product(G, A, B)


# name -> (constructor, expected (n, k, d) or None)
KNOWN = {
    "steane": (steane, (7, 1, 3)),
    "code_422": (code_422, (4, 2, 2)),
    "surface_d3": (lambda: surface(3), (13, 1, 3)),
    "surface_d5": (lambda: surface(5), (41, 1, 5)),
    "bb_72": (bb_72, (72, 12, 6)),
    "bb_144": (bb_144, (144, 12, 12)),
    "bb_288": (bb_288, (288, 12, 18)),
    "bb_360": (bb_360, (360, 12, 24)),
    "bb_756": (bb_756, (756, 16, 34)),
    # non-BB lifted-product codes over non-abelian groups
    "lp_dihedral_64": (lp_dihedral_64, (64, 6, 4)),
    "lp_dicyclic_96": (lp_dicyclic_96, (96, 4, 4)),
}
