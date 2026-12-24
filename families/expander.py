"""families.expander -- finite Sipser-Spielman Tanner/expander codes as LP/BP protographs.

Faithful-at-finite-size version of the Breuckmann-Eberhardt balanced-product codes
(arXiv:2012.09271). There the quantum code is the balanced product

        C(X, L)  (x)_H  C(C_l)        [expander/Tanner code]  x  [repetition code]

where C(X, L) is a Sipser-Spielman Tanner code: bits on the EDGES of an s-regular
graph X, one local code L = [s, k_L, d_L] per VERTEX, with

        d e = v (x) dL Lam_v(e)  +  w (x) dL Lam_w(e)          (their Eq. 1)

for an edge e = {v, w}. Taking X = Cay(G, S) (a Cayley graph), G acts freely on X,
so the Tanner code is G-equivariant and folds to a small protograph A over F_2[G].
Combining it (via the lifted product) with the repetition code 1+x is exactly the
balanced product over G; a non-normal K gives a genuine BP variant.

The paper grows |G| -> inf to get an expander family; here we FREEZE G finite and
use the Tanner code as a fixed protograph. Distances are whatever the finite graph
gives -- verified explicitly, never claimed asymptotically.

Protograph fold (this module's core fact). Order the local-code positions so that
position i (0<=i<p) is the outgoing generator s_i and position p+i is its inverse
s_i^-1 (S = {s_1,..,s_p} u {s_1^-1,..,s_p^-1}, r = 2p). Then the Tanner code's
parity check, in the RIGHT-regular convention used by lifted_product's B factor, is
the (m_L x p) protograph

        A[c][i] = ( e  if H_L[c, i]   ) + ( s_i  if H_L[c, p+i] )                  (*)

i.e. the local check c couples the s_i-end at a vertex (group element e) to the
s_i^-1-end at its neighbour (group element s_i). ``tanner_protograph`` returns (*);
``explicit_tanner_HT`` builds the same code as a raw binary matrix; ``verify`` checks
the two agree.
"""
from __future__ import annotations

import numpy as np

import toolkit  # bootstraps repo root onto sys.path
from toolkit import Group, css_params  # noqa: F401


# --------------------------------------------------------------------------- #
def _check_S(G, S_plus):
    """S_plus must be a valid 'positive' generating set: no identity, no
    involutions, and disjoint from its own inverse set (so S = S_plus u S_plus^-1
    is symmetric of size 2p with a clean edge <-> generator pairing)."""
    S = [int(s) for s in S_plus]
    inv = [int(G.inv[s]) for s in S]
    assert G.e not in S, "S_plus must not contain the identity"
    assert len(set(S)) == len(S), "S_plus has duplicates"
    assert all(s != si for s, si in zip(S, inv)), "S_plus must have no involutions"
    assert set(S).isdisjoint(inv), "S_plus must be disjoint from its inverses"
    return S, inv


def tanner_protograph(G, S_plus, H_L):
    """Protograph A over F_2[G] of the Tanner code C(Cay(G, S), L); see (*) above.

    G: Group. S_plus: list of p generator element-indices (positive half of S).
    H_L: (m_L x 2p) binary parity check of the local code L, positions ordered
         [s_1..s_p, s_1^-1..s_p^-1]. Returns an (m_L x p) nested list; each entry is
         a sorted list of group-element indices (an F_2 sum), the lifted_product
         convention. Intended as the B factor of lifted_product / balanced_product.
    """
    S, _ = _check_S(G, S_plus)
    p = len(S)
    H_L = np.asarray(H_L, dtype=np.uint8)
    assert H_L.shape[1] == 2 * p, f"H_L must have 2p={2*p} columns"
    m_L = H_L.shape[0]
    e = int(G.e)
    A = []
    for c in range(m_L):
        row = []
        for i in range(p):
            terms = []
            if H_L[c, i]:
                terms.append(e)          # s_i-end at this vertex -> group element e
            if H_L[c, p + i]:
                terms.append(S[i])       # s_i^-1-end at the neighbour -> group element s_i
            row.append(sorted(set(terms)))
        A.append(row)
    return A


def explicit_tanner_HT(G, S_plus, H_L):
    """The same Tanner code as a raw binary parity-check matrix (for validation).

    Rows = (vertex g, local-check c); columns = undirected edges of Cay(G, S).
    Returns (H_T, n_edges, n_vertex_checks).
    """
    S, _ = _check_S(G, S_plus)
    p, q = len(S), G.q
    H_L = np.asarray(H_L, dtype=np.uint8)
    m_L = H_L.shape[0]
    mt = G.mult_table
    edge_id, edges = {}, []
    for g in range(q):
        for i in range(p):
            w = int(mt[g, S[i]])
            key = frozenset((g, w))
            if key in edge_id:
                continue
            edge_id[key] = len(edges)
            edges.append((g, i, w, p + i))   # (vertex g @ pos i) -- (vertex w @ pos p+i)
    H_T = np.zeros((q * m_L, len(edges)), dtype=np.uint8)
    for col, (v, pv, w, pw) in enumerate(edges):
        for c in range(m_L):
            if H_L[c, pv]:
                H_T[v * m_L + c, col] ^= 1
            if H_L[c, pw]:
                H_T[w * m_L + c, col] ^= 1
    return H_T & 1, len(edges), q * m_L


def _lift_right(G, B):
    """Lift a protograph over F_2[G] with the RIGHT regular representation
    (matches lifted_product's B factor). Returns the raw binary matrix."""
    q = G.q
    m, n = len(B), len(B[0])
    out = np.zeros((m * q, n * q), dtype=np.uint8)
    for i in range(m):
        for j in range(n):
            out[i * q:(i + 1) * q, j * q:(j + 1) * q] = G.algebra_right(B[i][j])
    return out & 1


def _fingerprint(H):
    """(n, k, sorted row weights, sorted col weights) -- a permutation-invariant
    signature of a classical parity-check code."""
    from toolkit import css_check_commute  # noqa: F401
    from qec_score.gf2 import rank
    H = np.asarray(H, dtype=np.uint8)
    n = H.shape[1]
    k = n - rank(H)
    rw = tuple(sorted(int(x) for x in H.sum(1))) if H.shape[0] else ()
    cw = tuple(sorted(int(x) for x in H.sum(0))) if n else ()
    return (n, k, rw, cw)


def verify(G, S_plus, H_L):
    """Check the folded protograph (*) and the explicit Tanner matrix define the
    SAME classical code (same n, k, and row/column weight multisets)."""
    B = tanner_protograph(G, S_plus, H_L)
    lifted = _lift_right(G, B)
    H_T, n_edges, n_checks = explicit_tanner_HT(G, S_plus, H_L)
    return _fingerprint(lifted) == _fingerprint(H_T), _fingerprint(lifted), _fingerprint(H_T)


def classical_min_distance(H, wmax=6):
    """Brute-force min Hamming weight of a nonzero codeword in ker(H), searching
    weights 1..wmax (returns None if none found <= wmax). Small codes only."""
    import itertools
    from qec_score.gf2 import nullspace
    ns = nullspace(H)                       # basis rows of ker(H)
    if ns.shape[0] == 0:
        return None
    n = H.shape[1]
    # search low-weight vectors directly in ker(H) via combinations of basis? Instead
    # brute force over supports up to wmax and test membership (H v = 0). Feasible n.
    Hs = np.asarray(H, dtype=np.uint8)
    for w in range(1, wmax + 1):
        for cols in itertools.combinations(range(n), w):
            v = np.zeros(n, dtype=np.uint8)
            v[list(cols)] = 1
            if not (Hs @ v & 1).any():
                return w
    return None


if __name__ == "__main__":
    from toolkit import cyclic_group, dihedral_group

    def show(tag, G, S_plus, H_L):
        ok, fp_lift, fp_HT = verify(G, S_plus, H_L)
        H_T, ne, nc = explicit_tanner_HT(G, S_plus, H_L)
        n, k, _, _ = fp_HT[0], fp_HT[1], None, None
        d = classical_min_distance(H_T, wmax=6)
        A = tanner_protograph(G, S_plus, H_L)
        print(f"[{tag}] |G|={G.q} r={2*len(S_plus)}  classical [n={ne},k={k},d={d}]  "
              f"protograph {len(A)}x{len(A[0])}  fold==explicit: {ok}")
        assert ok, (fp_lift, fp_HT)

    # single-parity local code L=[4,3,2]: H_L = [1 1 1 1]
    Hsp = np.array([[1, 1, 1, 1]], dtype=np.uint8)
    show("Z_7  S={1,2} L=[4,3,2]", cyclic_group(7), [1, 2], Hsp)
    show("Z_13 S={1,5} L=[4,3,2]", cyclic_group(13), [1, 5], Hsp)
    # repetition local code L=[4,1,4]: H_L rows [1100],[0110],[0011]
    Hrep = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
    show("Z_13 S={1,5} L=[4,1,4]", cyclic_group(13), [1, 5], Hrep)
    # non-abelian: dihedral D_6, two rotation generators
    G = dihedral_group(6)
    show("D_6  S={r,r^2} L=[4,3,2]", G, [G.index[(1, 0)], G.index[(2, 0)]], Hsp)
    print("expander helper self-test passed.")
