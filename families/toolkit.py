"""families.toolkit — construction helpers for the BP / LP / BB example gallery.

This module is **examples-local**: it is NOT part of the tested ``qec_score``
package. It reuses the package's verified constructors and adds the two things
the package does not have:

  * two extra group families used by the SCE paper's examples
    (``symmetric_group``, ``semidirect_product_v4``);
  * the coset-orbit **balanced-product** generator ``balanced_product`` --- the
    genuine "beyond-LP" construction (recipe below). At ``K = {e}`` it is a lifted
    product (the free-action special case): bit-for-bit equal to the package
    ``lifted_product`` for an ABELIAN group; for a non-abelian group it is a
    lifted product under this module's left/right regular-representation convention,
    which may differ from the package's left-A / right-B convention -- both are
    valid CSS codes, but k can differ (exactly like swapping A<->B does).

Balanced-product recipe (verified CSS-valid, incl. non-normal K):

  1. build the H-equivariant classical matrices A, B over the coset set H/K;
  2. take their ordinary hypergraph product (guaranteed Hx Hz^T = 0);
  3. quotient the resulting 3-term chain complex by the diagonal H-action
     (coinvariants = orbit sums). Coinvariants of a chain complex are again a
     chain complex, so Hx Hz^T = 0 is preserved by construction.

  Block length:  n = (nA*nB + mA*mB) * D,   D = |K\\H/K|  (number of double cosets).
  When K = {e}: D = |H| and this is exactly the lifted product, n = (nA*nB+mA*mB)*|H|.

Convention (shared with qec_score.lifted_product): a protograph is an m x n
nested list; each entry is a list of group-element *indices* (an F_2 sum of those
elements). ``[]`` is the zero entry. For BP the indices are double-coset
representatives.

Run this file directly for a self-test:  ``python families/toolkit.py``.
"""
from __future__ import annotations

import itertools
import os
import sys

# --- bootstrap: put the repo root on sys.path so ``import qec_score`` works when
#     a family script is run directly, e.g. ``python families/bb_bivariate.py``
#     (Python only puts the script's own directory on the path in that case). ---
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

# Reused, verified building blocks from the package (do not reimplement these):
from qec_score.lifted_product import (          # noqa: E402
    Group,
    cyclic_group,
    abelian_group,
    dihedral_group,
    dicyclic_group,
    lifted_product,
)
from qec_score.examples import (                # noqa: E402
    bivariate_bicycle,
    hypergraph_product,
)
from qec_score.gf2 import css_check_commute, css_params   # noqa: E402
from qec_score.weights import css_weight_report           # noqa: E402

__all__ = [
    # reused
    "Group", "cyclic_group", "abelian_group", "dihedral_group", "dicyclic_group",
    "lifted_product", "bivariate_bicycle", "hypergraph_product",
    "css_check_commute", "css_params",
    # new groups
    "symmetric_group", "semidirect_product_v4", "psl2",
    # coset / balanced-product layer
    "subgroup", "left_cosets", "double_cosets", "is_normal", "degenerates_to_LP",
    "balanced_product", "css_report",
]


# --------------------------------------------------------------------------- #
# extra group families (used by the paper's examples, not in the package)     #
# --------------------------------------------------------------------------- #
def symmetric_group(n, cls=Group):
    """S_n as tuples: perm p means i -> p[i]; product (p*q)[i] = p[q[i]]. |G| = n!."""
    els = list(itertools.permutations(range(n)))

    def mult(a, b):
        return tuple(a[b[i]] for i in range(n))

    def inv(p):
        r = [0] * n
        for i, pi in enumerate(p):
            r[pi] = i                       # inverse permutation: r[p[i]] = i
        return tuple(r)

    return cls(els, mult, abelian=(n <= 2), inv_fn=inv)


def semidirect_product_v4(t, cls=Group):
    """(Z_2 x Z_2) ⋊ Z_t with  c a c^-1 = b,  c b c^-1 = a   (SCE paper Level-3 group).

    Element ((w1, w2), c) = a^{w1} b^{w2} c^c, with w1,w2 in {0,1}, c in Z_t.
    The generator c acts on Z_2 x Z_2 by swapping the two coordinates, applied
    c times (so it swaps iff c is odd):
        (v, c)(w, d) = (v + phi_c(w), (c + d) mod t),  phi_c(w)=w if c even else swap(w).
    |G| = 4t. Non-abelian for even t >= 2 (c=1 swaps a<->b).

    NOTE: t must be EVEN. The action phi(c)=swap^c is a homomorphism Z_t -> Aut(V4)
    only when swap^t = id, i.e. t even; for odd t the multiplication is not
    associative (not a group). The paper's DemoL3 uses t = 10.
    """
    if t % 2 != 0:
        raise ValueError(f"semidirect_product_v4 needs even t (got {t}); "
                         "swap^t = id requires t even, else it is not a group.")
    els = [((w1, w2), c) for c in range(t) for w1 in (0, 1) for w2 in (0, 1)]

    def mult(x, y):
        (v1, v2), c = x
        (w1, w2), d = y
        if c % 2 == 1:
            w1, w2 = w2, w1
        return (((v1 + w1) % 2, (v2 + w2) % 2), (c + d) % t)

    def inv(x):
        (v1, v2), c = x
        w1, w2 = (v2, v1) if c % 2 == 1 else (v1, v2)   # w = phi_c(v) (an involution)
        return ((w1, w2), (-c) % t)

    return cls(els, mult, abelian=False, inv_fn=inv)


def _prime_power(q):
    """(p, k) with q = p^k and p prime, else None."""
    p = 2
    while p * p <= q and q % p:
        p += 1
    if q % p:
        p = q
    k, t = 0, q
    while t % p == 0:
        t //= p
        k += 1
    return (p, k) if t == 1 else None


def _poly_rem(a, f, p):
    """Remainder of poly a (coeffs low->high) divided by monic poly f, over F_p."""
    a = a[:]
    df = len(f) - 1
    for i in range(len(a) - 1, df - 1, -1):
        c = a[i]
        if c:
            for j in range(df + 1):
                a[i - df + j] = (a[i - df + j] - c * f[j]) % p
    return a[:df]


def _irreducibles(p, d, _cache={}):
    """Monic irreducible polys of degree d over F_p (a poly is irreducible iff no
    lower irreducible of degree <= d/2 divides it)."""
    if (p, d) not in _cache:
        monic = [list(c) + [1] for c in itertools.product(range(p), repeat=d)]
        if d == 1:
            _cache[(p, d)] = monic
        else:
            lower = []
            for e in range(1, d // 2 + 1):
                lower += _irreducibles(p, e)
            _cache[(p, d)] = [f for f in monic if not any(
                all(x == 0 for x in _poly_rem(f, g, p)) for g in lower)]
    return _cache[(p, d)]


class _GF:
    """Finite field F_q = F_p[x]/(f). Elements are plain ints when q is prime, else
    k-tuples of F_p coefficients (so PSL(2, prime) keeps its flat integer matrices)."""

    def __init__(self, q):
        pk = _prime_power(q)
        assert pk, f"{q} is not a prime power"
        self.q, (self.p, self.k) = q, pk
        if self.k == 1:
            self.elements = list(range(self.p))
            self.zero, self.one = 0, 1
        else:
            self.f = _irreducibles(self.p, self.k)[0]
            self.elements = [tuple(c) for c in itertools.product(range(self.p), repeat=self.k)]
            self.zero = tuple([0] * self.k)
            self.one = tuple([1] + [0] * (self.k - 1))

    def add(self, a, b):
        if self.k == 1:
            return (a + b) % self.p
        return tuple((x + y) % self.p for x, y in zip(a, b))

    def neg(self, a):
        if self.k == 1:
            return (-a) % self.p
        return tuple((-x) % self.p for x in a)

    def mul(self, a, b):
        p, k = self.p, self.k
        if k == 1:
            return (a * b) % p
        f = self.f
        r = [0] * (2 * k - 1)
        for i in range(k):
            if a[i]:
                for j in range(k):
                    r[i + j] = (r[i + j] + a[i] * b[j]) % p
        for i in range(2 * k - 2, k - 1, -1):
            if r[i]:
                c = r[i]
                for j in range(k + 1):
                    r[i - k + j] = (r[i - k + j] - c * f[j]) % p
        return tuple(r[:k])


def psl2(q, cls=Group):
    """PSL(2, F_q) for any prime power q -- the LPS Ramanujan-graph group.

    Elements are SL(2, q) matrices (a, b, c, d) with ad - bc = 1, identified up to sign
    (M ~ -M; canonical rep = min(M, -M)). |PSL(2,q)| = q(q^2-1)/gcd(2,q-1). Entries are
    plain ints for prime q, or F_q tuples for prime-power q (F_q = F_p[x]/(f)).

    Non-abelian for q >= 4 and SIMPLE for q >= 5 -- so it has NO nontrivial normal
    subgroups, hence every proper nontrivial subgroup is NON-normal: the ideal setting
    for a genuine beyond-LP balanced product.
    """
    F = _GF(q)
    O = F.one

    def canon(M):
        return min(M, tuple(F.neg(x) for x in M))

    reps = set()
    for a in F.elements:
        for b in F.elements:
            for c in F.elements:
                for d in F.elements:
                    if F.add(F.mul(a, d), F.neg(F.mul(b, c))) == O:
                        reps.add(canon((a, b, c, d)))

    def mult(M1, M2):
        a, b, c, d = M1
        e, f, g, h = M2
        return canon((F.add(F.mul(a, e), F.mul(b, g)), F.add(F.mul(a, f), F.mul(b, h)),
                      F.add(F.mul(c, e), F.mul(d, g)), F.add(F.mul(c, f), F.mul(d, h))))

    def inv(M):
        a, b, c, d = M                      # det=1 => [[a,b],[c,d]]^-1 = [[d,-b],[-c,a]]
        return canon((d, F.neg(b), F.neg(c), a))

    return cls(sorted(reps), mult, abelian=False, inv_fn=inv)


# --------------------------------------------------------------------------- #
# subgroups, cosets, double cosets                                            #
# --------------------------------------------------------------------------- #
def _mul(G, a, b):
    return G.mul(a, b)          # method interface: table lookup (Group) / computed on demand (LazyGroup)


def subgroup(G, gens):
    """Closure of ``gens`` (element indices) under product and inverse.

    Returns the sorted list of element indices of <gens>. Use ``[G.e]`` (the
    trivial subgroup) to get a pure lifted product out of ``balanced_product``.
    """
    S = {int(G.e)} | {int(g) for g in gens}
    changed = True
    while changed:
        changed = False
        for a in list(S):
            ai = int(G.inv[a])
            if ai not in S:
                S.add(ai); changed = True
            for b in list(S):
                c = _mul(G, a, b)
                if c not in S:
                    S.add(c); changed = True
    return sorted(S)


def left_cosets(G, K):
    """Partition H into left cosets xK. Returns (cosets, coset_id, reps).

    cosets[c] is the sorted element list of the c-th coset; coset_id[element]=c;
    reps[c] is the chosen representative (the smallest element index) of coset c.
    """
    seen, cosets = set(), []
    for x in range(G.q):
        if x in seen:
            continue
        c = sorted({_mul(G, x, k) for k in K})
        seen.update(c)
        cosets.append(c)
    coset_id = {e: ci for ci, c in enumerate(cosets) for e in c}
    reps = [c[0] for c in cosets]
    return cosets, coset_id, reps


def double_cosets(G, K):
    """Representatives of the double cosets K\\H/K (one per double coset)."""
    seen, reps = set(), []
    for g in range(G.q):
        if g in seen:
            continue
        dc = {_mul(G, _mul(G, k1, g), k2) for k1 in K for k2 in K}
        seen.update(dc)
        reps.append(g)
    return reps


def is_normal(G, K):
    """Is K a normal subgroup of H?  (g K g^-1 = K for all g.)"""
    Ks = set(int(k) for k in K)
    for g in range(G.q):
        gi = int(G.inv[g])
        if {_mul(G, _mul(G, g, k), gi) for k in K} != Ks:
            return False
    return True


def degenerates_to_LP(G, K):
    """True iff the single-K coset-orbit BP is really a lifted product.

    A single common K degenerates to an LP (over the quotient H/K, or a mere
    relabelling) exactly when K is normal in H --- and every subgroup of an
    abelian H is normal. Only a NON-normal K in a NON-abelian H gives a
    genuinely beyond-LP code.
    """
    return is_normal(G, K)


# --------------------------------------------------------------------------- #
# coset-orbit balanced product                                                #
# --------------------------------------------------------------------------- #
def _equivariant_matrix(G, K, reps, blocks):
    """H-equivariant 0/1 matrix over coset labels for one protograph.

    ``blocks`` is m x n; block (i,j) is a list of element indices (double-coset
    reps; an F_2 sum). Output has shape (m*D', n*D') with D' = [H:K] = len(reps).
    Block (i,j) entry [cx, cy] = XOR_{s in blocks[i][j]} [ rep(cx)^-1 rep(cy) in K s K ].
    Membership in the double coset K s K is independent of the coset reps, so the
    matrix is genuinely H-equivariant.
    """
    Dp = len(reps)
    m, n = len(blocks), len(blocks[0])
    M = np.zeros((m * Dp, n * Dp), dtype=np.uint8)
    for i in range(m):
        for j in range(n):
            terms = blocks[i][j]
            if not terms:
                continue
            dc_sets = [{_mul(G, _mul(G, k1, s), k2) for k1 in K for k2 in K}
                       for s in terms]
            for cx in range(Dp):
                xi = int(G.inv[reps[cx]])
                for cy in range(Dp):
                    g = _mul(G, xi, reps[cy])
                    bit = 0
                    for dc in dc_sets:
                        if g in dc:
                            bit ^= 1
                    if bit:
                        M[i * Dp + cx, j * Dp + cy] = 1
    return M


def _orbits(labels, act, q):
    """Union-find orbits of label tuples (b0, coset0, b1, coset1) under the
    diagonal action: h maps coset c to act[h, c] on BOTH coset slots."""
    idx = {lab: i for i, lab in enumerate(labels)}
    parent = list(range(len(labels)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for li, (b0, c0, b1, c1) in enumerate(labels):
        for h in range(q):
            lj = idx[(b0, int(act[h, c0]), b1, int(act[h, c1]))]
            ra, rb = find(li), find(lj)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    oid = np.empty(len(labels), dtype=int)
    roots = {}
    for li in range(len(labels)):
        r = find(li)
        roots.setdefault(r, len(roots))
        oid[li] = roots[r]
    return oid, len(roots)


def balanced_product(G, K, A, B):
    """Coset-orbit balanced product (single common stabilizer K).

    Parameters
    ----------
    G : Group
    K : list of subgroup element indices (use ``[G.e]`` for a pure lifted product)
    A, B : protograph matrices; entries are lists of element indices (double-coset
           representatives; F_2 sums allowed).

    Returns
    -------
    (Hx, Hz) : uint8 arrays with Hx Hz^T = 0 (mod 2), for ANY group and any K.
               At K = {e} it is a lifted product; equal to lifted_product(G, A, B)
               for abelian G, and equal up to the left/right regular-rep
               convention for non-abelian G.
    """
    K = sorted(int(k) for k in K)
    _, coset_id, reps = left_cosets(G, K)
    Dp = len(reps)

    Abig = _equivariant_matrix(G, K, reps, A)      # (mA*Dp) x (nA*Dp)
    Bbig = _equivariant_matrix(G, K, reps, B)      # (mB*Dp) x (nB*Dp)
    Hx_big, Hz_big = hypergraph_product(Abig, Bbig)

    mA, nA = len(A), len(A[0])
    mB, nB = len(B), len(B[0])

    # diagonal left action on coset ids:  h . (xK) = (h x)K
    act = np.array([[coset_id[_mul(G, h, reps[c])] for c in range(Dp)]
                    for h in range(G.q)], dtype=int)

    # label lists ordered to match hypergraph_product's row/column blocking
    q1 = [(j, cj, l, cl) for j in range(nA) for cj in range(Dp)
          for l in range(nB) for cl in range(Dp)]            # Q1 = C_A x C_B  (data qubits)
    q2 = [(i, ci, u, cu) for i in range(mA) for ci in range(Dp)
          for u in range(mB) for cu in range(Dp)]            # Q2 = R_A x R_B
    xk = [(i, ci, l, cl) for i in range(mA) for ci in range(Dp)
          for l in range(nB) for cl in range(Dp)]            # X-checks = R_A x C_B
    zk = [(j, cj, u, cu) for j in range(nA) for cj in range(Dp)
          for u in range(mB) for cu in range(Dp)]            # Z-checks = C_A x R_B

    q1o, nQ1 = _orbits(q1, act, G.q)
    q2o, nQ2 = _orbits(q2, act, G.q)
    xo, nX = _orbits(xk, act, G.q)
    zo, nZ = _orbits(zk, act, G.q)
    qubit_oid = np.concatenate([q1o, q2o + nQ1])
    nQ = nQ1 + nQ2

    def first_reps(oid, n):
        rep = [-1] * n
        for i, o in enumerate(oid):
            if rep[o] < 0:
                rep[o] = i
        return rep

    q_rep, z_rep = first_reps(qubit_oid, nQ), first_reps(zo, nZ)

    # Coinvariant quotient of the big hypergraph-product complex by the H-action:
    #   Hx_BP[Ox, P] = XOR_{c in orbit Ox} Hx_big[c, q_rep[P]]     (fix a qubit rep)
    #   Hz_BP[Oz, P] = XOR_{q in orbit P}  Hz_big[z_rep[Oz], q]     (fix a Z-check rep)
    # This is a chain-complex quotient, so Hx_BP Hz_BP^T = 0 by construction.
    Hx = np.zeros((nX, nQ), dtype=np.uint8)
    for P in range(nQ):
        for c in np.nonzero(Hx_big[:, q_rep[P]])[0]:
            Hx[xo[c], P] ^= 1
    Hz = np.zeros((nZ, nQ), dtype=np.uint8)
    for Oz in range(nZ):
        for qq in np.nonzero(Hz_big[z_rep[Oz], :])[0]:
            Hz[Oz, qubit_oid[qq]] ^= 1
    return Hx & 1, Hz & 1


# --------------------------------------------------------------------------- #
# uniform reporting helper for the family self-checks                         #
# --------------------------------------------------------------------------- #
def css_report(Hx, Hz):
    """Return CSS parameters with the authoritative search-weight fields."""
    ok = css_check_commute(Hx, Hz)
    n, k, rx, rz = css_params(Hx, Hz)
    weights = css_weight_report(Hx, Hz)
    return {"n": n, "k": k, "css_ok": bool(ok),
            "row_wt_max": weights["row_wt_max"],
            "col_wt_max": weights["col_wt_max"],
            "overall_weight": weights["overall_weight"]}


if __name__ == "__main__":
    # (1) At K = {e} the balanced product IS a lifted product. For an ABELIAN group
    #     the left/right regular actions coincide, so it equals the package
    #     lifted_product bit-for-bit. (For non-abelian G it is a lifted product too,
    #     but under this module's left/right convention -- so its k can differ from
    #     the package's left-A/right-B convention; both are valid CSS codes.)
    G = abelian_group([3, 4])
    A = [[[G.index[(0, 0)]], [G.index[(1, 1)]], [G.index[(2, 0)]]],
         [[G.index[(1, 0)]], [G.index[(0, 1)]], [G.index[(2, 2)]]]]
    B = [[[G.index[(0, 0)]], [G.index[(1, 0)]], [G.index[(0, 3)]]],
         [[G.index[(2, 0)]], [G.index[(0, 2)]], [G.index[(1, 1)]]]]
    lp = css_report(*lifted_product(G, A, B))
    bp = css_report(*balanced_product(G, [G.e], A, B))
    assert lp["css_ok"] and bp["css_ok"], (lp, bp)
    assert (lp["n"], lp["k"]) == (bp["n"], bp["k"]), (lp, bp)   # exact for abelian G
    # non-abelian sanity: K={e} is still a CSS lifted product of the right size
    Gd = dihedral_group(4)
    Ad = [[[Gd.index[(1, 0)]], [Gd.index[(0, 1)]]], [[Gd.index[(2, 0)]], [Gd.index[(0, 0)]]]]
    Bd = [[[Gd.index[(0, 0)]], [Gd.index[(1, 1)]]], [[Gd.index[(3, 0)]], [Gd.index[(1, 0)]]]]
    bpd = css_report(*balanced_product(Gd, [Gd.e], Ad, Bd))
    assert bpd["css_ok"] and bpd["n"] == css_report(*lifted_product(Gd, Ad, Bd))["n"]
    print(f"[K={{e}} == LP]  abelian: LP=[[{lp['n']},{lp['k']}]] == BP=[[{bp['n']},{bp['k']}]]; "
          f"non-abelian D_4: BP CSS [[{bpd['n']},{bpd['k']}]] OK")

    # (2) genuine beyond-LP: D_6 with a non-normal reflection subgroup K = {e, f}.
    G = dihedral_group(6)
    K = subgroup(G, [G.index[(0, 1)]])           # {e, f}
    assert not degenerates_to_LP(G, K), "expected non-normal K"
    r = lambda a: G.index[(a % 6, 0)]
    rf = lambda a: G.index[(a % 6, 1)]
    A = [[[r(0)], [r(1)]], [[rf(0)], [r(3)]]]
    B = [[[r(0)], [r(2)]], [[rf(1)], [r(4)]]]
    rep = css_report(*balanced_product(G, K, A, B))
    assert rep["css_ok"], rep
    D = len(double_cosets(G, K))
    print(f"[beyond-LP D_6 K={{e,f}}]  [[{rep['n']},{rep['k']}]]  "
          f"CSS OK  D=|K\\H/K|={D}  overall_weight={rep['overall_weight']}")
    print("toolkit self-test passed.")
