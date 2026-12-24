"""LP tier — lifted product over the semidirect product (Z_2 x Z_2) x| Z_t.

This is the SCE paper's Level-3 (group-family mutation) target: a non-abelian
group that is NOT dihedral/dicyclic, reached by making Z_t act on Z_2 x Z_2 by
swapping the two factors:

    (Z_2 x Z_2) x| Z_t  with  c a c^-1 = b,  c b c^-1 = a,   |G| = 4t.

It also shows POLYNOMIAL local terms: several entries are F_2 sums of two or three
group elements (e.g. a + c), not single monomials -- the general F_2[G] entry.

Scalable family (shape 3x5): n = (nA*nB + mA*mB)*|G| = (25 + 9)*4t = 136 t.
The symbolic entries are exactly the paper's DemoL3Child protograph, which is
symbolic in a,b,c and therefore valid at every t. Documented member: t = 10
reproduces the paper's [[1360, 160]].

Run:  ``python families/lp_semidirect.py``.
"""
from toolkit import semidirect_product_v4, lifted_product, css_report

SPEC = {
    "tier": "LP",
    "construction": "lifted_product",
    # 1. group family
    "group_family": "(Z_2 x Z_2) x| Z_t  (semidirect, non-abelian; c swaps a<->b)",
    "valid_t": "t >= 2 and t even  (swap^t = id needs t even, else not a group)",
    # 2. stabilizer
    "stabilizer_K": "{e}",
    # 3. protograph shape
    "shape": {"A": [3, 5], "B": [3, 5]},
    # 4. local terms: F_2[G] polynomials in a, b, c (sums allowed, e.g. a + c)
    "local_terms": "polynomial entries in a,b,ab,c,ac,bc,abc (SCE DemoL3 protograph)",
    "scaling_rule": "n = (nA*nB + mA*mB) * |G| = (25 + 9) * 4t = 136 t",
    "beyond_LP": False,
}


def _elements(G):
    """Return the eight named group elements as element indices."""
    idx = lambda w1, w2, c: G.index[((w1, w2), c)]
    return dict(
        e=idx(0, 0, 0), a=idx(1, 0, 0), b=idx(0, 1, 0), ab=idx(1, 1, 0),
        c=idx(0, 0, 1), ac=idx(1, 0, 1), bc=idx(0, 1, 1), abc=idx(1, 1, 1),
    )


def generate(t):
    """Scalable semidirect family, shape 3x5 (SCE DemoL3 symbolic protograph)."""
    G = semidirect_product_v4(t)
    g = _elements(G)
    e, a, b, ab = g["e"], g["a"], g["b"], g["ab"]
    c, ac, bc, abc = g["c"], g["ac"], g["bc"], g["abc"]
    # each cell is an F_2 sum (list) of group elements
    A = [[[e], [a, c], [b], [ab], [ac, ab]],
         [[bc], [e], [ab, a, bc], [c], [a]],
         [[b, ab], [ac], [e], [bc, c], [ab]]]
    B = [[[e], [c], [b], [ac], [ab, a]],
         [[a, b], [e], [c], [abc], [b]],
         [[bc], [e, ab], [a], [b], [abc, c]]]
    return lifted_product(G, A, B)


FAMILY_T = [2, 4, 6, 8]      # even t only (see valid_t)
PAPER_INSTANCES = {
    # DemoL3Child: same symbolic protograph at t=10
    "DemoL3Child": (10, (1360, 160), "(Z_2 x Z_2) x| Z_10"),
}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] scalable {SPEC['group_family']}  shape={SPEC['shape']}  (n=136t)")
    for t in FAMILY_T:
        rep = css_report(*generate(t))
        assert rep["css_ok"], f"CSS failed at t={t}"
        print(f"  t={t:>3}: [[{rep['n']},{rep['k']}]]  "
              f"overall_weight={rep['overall_weight']}")
    for name, (t, (n_exp, k_exp), note) in PAPER_INSTANCES.items():
        rep = css_report(*generate(t))
        assert rep["css_ok"] and (rep["n"], rep["k"]) == (n_exp, k_exp), \
            f"{name}: got {rep}, expected {(n_exp, k_exp)}"
        print(f"  {name} (t={t}): [[{rep['n']},{rep['k']}]]  ({note})  == paper OK")
    print("LP semidirect tier OK")
