"""LP tier — lifted product over ABELIAN groups (cyclic products).

The lifted product generalises BB by allowing a general finite group and larger
protographs. Here the group is still abelian (so left = right regular action and
the code is a quasi-cyclic / generalised-bicycle code), but the protograph shape
is 3x4 instead of 1x1 -- already far richer than BB.

    A, B in F_2[G]^{mA x nA};   Hx = [A~ (x) I | I (x) B~^T],  Hz = [I (x) B~ | A~^T (x) I]
    n = (nA*nB + mA*mB) * |G|.

Scalable family here: G = Z_3 x Z_t, shape 3x4, so n = (16 + 9)*3t = 75*t.
Also builds three high-performing abelian elites transcribed verbatim from the
SCE paper (arXiv:2606.24808, §S7) as documented members.

Run:  ``python families/lp_cyclic_product.py``.
"""
from toolkit import abelian_group, lifted_product, css_report

SPEC = {
    "tier": "LP",
    "construction": "lifted_product",
    # 1. group family
    "group_family": "Z_3 x Z_t  (abelian)",
    "valid_t": "t >= 5",
    # 2. stabilizer
    "stabilizer_K": "{e}",
    # 3. protograph shape
    "shape": {"A": [3, 4], "B": [3, 4]},
    # 4. local terms: singleton group elements x^i y^j (i in Z_3, j in Z_t)
    "local_terms": "one monomial x^i y^j per cell (see generate)",
    "scaling_rule": "n = (nA*nB + mA*mB) * |G| = (16 + 9) * 3t = 75 t",
    "beyond_LP": False,
}


def generate(t):
    """Scalable abelian family: G = Z_3 x Z_t, 3x4 protographs."""
    G = abelian_group([3, t])
    g = lambda i, j: G.index[(i % 3, j % t)]          # element x^i y^j
    A = [[[g(0, 0)], [g(1, 1)], [g(2, 0)], [g(0, 2)]],
         [[g(1, 0)], [g(0, 1)], [g(1, 3)], [g(2, 0)]],
         [[g(0, 1)], [g(2, 2)], [g(0, 0)], [g(1, 0)]]]
    B = [[[g(0, 0)], [g(1, 0)], [g(2, 1)], [g(0, 3)]],
         [[g(2, 0)], [g(0, 2)], [g(1, 0)], [g(1, 1)]],
         [[g(0, 4)], [g(2, 0)], [g(0, 1)], [g(2, 0)]]]
    return lifted_product(G, A, B)


# ---- documented paper elites (transcribed from arXiv:2606.24808 §S7) -------- #
def r1elite01():
    """R1Elite01: G = Z_3 x Z_14, 3x5.  Paper: [[1428, 186, <=18]]."""
    G = abelian_group([3, 14])
    g = lambda i, j: G.index[(i % 3, j % 14)]
    A = [[[g(2, 8)], [g(1, 10)], [g(2, 6)], [g(0, 0)], [g(2, 10)]],
         [[g(1, 4)], [g(2, 8)], [g(1, 7)], [g(2, 7)], [g(1, 9)]],
         [[g(0, 13)], [g(2, 4)], [g(1, 13)], [g(0, 4)], [g(0, 5)]]]
    B = [[[g(0, 10)], [g(0, 6)], [g(1, 0)], [g(0, 5)], [g(2, 6)]],
         [[g(0, 6)], [g(1, 1)], [g(0, 9)], [g(0, 5)], [g(1, 12)]],
         [[g(0, 3)], [g(0, 3)], [g(0, 1)], [g(2, 2)], [g(0, 7)]]]
    return lifted_product(G, A, B)


def r1elite02():
    """R1Elite02: G = Z_2 x Z_2 x Z_11, 3x5.  Paper: [[1496, 198, <=16]]."""
    G = abelian_group([2, 2, 11])
    h = lambda i, j, k: G.index[(i % 2, j % 2, k % 11)]   # a^i b^j c^k
    A = [[[h(0, 0, 5)], [h(1, 0, 7)], [h(0, 0, 2)], [h(0, 0, 6)], [h(1, 1, 2)]],
         [[h(1, 1, 2)], [h(0, 1, 3)], [h(0, 1, 4)], [h(0, 1, 10)], [h(1, 0, 6)]],
         [[h(0, 0, 1)], [h(1, 0, 10)], [h(0, 0, 3)], [h(0, 1, 1)], [h(0, 0, 9)]]]
    B = [[[h(1, 1, 4)], [h(1, 1, 3)], [h(0, 0, 0)], [h(0, 1, 0)], [h(0, 1, 0)]],
         [[h(1, 0, 3)], [h(1, 1, 2)], [h(0, 1, 8)], [h(1, 1, 4)], [h(0, 0, 7)]],
         [[h(0, 1, 4)], [h(1, 0, 1)], [h(1, 0, 2)], [h(1, 0, 7)], [h(0, 1, 5)]]]
    return lifted_product(G, A, B)


def r3eliteP01():
    """R3EliteP01: G = Z_30 x Z_2, 3x4.  Paper: [[1500, 81, <=18]]."""
    G = abelian_group([30, 2])
    g = lambda i, j: G.index[(i % 30, j % 2)]            # x^i y^j
    A = [[[g(22, 0)], [g(17, 0)], [g(19, 0)], [g(21, 0)]],
         [[g(23, 1)], [g(11, 1)], [g(22, 1)], [g(10, 1)]],
         [[g(1, 0)], [g(28, 0)], [g(2, 0)], [g(29, 0)]]]
    B = [[[g(28, 1)], [g(11, 1)], [g(7, 1)], [g(17, 1)]],
         [[g(26, 0)], [g(18, 1)], [g(29, 0)], [g(21, 1)]],
         [[g(5, 1)], [g(28, 1)], [g(21, 1)], [g(25, 1)]]]
    return lifted_product(G, A, B)


FAMILY_T = [5, 6, 7, 8, 9]
PAPER_INSTANCES = {
    "R1Elite01": (r1elite01, (1428, 186), "Z_3 x Z_14"),
    "R1Elite02": (r1elite02, (1496, 198), "Z_2 x Z_2 x Z_11"),
    "R3EliteP01": (r3eliteP01, (1500, 81), "Z_30 x Z_2"),
}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] scalable {SPEC['group_family']}  shape={SPEC['shape']}  (n=75t)")
    for t in FAMILY_T:
        rep = css_report(*generate(t))
        assert rep["css_ok"], f"CSS failed at t={t}"
        print(f"  t={t:>3}: [[{rep['n']},{rep['k']}]]  "
              f"overall_weight={rep['overall_weight']}")
    print("documented paper elites (arXiv:2606.24808 §S7):")
    for name, (fn, (n_exp, k_exp), note) in PAPER_INSTANCES.items():
        rep = css_report(*fn())
        assert rep["css_ok"] and (rep["n"], rep["k"]) == (n_exp, k_exp), \
            f"{name}: got {rep}, expected {(n_exp, k_exp)}"
        print(f"  {name:>11}: [[{rep['n']},{rep['k']}]]  ({note})  == paper OK")
    print("LP abelian tier OK")
