"""BB tier — Bivariate-Bicycle codes = the abelian, 1x1 special case of LP.

A BB code (Bravyi et al., Nature 2024) is a lifted product over the abelian group
G = Z_l x Z_m with 1x1 protographs A=[a(x,y)], B=[b(x,y)], where x,y are the two
commuting cyclic shifts. So it is the *most special* member of the hierarchy:

    Balanced Product (BP)  ⊃  Lifted Product (LP)  ⊃  Bivariate Bicycle (BB)

    Hx = [A | B],   Hz = [B^T | A^T],   n = 2*l*m.

This script builds the standard Bravyi BB codes via ``bivariate_bicycle`` AND,
to make "BB = abelian 1x1 LP" concrete, rebuilds each one via ``lifted_product``
over ``abelian_group([l, m])`` and checks they are the same code (same [[n, k]],
both valid CSS). The two matrices differ only by the shift orientation
(``bivariate_bicycle`` uses x: i -> i+1, our left-regular action uses i -> i-1),
which is an immaterial relabelling.

Run:  ``python families/bb_bivariate.py``.
"""
from toolkit import (abelian_group, bivariate_bicycle, lifted_product, css_report)

# --------------------------------------------------------------------------- #
# SPEC — the four axes                                                        #
# --------------------------------------------------------------------------- #
SPEC = {
    "tier": "BB",
    "construction": "bivariate_bicycle  (== lifted_product over abelian_group([l,m]), 1x1)",
    # 1. group family
    "group_family": "Z_l x Z_m (abelian, two commuting cyclic shifts x, y)",
    "valid_t": "any l, m >= 2",
    # 2. stabilizer
    "stabilizer_K": "{e}  (pure lifted product)",
    # 3. protograph shape  (1x1 in the group algebra F_2[Z_l x Z_m])
    "shape": {"A": [1, 1], "B": [1, 1]},
    # 4. local terms: two bivariate polynomials in x, y (given as (a,b) exponents)
    "local_terms": "A = sum x^a y^b,  B = sum x^a y^b  (3 monomials each, Bravyi)",
    "scaling_rule": "n = 2*l*m",
    "beyond_LP": False,
}

# Standard Bravyi et al. 2024 BB codes: name -> (l, m, A_terms, B_terms, expected [[n,k,d]])
BB_CODES = {
    "bb_72":  (6, 6,  [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], (72, 12, 6)),
    "bb_144": (12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], (144, 12, 12)),
    "bb_288": (12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)], (288, 12, 18)),
}


# --------------------------------------------------------------------------- #
# generate — two equivalent realisations of the same family                   #
# --------------------------------------------------------------------------- #
def generate(name):
    """BB code by its Bravyi name, via the bivariate-bicycle constructor."""
    l, m, A_terms, B_terms, _ = BB_CODES[name]
    return bivariate_bicycle(l, m, A_terms, B_terms)


def generate_as_lp(name):
    """The SAME BB code, built as a 1x1 lifted product over Z_l x Z_m.

    Shows BB is an LP special case: feed the monomial exponents (a,b) as the
    (single) group-algebra entries of the 1x1 protographs A, B.
    """
    l, m, A_terms, B_terms, _ = BB_CODES[name]
    G = abelian_group([l, m])
    A = [[[G.index[(a % l, b % m)] for (a, b) in A_terms]]]   # 1x1, one polynomial entry
    B = [[[G.index[(a % l, b % m)] for (a, b) in B_terms]]]
    return lifted_product(G, A, B)


FAMILY_MEMBERS = list(BB_CODES)
PAPER_INSTANCES = {name: (f"l={l},m={m}", f"[[{n},{k},{d}]]", "Bravyi et al. 2024")
                   for name, (l, m, _, _, (n, k, d)) in BB_CODES.items()}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] {SPEC['group_family']}  shape={SPEC['shape']}")
    for name in FAMILY_MEMBERS:
        rep = css_report(*generate(name))                 # via bivariate_bicycle
        rep_lp = css_report(*generate_as_lp(name))         # via abelian 1x1 lifted_product
        n_exp, k_exp, d_exp = BB_CODES[name][4]
        assert rep["css_ok"], f"{name}: CSS failed"
        assert (rep["n"], rep["k"]) == (n_exp, k_exp), f"{name}: {rep} != {(n_exp, k_exp)}"
        same = rep_lp["css_ok"] and (rep_lp["n"], rep_lp["k"]) == (rep["n"], rep["k"])
        assert same, f"{name}: abelian-1x1-LP gave {rep_lp}, expected {(rep['n'], rep['k'])}"
        print(f"  {name:>7}: [[{rep['n']},{rep['k']},{d_exp}]]  "
              f"overall_weight={rep['overall_weight']}  same as LP(abelian,1x1): {same}")
    print("BB tier OK  (each BB code = an abelian 1x1 lifted product, same [[n,k]])")
