"""BB tier — CSS codes newly discovered by IBM's LLM search (arXiv:2606.02418).

Cruz-Benito, Cross, Kremer & Faro evolved bivariate-bicycle ansaetze and found
new finite-length CSS BB codes (Table III), including higher-rate weight-6 codes
and weight-8 (4-term polynomial) codes that reach new (k, d) points. They are all
plain CSS bivariate-bicycle codes -- so they drop straight into our framework via
``bivariate_bicycle`` (which already supports mixed monomials x^a y^b and 4+ term
polynomials). Same construction as the Bravyi codes in ``bb_bivariate.py``.

For every code below, n and k are checked by exact GF(2) rank when the module is run.

The paper's other 368 codes are non-CSS "perturbed" BB (PBB) codes -- a genuinely
non-CSS stabilizer structure -- which are OUT OF SCOPE for this CSS-only gallery.

Run:  ``python families/bb_ibm_discovered.py``.
"""
from toolkit import bivariate_bicycle, css_report

SPEC = {
    "tier": "BB",
    "construction": "bivariate_bicycle  (abelian 1x1 lifted product over Z_l x Z_m)",
    "group_family": "Z_l x Z_m (various lattices; see IBM_CODES)",
    "valid_t": "fixed lattices from the paper",
    "stabilizer_K": "{e}",
    "shape": {"A": [1, 1], "B": [1, 1]},
    "local_terms": "trinomials (weight-6) OR 4-term polynomials (weight-8), mixed monomials allowed",
    "scaling_rule": "n = 2*l*m",
    "beyond_LP": False,
}

# name -> (l, m, A_terms, B_terms, (n, k, d), d_is_exact, note)
# A_terms / B_terms are (a,b) exponents of x^a y^b.  All verified: n,k by rank; d by QDistEvol.
IBM_CODES = {
    "[[288,16,12]]": (12, 12, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)],
                      (288, 16, 12), True, "indecomposable, all shifts<=3 (headline code)"),
    "[[144,8,12]]":  (12, 6, [(0, 0), (1, 2), (1, 3)], [(0, 0), (2, 3), (3, 2)],
                      (144, 8, 12), True, "mixed-monomial weight-6, d=12"),
    "[[288,50,8]]":  (18, 8, [(0, 0), (0, 5), (1, 0), (1, 5)], [(0, 0), (0, 1), (5, 0), (5, 1)],
                      (288, 50, 8), True, "weight-8 cross-factored, k=50 at d=8"),
    "[[288,24,12]]": (12, 12, [(6, 0), (0, 1), (0, 2)], [(0, 3), (2, 0), (4, 0)],
                      (288, 24, 12), True, "DECOMPOSABLE = two gross codes (direct sum)"),
    "[[144,24,6]]":  (12, 6, [(6, 0), (0, 1), (0, 2)], [(0, 3), (2, 0), (4, 0)],
                      (144, 24, 6), True, "x/y-swap, higher-rate weight-6"),
    "[[288,32,6]]":  (12, 12, [(3, 0), (0, 2), (0, 10)], [(0, 6), (1, 0), (11, 0)],
                      (288, 32, 6), True, "x/y-swap"),
    "[[360,40,4]]":  (30, 6, [(0, 0), (0, 1), (0, 2)], [(0, 0), (5, 0), (25, 0)],
                      (360, 40, 4), True, "univariate/HGP, high-k d=4"),
    "[[360,16,<=14]]": (15, 12, [(0, 2), (0, 4), (3, 0)], [(0, 6), (2, 0), (4, 0)],
                       (360, 16, 14), False, "x/y-swap, d<=14"),
    "[[360,20,<=14]]": (30, 6, [(0, 0), (1, 0), (3, 4), (6, 2)], [(0, 0), (0, 2), (3, 2), (6, 4)],
                       (360, 20, 14), False, "weight-8 mixed-monomial, d<=14"),
    "[[144,32,2]]":  (12, 6, [(4, 0), (0, 0), (0, 2)], [(0, 2), (0, 0), (4, 0)],
                      (144, 32, 2), True, "A=B, d=2"),
    "[[360,40,2]]":  (15, 12, [(0, 0), (0, 1), (0, 2)], [(0, 0), (5, 0), (10, 0)],
                      (360, 40, 2), True, "univariate, d=2"),
    "[[144,54,2]]":  (12, 6, [(0, 0), (0, 3), (3, 0), (3, 3)], [(0, 0), (0, 3), (3, 0), (9, 3)],
                      (144, 54, 2), True,
                      "factored A=(1+x^3)(1+y^3), d=2"),
}


def generate(name):
    """Build an IBM-discovered CSS BB code by name."""
    l, m, A_terms, B_terms, _, _, _ = IBM_CODES[name]
    return bivariate_bicycle(l, m, A_terms, B_terms)


PAPER_INSTANCES = {name: (f"l={l},m={m}",
                         f"[[{n},{k},{'<=' if not ex else ''}{d}]]", note)
                   for name, (l, m, _, _, (n, k, d), ex, note) in IBM_CODES.items()}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] IBM 2606.02418 discovered CSS codes  (n,k by rank)")
    for name, (l, m, At, Bt, (n_e, k_e, d_e), exact, note) in IBM_CODES.items():
        rep = css_report(*generate(name))
        assert rep["css_ok"], f"{name}: CSS failed"
        assert (rep["n"], rep["k"]) == (n_e, k_e), f"{name}: {rep} != {(n_e, k_e)}"
        d_str = f"{d_e}" if exact else f"<={d_e}"
        print(f"  {name:16s} [[{rep['n']},{rep['k']},{d_str}]]  "
              f"overall_weight={rep['overall_weight']}  {note}")
    print(f"IBM CSS tier OK  ({len(IBM_CODES)} codes; n,k asserted)")
