"""TEMPLATE — the canonical shape every family script in this gallery follows.

Copy this file to start a new code family. A "family" is a *parametrised* recipe
`generate(t) -> (Hx, Hz)`: one knob `t` (usually the group-size parameter) sweeps
out a whole sequence of CSS codes, exactly like the SCE paper's fixed-shape
lifted-product families (arXiv:2606.24808).

The point of the gallery is to make the specification explicit. A code family is
pinned down by exactly FOUR axes (this is the `Sigma_BP` recipe used by the search
framework, written out as runnable code):

    1. group family      H(t)
    2. stabilizer        subgroup K <= H(t)   (BP's extra knob; {e} for LP/BB)
    3. protograph shape  (mA x nA), (mB x nB)
    4. local terms       the group-algebra / double-coset entries of A, B

Everything below the `SPEC` dict is the executable realisation of that spec.

Run it:  ``python families/_template.py``  (prints [[n,k]] and checks Hx Hz^T = 0).
"""
from toolkit import cyclic_group, lifted_product, css_report

# --------------------------------------------------------------------------- #
# SPEC — the four axes (human- and LLM-readable; mirrors Sigma_BP)            #
# --------------------------------------------------------------------------- #
SPEC = {
    "tier": "LP",                       # BB | LP | BP  (BB c LP c BP)
    "construction": "lifted_product",   # lifted_product | balanced_product | bivariate_bicycle
    # 1. group family H(t)
    "group_family": "Z_t (cyclic)",
    "valid_t": "t >= 3",
    # 2. stabilizer K (point stabilizer of the coset action); {e} == pure LP
    "stabilizer_K": "{e}",
    # 3. protograph shape
    "shape": {"A": [1, 1], "B": [1, 1]},
    # 4. local terms: each entry is an F_2 sum of group elements (here, of x^i)
    "local_terms": "A=[e + x], B=[e + x^2]  (x = generator of Z_t)",
    "scaling_rule": "n = (nA*nB + mA*mB) * |H| = 2 * t",
    "beyond_LP": False,                 # True only for non-normal K in a non-abelian H
}


# --------------------------------------------------------------------------- #
# generate(t) — the executable realisation of SPEC                            #
# --------------------------------------------------------------------------- #
def generate(t):
    """Build family member t and return (Hx, Hz)."""
    G = cyclic_group(t)                       # 1. group
    x = G.index[1 % t]                        # generator x
    e = G.index[0]                            # identity
    # 4. local terms as lists of element indices (F_2 sums); shape is 1x1 (axis 3)
    A = [[[e, x]]]                            # entry = e + x
    B = [[[e, G.index[2 % t]]]]               # entry = e + x^2
    return lifted_product(G, A, B)            # K = {e} implicitly -> lifted product


# small, fast members for the self-check
FAMILY_T = [4, 6, 8, 10]

# specific named instances worth remembering (documented; may be large / from a paper)
PAPER_INSTANCES = {
    # "name": (t, "[[n,k,d]]", "one-line note")
}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] {SPEC['group_family']}  K={SPEC['stabilizer_K']}  "
          f"shape={SPEC['shape']}")
    for t in FAMILY_T:
        rep = css_report(*generate(t))
        assert rep["css_ok"], f"CSS FAILED at t={t}"
        print(f"  t={t:>3}: [[{rep['n']},{rep['k']}]]  "
              f"overall_weight={rep['overall_weight']} "
              f"(row={rep['row_wt_max']}, total_col={rep['col_wt_max']})")
