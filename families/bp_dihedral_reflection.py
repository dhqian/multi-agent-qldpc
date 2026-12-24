"""BP tier — genuine BEYOND-LP balanced product: D_m with a non-normal K.

This is the whole point of balanced product over lifted product: the extra knob
is the *stabilizer* subgroup K. When K is a NON-normal subgroup of a non-abelian
group, the coset-orbit balanced product is NOT a lifted product. Here:

    H = D_m = <r, f | r^m = f^2 = e, f r f = r^-1>   (dihedral, |H| = 2m)
    K = {e, f}   -- an order-2 reflection subgroup, NON-normal for m >= 3.

The construction (toolkit.balanced_product): build H-equivariant A, B over the
coset set H/K, hypergraph-product them, then quotient by the diagonal H-action.
Local terms are chosen from the double cosets K\\H/K.

    n = (nA*nB + mA*mB) * |K\\H/K|.  With shape 2x3 that is 13 * |K\\H/K|.

The family scales by the group parameter m, exactly like the paper's LP families
-- but it is a strictly larger construction class.

Run:  ``python families/bp_dihedral_reflection.py``.
"""
from toolkit import (dihedral_group, subgroup, double_cosets, is_normal,
                     degenerates_to_LP, balanced_product, css_report)

SPEC = {
    "tier": "BP",
    "construction": "coset_orbit_balanced_product",
    # 1. group family
    "group_family": "D_m  (dihedral, non-abelian)",
    "valid_t": "m >= 3",
    # 2. stabilizer  <-- the beyond-LP knob
    "stabilizer_K": "{e, f}  (order-2 reflection; NON-normal for m >= 3)",
    # 3. protograph shape
    "shape": {"A": [2, 3], "B": [2, 3]},
    # 4. local terms: double-coset representatives (here powers of r)
    "local_terms": "F_2 sums of r-powers per cell (double-coset reps; see generate)",
    "scaling_rule": "n = (nA*nB + mA*mB) * |K\\H/K| = 13 * |K\\H/K|",
    "beyond_LP": True,
}


def _group_and_K(m):
    G = dihedral_group(m)
    K = subgroup(G, [G.index[(0, 1)]])     # {e, f},  f = index (0,1)
    return G, K


def generate(m):
    """Beyond-LP dihedral family member m."""
    G, K = _group_and_K(m)
    r = lambda a: G.index[(a % m, 0)]      # rotation r^a
    e = r(0)
    A = [[[e, r(1)], [e, r(2)], [e, r(3)]],
         [[e, r(3)], [e, r(2)], [e, r(2)]]]
    B = [[[r(2), r(3)], [r(1), r(2)], [r(1), r(3)]],
         [[r(1), r(2)], [r(2), r(3)], [r(1), r(3)]]]
    return balanced_product(G, K, A, B)


FAMILY_T = [5, 6, 7]     # m=8 is also valid CSS but its stab weight (16) exceeds the SCE cap (14)
PAPER_INSTANCES = {}     # none: the paper only has LP examples; this family is constructed here


if __name__ == "__main__":
    G0, K0 = _group_and_K(6)
    print(f"[{SPEC['tier']}] {SPEC['group_family']}  K={SPEC['stabilizer_K']}  "
          f"shape={SPEC['shape']}")
    print(f"  K normal in D_6? {is_normal(G0, K0)}   degenerates_to_LP? "
          f"{degenerates_to_LP(G0, K0)}   (False => genuine beyond-LP)")
    assert not degenerates_to_LP(G0, K0)
    for m in FAMILY_T:
        G, K = _group_and_K(m)
        D = len(double_cosets(G, K))
        rep = css_report(*generate(m))
        assert rep["css_ok"], f"CSS failed at m={m}"
        assert rep["k"] > 0, f"k=0 at m={m}"
        print(f"  m={m:>3}: [[{rep['n']},{rep['k']}]]  D=|K\\H/K|={D}  "
              f"overall_weight={rep['overall_weight']}")
    print("BP dihedral tier OK  (beyond-LP: non-normal reflection stabilizer)")
