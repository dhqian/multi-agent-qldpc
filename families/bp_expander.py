"""BP tier -- beyond-LP balanced product of an EXPANDER/TANNER code and repetition.

Same idea as ``lp_expander.py`` (a finite Sipser-Spielman Tanner code as the
protograph, balanced-producted with a repetition code), but now over a NON-ABELIAN
group with a NON-NORMAL stabilizer K -- so the coset-orbit balanced product is
genuinely beyond lifted product. The expander factor is the
Tanner code of the 4-regular Cayley graph Cay(D_m, {r, r^2, r^-1, r^-2}) with the
[4,1,4] local code; the other factor is a repetition code 1+x.

    H = D_m (dihedral),  K = {e, f}  (non-normal reflection),
    n = (nA*nB + mA*mB) * |K\\H/K| = 5 * |K\\H/K|.

At this small finite size the balanced product mostly collapses (k=0); D_6 gives a
non-trivial beyond-LP code [[20, 3, 2]]. This is a *worked example* of the motif
"expander protograph + non-normal K", not a smooth family -- good finite expander
codes need larger, higher-degree graphs (the paper's goodness is asymptotic).

Run:  ``python families/bp_expander.py``.
"""
import numpy as np

from toolkit import (dihedral_group, subgroup, double_cosets, degenerates_to_LP,
                     balanced_product, css_report)
from expander import tanner_protograph

L_414 = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)

SPEC = {
    "tier": "BP",
    "construction": "coset_orbit_balanced_product  (expander (x) repetition, non-normal K)",
    "group_family": "D_m  (dihedral, non-abelian)",
    "valid_t": "m >= 3 (non-trivial k only at some m; m=6 works)",
    "stabilizer_K": "{e, f}  (non-normal reflection)  <-- beyond-LP knob",
    "shape": {"A": [1, 1], "B": [3, 2]},
    "local_terms": "A=[1+r];  B = tanner_protograph(D_m, {r, r^2}, [4,1,4])",
    "scaling_rule": "n = (nA*nB + mA*mB) * |K\\H/K| = 5 * |K\\H/K|",
    "beyond_LP": True,
}


def _group_K_gens(m):
    G = dihedral_group(m)
    K = subgroup(G, [G.index[(0, 1)]])                 # {e, f}
    gens = [G.index[(1, 0)], G.index[(2, 0)]]          # r, r^2 (non-involutions for m>=3)
    return G, K, gens


def generate(m):
    """Beyond-LP balanced product (repetition) (x) (Tanner code on Cay(D_m,{r,r^2}))."""
    G, K, gens = _group_K_gens(m)
    B = tanner_protograph(G, gens, L_414)
    A = [[[G.e, gens[0]]]]                             # repetition 1 + r
    return balanced_product(G, K, A, B)


FAMILY_T = [6]                # the finite member that gives k>0 (see scan in __main__)
PAPER_INSTANCES = {}          # constructed here


if __name__ == "__main__":
    G0, K0, _ = _group_K_gens(6)
    print(f"[{SPEC['tier']}] expander (x) repetition, {SPEC['group_family']}  "
          f"K={SPEC['stabilizer_K']}")
    print(f"  D_6: K non-normal? {not degenerates_to_LP(G0, K0)}  "
          f"(=> genuine beyond-LP)")
    assert not degenerates_to_LP(G0, K0)
    print("  scan over m (most collapse to k=0 at this finite size):")
    for m in (5, 6, 7, 8):
        G, K, _ = _group_K_gens(m)
        rep = css_report(*generate(m))
        assert rep["css_ok"], f"CSS failed at m={m}"
        flag = "  <-- non-trivial beyond-LP" if rep["k"] > 0 else ""
        print(f"    m={m}: [[{rep['n']},{rep['k']}]]  D=|K\\H/K|={len(double_cosets(G, K))}  "
              f"overall_weight={rep['overall_weight']}{flag}")
    rep = css_report(*generate(6))
    assert rep["k"] > 0 and rep["css_ok"]
    print(f"  worked example: D_6 -> [[{rep['n']},{rep['k']},2]]  (d=2 via QDistEvol; beyond-LP)")
    print("BP expander tier OK  (expander protograph + non-normal K = beyond-LP)")
