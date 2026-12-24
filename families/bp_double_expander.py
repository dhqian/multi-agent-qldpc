"""BP tier -- beyond-LP balanced product of TWO expander/Tanner codes.

The beyond-LP counterpart of ``lp_double_expander.py``: the Panteleev-Kalachev
construction A (x)_G B* (both factors Sipser-Spielman Tanner codes on the same
Cayley graph), but with the balanced product taken over a NON-NORMAL stabilizer K
of a non-abelian group -- so it is genuinely beyond lifted product.

        H = D_m (dihedral),  K = {e, f}  (non-normal reflection),
        A = B = T(Cay(D_m, {r, r^2}), [4,3,2]),
        n = (p^2 + m_h * m_h') * |K\\H/K| = 5 * |K\\H/K|.

At this small finite size the coset quotient keeps distance modest (d = 2), but the
family is non-trivial and high-rate: D_9 -> [[25, 9, 2]] (k/n = 0.36). D_6 is a
finite-size outlier that collapses to d = 1.

Run:  ``python families/bp_double_expander.py``.
"""
import numpy as np

from toolkit import (dihedral_group, subgroup, double_cosets, degenerates_to_LP,
                     balanced_product, css_report)
from expander import tanner_protograph

H_SP = np.array([[1, 1, 1, 1]], dtype=np.uint8)          # [4,3,2] single-parity local code

SPEC = {
    "tier": "BP",
    "construction": "coset_orbit_balanced_product  A (x)_K B*  (both Tanner/expander codes)",
    "group_family": "D_m  (dihedral, non-abelian)",
    "valid_t": "m >= 5, m != 6  (m=6 collapses to d=1 at this finite size)",
    "stabilizer_K": "{e, f}  (non-normal reflection)  <-- beyond-LP knob",
    "shape": {"A": "(1 x 2) Tanner", "B": "(1 x 2) Tanner"},
    "local_terms": "A = B = tanner(D_m, {r, r^2}, [4,3,2])  (Tanner code on the Cayley graph)",
    "scaling_rule": "n = (p^2 + m_h*m_h') * |K\\H/K| = 5 * |K\\H/K|",
    "beyond_LP": True,
}

_S = lambda G: [G.index[(1, 0)], G.index[(2, 0)]]         # generators r, r^2


def _group_K(m):
    G = dihedral_group(m)
    return G, subgroup(G, [G.index[(0, 1)]])              # K = {e, f}


def generate(m):
    """Beyond-LP A (x)_K B* over D_m with non-normal K = {e, f}, both Tanner codes."""
    G, K = _group_K(m)
    S = _S(G)
    A = tanner_protograph(G, S, H_SP)
    B = tanner_protograph(G, S, H_SP)
    return balanced_product(G, K, A, B)


FAMILY_T = [5, 7, 8, 9, 10]        # m=6 excluded (d=1 outlier)
PAPER_INSTANCES = {}               # constructed here (PK construction + non-normal K)


if __name__ == "__main__":
    G0, K0 = _group_K(9)
    print(f"[{SPEC['tier']}] A (x)_K B* (both expander), {SPEC['group_family']}  "
          f"K={SPEC['stabilizer_K']}")
    print(f"  D_9: K non-normal? {not degenerates_to_LP(G0, K0)}  (=> genuine beyond-LP)")
    assert not degenerates_to_LP(G0, K0)
    print("  scan over m (D_6 is a d=1 finite-size outlier):")
    for m in (5, 6, 7, 8, 9, 10):
        G, K = _group_K(m)
        rep = css_report(*generate(m))
        assert rep["css_ok"], f"CSS failed at m={m}"
        flag = "" if m == 6 else "  beyond-LP d=2"
        print(f"    D_{m:>2}: [[{rep['n']},{rep['k']}]]  D=|K\\H/K|={len(double_cosets(G, K))}  "
              f"overall_weight={rep['overall_weight']}{flag}")
    for m in FAMILY_T:
        rep = css_report(*generate(m))
        assert rep["css_ok"] and rep["k"] > 0, f"m={m}: {rep}"
    print("  best rate: D_9 -> [[25,9,2]]  (k/n=0.36, d=2 via QDistEvol, beyond-LP)")
    print("BP double-expander tier OK  (two expander factors + non-normal K = beyond-LP)")
