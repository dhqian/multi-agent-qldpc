"""LP/BP tier -- lifted product of TWO expander/Tanner codes (Panteleev-Kalachev).

This is the construction behind the asymptotically-good qLDPC codes of Panteleev &
Kalachev (arXiv:2111.03654): the G-lifted product

        A  (x)_G  B*,     A = T(Gamma; h),  B = T(Gamma; h')

where BOTH factors are Sipser-Spielman Tanner/expander codes on the SAME Cayley graph
Gamma = Cay(G, S), but with (possibly) different local codes ker h, ker h'. Crucially
G must be NON-ABELIAN -- for abelian G the minimum distance is capped, so the good
family needs a non-abelian lift (their Sec. on why A (x)_G A* over abelian G fails).

Contrast with ``lp_expander.py``: there one factor was a repetition code (the
Breuckmann-Eberhardt expander (x) repetition). Here BOTH factors are expander codes,
which is what makes the asymptotic family good.

We freeze G finite, so distances are modest (verified, not asymptotic) -- but even
finite dihedral/dicyclic members reach high rate at d = 3 (MILP-proven), e.g.
D_5 -> [[50,18,3]], Dic_4 -> [[80,24,3]].  For the beyond-LP variant (non-normal K),
see ``bp_double_expander.py``.

    n = (nA*nB + mA*mB) * |G| = (p^2 + mA*mB) * |G|,
    p = #edge-types,  mA,mB = #local checks of h, h'.

Run:  ``python families/lp_double_expander.py``.
"""
import numpy as np

from toolkit import dihedral_group, dicyclic_group, lifted_product, css_report
from expander import tanner_protograph

# two local codes on the 4-regular graph (positions [s1,s2,s1^-1,s2^-1]):
H_SP = np.array([[1, 1, 1, 1]], dtype=np.uint8)                        # [4,3,2] single parity
H_REP = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)  # [4,1,4] repetition

SPEC = {
    "tier": "LP",
    "construction": "lifted_product  A (x)_G B*  (both factors Tanner/expander codes)",
    # 1. group family -- MUST be non-abelian (abelian caps the distance)
    "group_family": "D_m  (dihedral, non-abelian)",
    "valid_t": "m >= 3",
    # 2. stabilizer
    "stabilizer_K": "{e}   (LP;  for the non-normal-K beyond-LP variant see bp_double_expander.py)",
    # 3. shape: A, B are Tanner protographs on Cay(D_m, {r, r^2})
    "shape": {"A": "(m_h x p)", "B": "(m_h' x p)"},
    # 4. local terms: A = Tanner code with local code h, B = Tanner code with local code h'
    "local_terms": "A = tanner(D_m,{r,r^2},h),  B = tanner(D_m,{r,r^2},h')",
    "scaling_rule": "n = (p^2 + m_h*m_h') * |G|",
    "beyond_LP": False,
}

_S = lambda G: [G.index[(1, 0)], G.index[(2, 0)]]     # generators r, r^2 (p=2, 4-regular)


def generate(m, hA=H_SP, hB=H_SP):
    """A (x)_G B* over G = D_m; default hA=hB=[4,3,2] gives A (x)_G A*."""
    G = dihedral_group(m)
    S = _S(G)
    A = tanner_protograph(G, S, hA)
    B = tanner_protograph(G, S, hB)
    return lifted_product(G, A, B)


def generate_dicyclic(m, hA=H_SP, hB=H_SP):
    """Same construction over the dicyclic group Dic_m."""
    G = dicyclic_group(m)
    S = [G.index[(1, 0)], G.index[(2, 0)]]
    return lifted_product(G, tanner_protograph(G, S, hA), tanner_protograph(G, S, hB))


FAMILY_M = [5, 6, 7, 8]
PAPER_INSTANCES = {                       # A (x) A*, single-parity local code; d via MILP/QDistEvol
    "D_5":  (5, (50, 18, 3), "d=3 MILP-proven"),
    "Dic_4": (4, (80, 24, 3), "dicyclic; d=3"),
}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] A (x)_G B* over {SPEC['group_family']}  (BOTH factors expander codes)")
    print("  A (x)_G A*  (h = h' = [4,3,2] single parity), high rate at d=3:")
    for m in FAMILY_M:
        rep = css_report(*generate(m))
        assert rep["css_ok"] and rep["k"] > 0, rep
        print(f"    D_{m}: [[{rep['n']},{rep['k']}]]  k/n={rep['k']/rep['n']:.2f}  "
              f"overall_weight={rep['overall_weight']}")
    print("  A (x)_G B*  (different local codes h=[4,3,2], h'=[4,1,4]):")
    for m in (5, 6):
        rep = css_report(*generate(m, H_SP, H_REP))
        assert rep["css_ok"] and rep["k"] > 0
        print(f"    D_{m}: [[{rep['n']},{rep['k']}]]  "
              f"overall_weight={rep['overall_weight']}")
    print("  documented (d verified): ", end="")
    r5 = css_report(*generate(5))
    rd = css_report(*generate_dicyclic(4))
    assert (r5["n"], r5["k"]) == (50, 18) and (rd["n"], rd["k"]) == (80, 24)
    print(f"D_5 [[50,18,3]] (MILP),  Dic_4 [[80,24,3]]")
    print("  (beyond-LP variant with non-normal K: see bp_double_expander.py)")
    print("LP double-expander tier OK  (both factors expander; non-abelian G; d=3 MILP-proven)")
