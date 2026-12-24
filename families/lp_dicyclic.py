"""LP tier — lifted product over the NON-ABELIAN dicyclic group Dic_m.

This is the genuinely non-abelian lifted product the SCE paper favours: over a
non-abelian G the left and right regular actions differ, so the code is NOT a
plain quasi-cyclic BB code. It is still an LP (K = {e}); the beyond-LP knob is a
non-normal stabilizer K, see the ``bp_*`` scripts.

    Dic_m = <r, s | r^{2m} = e, s^2 = r^m, s r s^-1 = r^-1>,  |G| = 4m.
    Element r^a s^b  (a in Z_{2m}, b in {0,1}).

Scalable family: Dic_m, shape 3x4, so n = (16 + 9)*4m = 100 m.
Documented members: two Dic_11 elites transcribed from arXiv:2606.24808 §S7.

Run:  ``python families/lp_dicyclic.py``.
"""
from toolkit import dicyclic_group, lifted_product, css_report

SPEC = {
    "tier": "LP",
    "construction": "lifted_product",
    # 1. group family
    "group_family": "Dic_m  (dicyclic, non-abelian)",
    "valid_t": "m >= 3",
    # 2. stabilizer
    "stabilizer_K": "{e}",
    # 3. protograph shape
    "shape": {"A": [3, 4], "B": [3, 4]},
    # 4. local terms: singleton group elements r^a s^b
    "local_terms": "one element r^a s^b per cell (see generate)",
    "scaling_rule": "n = (nA*nB + mA*mB) * |G| = (16 + 9) * 4m = 100 m",
    "beyond_LP": False,
}


def generate(m):
    """Scalable non-abelian family: G = Dic_m, 3x4 protographs."""
    G = dicyclic_group(m)
    rs = lambda a, b: G.index[(a % (2 * m), b)]        # element r^a s^b
    A = [[[rs(1, 0)], [rs(0, 1)], [rs(2, 0)], [rs(0, 0)]],
         [[rs(0, 0)], [rs(3, 0)], [rs(1, 1)], [rs(2, 0)]],
         [[rs(4, 0)], [rs(0, 0)], [rs(0, 1)], [rs(1, 0)]]]
    B = [[[rs(0, 0)], [rs(2, 0)], [rs(1, 1)], [rs(3, 0)]],
         [[rs(1, 0)], [rs(0, 1)], [rs(0, 0)], [rs(2, 1)]],
         [[rs(3, 0)], [rs(1, 0)], [rs(2, 0)], [rs(0, 1)]]]
    return lifted_product(G, A, B)


# ---- documented paper elites (arXiv:2606.24808 §S7, both G = Dic_11) -------- #
def r3elite01():
    """R3Elite01: Dic_11, 3x5.  Paper: [[1496, 192, <=16]]."""
    G = dicyclic_group(11)
    rs = lambda a, b: G.index[(a % 22, b)]
    A = [[[rs(14, 1)], [rs(1, 1)], [rs(10, 1)], [rs(19, 0)], [rs(6, 0)]],
         [[rs(5, 1)], [rs(21, 1)], [rs(15, 0)], [rs(9, 0)], [rs(3, 1)]],
         [[rs(18, 1)], [rs(19, 0)], [rs(20, 1)], [rs(21, 1)], [rs(0, 0)]]]
    B = [[[rs(19, 1)], [rs(18, 1)], [rs(9, 0)], [rs(19, 0)], [rs(8, 1)]],
         [[rs(2, 1)], [rs(21, 0)], [rs(3, 1)], [rs(11, 0)], [rs(1, 1)]],
         [[rs(12, 1)], [rs(17, 0)], [rs(18, 0)], [rs(15, 1)], [rs(12, 1)]]]
    return lifted_product(G, A, B)


def r3elite02():
    """R3Elite02: Dic_11, 3x5.  Paper: [[1496, 198, <=14]]."""
    G = dicyclic_group(11)
    rs = lambda a, b: G.index[(a % 22, b)]
    A = [[[rs(16, 0)], [rs(17, 1)], [rs(18, 0)], [rs(0, 1)], [rs(2, 0)]],
         [[rs(17, 1)], [rs(1, 1)], [rs(2, 1)], [rs(4, 1)], [rs(6, 1)]],
         [[rs(18, 0)], [rs(2, 1)], [rs(5, 0)], [rs(8, 1)], [rs(11, 0)]]]
    B = [[[rs(15, 0)], [rs(9, 1)], [rs(1, 0)], [rs(10, 1)], [rs(3, 0)]],
         [[rs(11, 0)], [rs(5, 0)], [rs(15, 0)], [rs(9, 0)], [rs(3, 0)]],
         [[rs(7, 0)], [rs(2, 1)], [rs(13, 0)], [rs(8, 1)], [rs(3, 0)]]]
    return lifted_product(G, A, B)


FAMILY_T = [3, 4, 5, 6, 7]
PAPER_INSTANCES = {
    "R3Elite01": (r3elite01, (1496, 192), "Dic_11, 3x5"),
    "R3Elite02": (r3elite02, (1496, 198), "Dic_11, 3x5"),
}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] scalable {SPEC['group_family']}  shape={SPEC['shape']}  (n=100m)")
    for m in FAMILY_T:
        rep = css_report(*generate(m))
        assert rep["css_ok"], f"CSS failed at m={m}"
        print(f"  m={m:>3}: [[{rep['n']},{rep['k']}]]  "
              f"overall_weight={rep['overall_weight']}")
    print("documented paper elites (arXiv:2606.24808 §S7):")
    for name, (fn, (n_exp, k_exp), note) in PAPER_INSTANCES.items():
        rep = css_report(*fn())
        assert rep["css_ok"] and (rep["n"], rep["k"]) == (n_exp, k_exp), \
            f"{name}: got {rep}, expected {(n_exp, k_exp)}"
        print(f"  {name:>10}: [[{rep['n']},{rep['k']}]]  ({note})  == paper OK")
    print("LP dicyclic tier OK")
