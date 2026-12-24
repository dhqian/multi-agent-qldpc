"""LP tier -- balanced product of an EXPANDER/TANNER code and a repetition code.

This is the Breuckmann-Eberhardt construction (arXiv:2012.09271) frozen at finite
size. There the quantum code is C(X, L) (x)_H C(C_l): a Sipser-Spielman Tanner code
C(X, L) (bits on the edges of an expander graph X, local code L per vertex) balanced-
producted over a cyclic group H with a repetition code C(C_l). With X = Cay(Z_q, S)
the group acts freely, so it is a lifted product LP(A_expander, 1+x) -- but unlike
the SCE families, the "small matrix" is a genuine classical code's parity check
(from ``families/expander.py``), not a tiny algebraic seed.

Here the expander factor is the Tanner code of the 4-regular Cayley graph
Cay(Z_q, {+-1, +-5}) with the [4,1,4] repetition local code; the other factor is the
length-q repetition code 1+x. The paper grows q -> inf for an asymptotically good
family; we freeze q, so distances are whatever the finite graph gives (verified,
not claimed asymptotically). Even so the finite members reach d = 3 (vs d <= 2 for a
single-parity local code).

    n = (nA*nB + mA*mB) * q = (1*2 + 1*3) * q = 5q.

Run:  ``python families/lp_expander.py``.
"""
import numpy as np

from toolkit import cyclic_group, lifted_product, css_report
from expander import tanner_protograph

# [4,1,4] repetition local code, positions [s1, s2, s1^-1, s2^-1]
L_414 = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
S_PLUS = [1, 5]                       # generators; S = {1, 5, q-1, q-5}

SPEC = {
    "tier": "LP",
    "construction": "lifted_product  (= balanced product  expander (x)_H repetition)",
    # 1. group family
    "group_family": "Z_q  (cyclic; acts freely on Cay(Z_q, {+-1,+-5}))",
    "valid_t": "q >= 11, q not in {12} (so {1,5,q-1,q-5} are 4 distinct non-identity elements)",
    # 2. stabilizer
    "stabilizer_K": "{e}",
    # 3. protograph shape: A = 1x1 repetition, B = 3x2 Tanner protograph (L=[4,1,4] on 4-regular graph)
    "shape": {"A": [1, 1], "B": [3, 2]},
    # 4. local terms: A = repetition 1+x; B = Tanner code of Cay(Z_q,{+-1,+-5}) with L=[4,1,4]
    "local_terms": "A=[1+x];  B = tanner_protograph(Z_q, {1,5}, [4,1,4])  (a real classical code)",
    "scaling_rule": "n = (nA*nB + mA*mB)*q = 5q",
    "beyond_LP": False,
}


def generate(q):
    """Balanced product (repetition) (x) (Tanner/expander code) over Z_q."""
    G = cyclic_group(q)
    B = tanner_protograph(G, S_PLUS, L_414)      # expander/Tanner protograph over F_2[Z_q]
    A = [[[G.e, 1]]]                             # repetition code 1 + x
    return lifted_product(G, A, B)


FAMILY_Q = [13, 15, 19, 21]
# distances verified offline with QDistEvol:
PAPER_INSTANCES = {
    "Z_13": (13, (65, 3, 3), "Cay(Z_13,{+-1,+-5}) Tanner x repetition"),
    "Z_21": (21, (105, 3, 3), "same family, larger q"),
}


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] expander (x) repetition over {SPEC['group_family']}  (n=5q)")
    for q in FAMILY_Q:
        rep = css_report(*generate(q))
        assert rep["css_ok"], f"CSS failed at q={q}"
        assert rep["k"] > 0, f"k=0 at q={q}"
        print(f"  q={q:>3}: [[{rep['n']},{rep['k']}]]  "
              f"overall_weight={rep['overall_weight']}")
    for name, (q, (n, k, d), note) in PAPER_INSTANCES.items():
        rep = css_report(*generate(q))
        assert (rep["n"], rep["k"]) == (n, k), f"{name}: {rep} != {(n, k)}"
        print(f"  {name}: [[{rep['n']},{rep['k']},{d}]]  (d via QDistEvol)  {note}")
    print("LP expander tier OK  (finite Tanner/expander protograph; d=3 at finite size)")
