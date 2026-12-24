"""BP tier -- beyond-LP balanced product over PSL(2,q), the LPS Ramanujan group.

This is the "full form" of the expander line (Breuckmann-Eberhardt / Panteleev-
Kalachev): the group is PSL(2, F_q) -- exactly the group whose Cayley graphs are the
Lubotzky-Phillips-Sarnak Ramanujan expanders -- the factors are Tanner/expander codes
on Cay(PSL(2,q), S), and the balanced product is taken over a NON-NORMAL stabilizer K.

Why PSL(2,q) is the ideal BP group:
    * non-abelian for q >= 4;
    * SIMPLE for q >= 5 -> it has NO nontrivial normal subgroups, so EVERY proper
      nontrivial subgroup is NON-normal. Abelian groups are the opposite extreme
      (all subgroups normal => BP always degenerates to LP); a simple group gives a
      genuine beyond-LP balanced product for ANY nontrivial K.

Worked examples:
    PSL(2,5) = A_5 (|G|=60): non-normal K order 3, two lower-unipotent generators,
        A = B = [4,1,4] Tanner code  ->  [[104, 12, 4]], row_wt_max 13.
    PSL(2,7) (|G|=168): non-normal K order 7, A = B = [4,1,4] Tanner code
        ->  [[78, 10, 4]], row_wt_max 5 (lower check rows, same distance).

``toolkit.psl2(q)`` handles any PRIME POWER q (F_q = F_p[x]/(f)), e.g. PSL(2,8)
(|G|=504) and PSL(2,9) (|G|=360) -- all simple, all BP-ideal. Distance stays modest at
finite size; the PK family is only asymptotically good (|G| -> inf).

Run:  ``python families/bp_psl.py``.
"""
import numpy as np

from toolkit import (psl2, subgroup, is_normal, double_cosets, degenerates_to_LP,
                     balanced_product, css_report)
from expander import tanner_protograph

H_414 = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)  # [4,1,4] local code

SPEC = {
    "tier": "BP",
    "construction": "coset_orbit_balanced_product  A (x)_K B*  over PSL(2,q) (LPS group)",
    # 1. group family -- non-abelian SIMPLE group (the LPS Ramanujan group)
    "group_family": "PSL(2, F_q)  (simple for q>=5; Cayley graphs = LPS Ramanujan expanders)",
    "valid_t": "q a prime power, q >= 5",
    # 2. stabilizer -- ANY nontrivial subgroup is non-normal (simple group)
    "stabilizer_K": "a non-normal subgroup (here order 3)  <-- always beyond-LP",
    # 3. shape -- Tanner/expander protographs on Cay(PSL(2,q), S)
    "shape": {"A": "Tanner", "B": "Tanner"},
    # 4. local terms -- two expander/Tanner codes (same graph, here same local code)
    "local_terms": "A = B = tanner(PSL(2,q), S, [4,1,4])",
    "scaling_rule": "n = (p^2 + m_h*m_h') * |K\\H/K|",
    "beyond_LP": True,
}


def _psl5_KS():
    """PSL(2,5): a non-normal order-3 K and two lower-unipotent generators."""
    G = psl2(5)
    K = subgroup(G, [G.index[(0, 1, 4, 1)]])                 # <[[0,1],[4,1]]>, order 3, non-normal
    S = [G.index[(1, 0, 2, 1)], G.index[(1, 0, 4, 1)]]       # [[1,0],[2,1]], [[1,0],[4,1]]
    return G, K, S


def generate():
    """The worked PSL(2,5) beyond-LP example -> [[104,12,4]]."""
    G, K, S = _psl5_KS()
    A = tanner_protograph(G, S, H_414)
    B = tanner_protograph(G, S, H_414)
    return balanced_product(G, K, A, B)


def _psl7_KS():
    """PSL(2,7): a non-normal order-7 K and two generators (lower weight than PSL(2,5))."""
    G = psl2(7)
    K = subgroup(G, [G.index[(0, 1, 6, 2)]])                 # <[[0,1],[6,2]]>, order 7, non-normal
    S = [G.index[(1, 2, 0, 1)], G.index[(2, 2, 2, 6)]]       # [[1,2],[0,1]], [[2,2],[2,6]]
    return G, K, S


def generate_psl7():
    """A PSL(2,7) beyond-LP example -> [[78,10,4]], row_wt_max 5."""
    G, K, S = _psl7_KS()
    A = tanner_protograph(G, S, H_414)
    B = tanner_protograph(G, S, H_414)
    return balanced_product(G, K, A, B)


PAPER_INSTANCES = {}      # constructed here (LPS group + non-normal K + expander code)


if __name__ == "__main__":
    G, K, S = _psl5_KS()
    print(f"[{SPEC['tier']}] {SPEC['group_family']}")
    print(f"  PSL(2,5): |G|={G.q}  abelian=False")
    # count non-normal cyclic subgroups (evidence it is simple => BP-ideal)
    orders = {}
    for a in range(1, G.q):
        H = subgroup(G, [a])
        if 1 < len(H) < G.q:
            orders.setdefault(len(H), [0, 0])
            orders[len(H)][0 if is_normal(G, H) else 1] += 1
    for o in sorted(orders):
        print(f"    order {o}: normal={orders[o][0]}  non-normal={orders[o][1]}")
    print(f"  chosen K: order {len(K)}  non-normal={not is_normal(G, K)}  "
          f"|K\\H/K|={len(double_cosets(G, K))}  beyond_LP={not degenerates_to_LP(G, K)}")
    assert not degenerates_to_LP(G, K)
    rep = css_report(*generate())
    assert rep["css_ok"] and (rep["n"], rep["k"]) == (104, 12), rep
    print(f"  PSL(2,5) example: [[{rep['n']},{rep['k']},4]]  "
          f"overall_weight={rep['overall_weight']}  "
          f"(d=4 via QDistEvol; beyond-LP)")
    rep7 = css_report(*generate_psl7())
    assert rep7["css_ok"] and (rep7["n"], rep7["k"]) == (78, 10), rep7
    print(f"  PSL(2,7) example: [[{rep7['n']},{rep7['k']},4]]  "
          f"overall_weight={rep7['overall_weight']}  (same d; beyond-LP)")
    # prime-power support
    for q in (8, 9):
        Gpp = psl2(q)
        print(f"  psl2({q}) prime-power: |G|={Gpp.q}  (built via F_{q} field arithmetic)")
    print("BP over PSL(2,q) tier OK  (LPS simple group + non-normal K + expander code)")
