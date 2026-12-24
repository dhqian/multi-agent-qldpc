"""Consistency tests of construction.assemble against verified reference implementations.

Targets:
  1. K = {e}: agrees with the lifted product (identical code parameters on abelian groups);
  2. single_K: agrees with families.toolkit.balanced_product (same mathematics, different
     orbit numbering, so code parameters and weight profiles are compared, not the matrices
     entry by entry);
  3. per_row_col mode: an explicit Z_4 example plus the CSS condition;
  4. fast orbit labelling == number of orbits from a brute-force union-find.
"""
import numpy as np
import pytest

from bp_search.construction import (
    assemble, inspect, matrix_report,
    double_coset_space, left_coset_space, is_subgroup, is_normal_subgroup,
)
from families.toolkit import (
    abelian_group, dihedral_group, dicyclic_group, cyclic_group,
    subgroup, balanced_product, lifted_product, double_cosets, css_report,
)


def profile(Hx, Hz):
    """Sorted weight profile: a comparison fingerprint invariant under row/column permutations."""
    return (
        Hx.shape, Hz.shape,
        sorted(Hx.sum(axis=1).tolist()), sorted(Hx.sum(axis=0).tolist()),
        sorted(Hz.sum(axis=1).tolist()), sorted(Hz.sum(axis=0).tolist()),
    )


# --------------------------------------------------------------------------- #
# 1. K={e} reduces to the lifted product                                       #
# --------------------------------------------------------------------------- #
def test_trivial_K_equals_lifted_product_abelian():
    G = abelian_group([3, 4])
    g = lambda i, j: G.index[(i % 3, j % 4)]
    A = [[[g(0, 0)], [g(1, 1)], [g(2, 0)]],
         [[g(1, 0)], [g(0, 1)], [g(2, 2)]]]
    B = [[[g(0, 0)], [g(1, 0)], [g(0, 3)]],
         [[g(2, 0)], [g(0, 2)], [g(1, 1)]]]
    stab = {"mode": "single_K", "K": [G.e]}
    Hx, Hz = assemble(G, stab, A, B)
    lx, lz = lifted_product(G, A, B)
    ours, ref = css_report(Hx, Hz), css_report(lx, lz)
    assert ours["css_ok"] and ref["css_ok"]
    assert (ours["n"], ours["k"]) == (ref["n"], ref["k"])
    assert (
        ours["row_wt_max"],
        ours["col_wt_max"],
        ours["overall_weight"],
    ) == (
        ref["row_wt_max"],
        ref["col_wt_max"],
        ref["overall_weight"],
    )


def test_trivial_K_nonabelian_matches_toolkit_bp():
    G = dihedral_group(4)
    A = [[[G.index[(1, 0)]], [G.index[(0, 1)]]],
         [[G.index[(2, 0)]], [G.index[(0, 0)]]]]
    B = [[[G.index[(0, 0)]], [G.index[(1, 1)]]],
         [[G.index[(3, 0)]], [G.index[(1, 0)]]]]
    stab = {"mode": "single_K", "K": [G.e]}
    Hx, Hz = assemble(G, stab, A, B)
    rx, rz = balanced_product(G, [G.e], A, B)
    assert profile(Hx, Hz) == profile(rx, rz)
    assert css_report(Hx, Hz)["k"] == css_report(rx, rz)["k"]


# --------------------------------------------------------------------------- #
# 2. Non-normal single_K: the main beyond-LP case                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("m", [5, 6, 7])
def test_single_K_dihedral_reflection_matches_toolkit(m):
    G = dihedral_group(m)
    K = subgroup(G, [G.index[(0, 1)]])          # {e, f}, not normal for m >= 3
    r = lambda a: G.index[(a % m, 0)]
    A = [[[r(0), r(1)], [r(0), r(2)], [r(0), r(3)]],
         [[r(0), r(3)], [r(0), r(2)], [r(0), r(2)]]]
    B = [[[r(2), r(3)], [r(1), r(2)], [r(1), r(3)]],
         [[r(1), r(2)], [r(2), r(3)], [r(1), r(3)]]]
    stab = {"mode": "single_K", "K": K}
    Hx, Hz = assemble(G, stab, A, B)
    rx, rz = balanced_product(G, K, A, B)
    assert profile(Hx, Hz) == profile(rx, rz)
    assert css_report(Hx, Hz)["k"] == css_report(rx, rz)["k"]
    # n = (nA*nB + mA*mB) * D
    D = len(double_cosets(G, K))
    assert Hx.shape[1] == (9 + 4) * D


def test_single_K_dicyclic_nonnormal():
    G = dicyclic_group(4)                       # |G| = 16
    K = subgroup(G, [G.index[(0, 1)]])          # <s>, order 4
    assert is_subgroup(G, K) and not is_normal_subgroup(G, K)
    r = lambda a: G.index[(a % 8, 0)]
    A = [[[r(0)], [r(1)]], [[r(2)], [r(0)]]]
    B = [[[r(0)], [r(3)]], [[r(1)], [r(0)]]]
    stab = {"mode": "single_K", "K": K}
    Hx, Hz = assemble(G, stab, A, B)
    rx, rz = balanced_product(G, K, A, B)
    assert profile(Hx, Hz) == profile(rx, rz)


# --------------------------------------------------------------------------- #
# 3. per_row_col: the Z_{2L} example                                           #
# --------------------------------------------------------------------------- #
def test_per_row_col_notes_section5_example():
    """H = Z_4, K_A_row = {0,2}, all other stabilizer subgroups trivial; A local term {0},
    B local term {0,1}. Predicted: |Q1| = 4, |Q2| = 2, |X| = 2, |Z| = 4 -> n = 6."""
    L = 2
    G = cyclic_group(2 * L)
    K = [0, L]
    triv = [G.e]
    stab = {"mode": "per_row_col",
            "K_A_row": [K], "K_A_col": [triv],
            "K_B_row": [triv], "K_B_col": [triv]}
    A = [[[0]]]
    B = [[[0, 1]]]
    Hx, Hz = assemble(G, stab, A, B)
    rep = matrix_report(Hx, Hz)
    assert rep["css_ok"]
    assert rep["n"] == 6
    assert Hx.shape[0] == 2 and Hz.shape[0] == 4
    info = inspect(G, stab, A, B)
    assert info["n"] == 6 and info["n_x_checks"] == 2 and info["n_z_checks"] == 4
    assert info["degenerate_LP"]                # abelian groups always degenerate to LP


def test_per_row_col_mixed_dihedral():
    """Mixed stabilizer subgroups (one non-trivial non-normal, the rest trivial) on a
    non-abelian group still give a valid CSS code."""
    G = dihedral_group(6)
    Kf = subgroup(G, [G.index[(0, 1)]])
    triv = [G.e]
    r = lambda a: G.index[(a % 6, 0)]
    stab = {"mode": "per_row_col",
            "K_A_row": [Kf, triv], "K_A_col": [triv, triv],
            "K_B_row": [triv], "K_B_col": [Kf, triv]}
    A = [[[r(0)], [r(1)]], [[r(2)], [r(0), r(3)]]]
    B = [[[r(0), r(2)], [r(1)]]]
    Hx, Hz = assemble(G, stab, A, B)
    rep = matrix_report(Hx, Hz)
    assert rep["css_ok"]
    info = inspect(G, stab, A, B)
    assert info["n"] == rep["n"]
    assert not info["degenerate_LP"]


# --------------------------------------------------------------------------- #
# 4. Orbit labelling == brute-force union-find                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("build_G,K_gens", [
    (lambda: dihedral_group(5), [(0, 1)]),
    (lambda: dicyclic_group(3), [(0, 1)]),
    (lambda: abelian_group([2, 6]), [(1, 0)]),
])
def test_pair_orbits_match_bruteforce(build_G, K_gens):
    G = build_G()
    K1 = subgroup(G, [G.index[g] for g in K_gens])
    K2 = [G.e]
    cs1, cs2 = left_coset_space(G, K1), left_coset_space(G, K2)
    dc = double_coset_space(G, K1, K2)

    # Brute force: close the pairs of left cosets under the diagonal action
    import itertools
    pairs = list(itertools.product(range(cs1.size), range(cs2.size)))
    idx = {p: i for i, p in enumerate(pairs)}
    parent = list(range(len(pairs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (c1, c2), i in idx.items():
        for h in range(G.q):
            j = idx[(int(cs1.coset_id[G.mult_table[h, cs1.reps[c1]]]),
                     int(cs2.coset_id[G.mult_table[h, cs2.reps[c2]]]))]
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    n_orbits = len({find(i) for i in range(len(pairs))})
    assert n_orbits == dc.size

    # and the pairwise invariant agrees: same orbit <=> same double coset
    inv = G.inv
    for (c1, c2), i in idx.items():
        d = int(dc.dc_id[G.mult_table[int(inv[cs1.reps[c1]]), cs2.reps[c2]]])
        for (d1, d2), j in idx.items():
            if find(i) == find(j):
                d_j = int(dc.dc_id[G.mult_table[int(inv[cs1.reps[d1]]), cs2.reps[d2]]])
                assert d == d_j


# --------------------------------------------------------------------------- #
# 5. inspect: canonicalization and degeneracy criteria                         #
# --------------------------------------------------------------------------- #
def test_inspect_canonicalization_cancels_duplicates():
    G = dihedral_group(6)
    K = subgroup(G, [G.index[(0, 1)]])
    r = lambda a: G.index[(a % 6, 0)]
    # r(1) and f*r(1)*f = r(-1), ...: two representatives of the same double coset should
    # cancel/merge over F_2
    dc = double_coset_space(G, K, K)
    d1 = int(dc.dc_id[r(1)])
    twin = next(g for g in range(G.q) if int(dc.dc_id[g]) == d1 and g != r(1))
    A = [[[r(1), twin]]]                        # same double coset twice -> cancels to empty
    B = [[[r(0)]]]
    stab = {"mode": "single_K", "K": K}
    info = inspect(G, stab, A, B)
    assert info["local_terms_changed"]
    assert info["local_terms_canonical"]["A"][0][0] == []


def test_inspect_degeneracy_flags():
    G = dihedral_group(6)
    rot = subgroup(G, [G.index[(1, 0)]])        # rotation subgroup <r>, index 2 -> normal
    stab = {"mode": "single_K", "K": rot}
    A = [[[G.e]]]
    B = [[[G.e]]]
    info = inspect(G, stab, A, B)
    assert info["normal_flags"]["K"] is True
    assert info["degenerate_LP"]

    Kf = subgroup(G, [G.index[(0, 1)]])
    info2 = inspect(G, {"mode": "single_K", "K": Kf}, A, B)
    assert info2["normal_flags"]["K"] is False
    assert not info2["degenerate_LP"]
