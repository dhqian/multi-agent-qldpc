"""Equivalence and large-group smoke tests for the lazy group backend
(bp_search.group.LazyGroup).

Safety net: construction.py accesses groups through a method interface shared by the
table-based and the lazy backend instead of a q x q multiplication table; its output must
be bit-for-bit identical with both backends. The lazy backend must also build groups with
q > 2000 (the cap of the table-based backend) without a q x q table and without running
out of memory.

All recipes use the free-code convention (groups built with families.toolkit, elements
chosen through G.index). Element indices agree between the two backends (guaranteed by
T.elements == L.elements in test_group_interface_parity), so the same (stab, A, B)
indices serve both backends.
"""
import numpy as np
import pytest

from qec_score.gf2 import css_check_commute
from qec_score.lifted_product import (Group, abelian_group, cyclic_group,
                                      dicyclic_group, dihedral_group)
from families.toolkit import psl2, semidirect_product_v4, subgroup, symmetric_group

from bp_search import construction as C
from bp_search.group import LazyGroup


# --------------------------------------------------------------------------- #
# 1. Interface parity: LazyGroup and the table-based Group agree on every field
#    (including the closed-form inv_fn of each family and the abelian flag)
# --------------------------------------------------------------------------- #
_FAMILY_CASES = [
    lambda cls: cyclic_group(8, cls=cls),
    lambda cls: abelian_group([3, 5], cls=cls),
    lambda cls: dihedral_group(7, cls=cls),
    lambda cls: dihedral_group(2, cls=cls),        # abelian edge case
    lambda cls: dicyclic_group(5, cls=cls),
    lambda cls: dicyclic_group(1, cls=cls),        # abelian edge case (Z4)
    lambda cls: symmetric_group(4, cls=cls),
    lambda cls: semidirect_product_v4(6, cls=cls),
    lambda cls: psl2(7, cls=cls),
]


@pytest.mark.parametrize("build", _FAMILY_CASES)
def test_group_interface_parity(build):
    T, L = build(Group), build(LazyGroup)
    assert T.elements == L.elements and T.q == L.q
    assert T.e == L.e
    assert np.array_equal(T.inv, L.inv)            # checks the closed-form inv_fn
    assert T.abelian == L.abelian                  # table version computed from the table = ground truth
    # Full multiplication table, entry by entry
    for a in range(T.q):
        assert np.array_equal(L.mul_row(a, np.arange(T.q)), T.mult_table[a])
    assert not hasattr(L, "mult_table")            # lazy version builds no q x q table


# --------------------------------------------------------------------------- #
# 2. Construction equivalence: assemble/inspect of the same (stab, A, B) agree    #
#    bit for bit between the two backends                                         #
# --------------------------------------------------------------------------- #
def _mk_abelian(cls, t=5):
    G = abelian_group([3, t], cls=cls)
    def el(a, b):
        return G.index[(a % 3, b % t)]
    stab = {"mode": "single_K", "K": subgroup(G, [])}           # {e}
    A = [[[el(0, 0)], [el(1, 1)], [el(2, 0)]],
         [[el(1, 0)], [el(0, 1)], [el(2, 2)]]]
    B = [[[el(0, 0)], [el(1, 0)], [el(0, 3)]],
         [[el(2, 0)], [el(0, 2)], [el(1, 1)]]]
    return G, stab, A, B


def _mk_dihedral(cls, t=6):
    G = dihedral_group(t, cls=cls)
    def el(rot, flip):
        return G.index[(rot % t, flip % 2)]
    stab = {"mode": "single_K", "K": subgroup(G, [el(0, 1)])}   # <f> = {e, f}
    A = [[[el(0, 0)], [el(1, 0)], [el(3, 0)]],
         [[el(2, 0)], [el(0, 0)], [el(1, 0)]]]
    B = [[[el(0, 0)], [el(2, 0)], [el(5, 0)]],
         [[el(1, 0)], [el(4, 0)], [el(0, 0)]]]
    return G, stab, A, B


def _mk_dicyclic(cls, t=5):
    G = dicyclic_group(t, cls=cls)
    def el(a, b):
        return G.index[(a % (2 * t), b % 2)]
    stab = {"mode": "single_K", "K": subgroup(G, [])}           # {e}
    A = [[[el(1, 0)], [el(0, 1)], [el(2, 0)]],
         [[el(0, 0)], [el(3, 0)], [el(1, 1)]]]
    B = [[[el(0, 0)], [el(2, 0)], [el(1, 1)]],
         [[el(1, 0)], [el(0, 1)], [el(0, 0)]]]
    return G, stab, A, B


@pytest.mark.parametrize("mk,ts", [(_mk_abelian, (5, 7, 10)),
                                   (_mk_dihedral, (4, 6, 9)),
                                   (_mk_dicyclic, (3, 5, 8))])
def test_assemble_inspect_equivalence(mk, ts):
    for t in ts:
        Gl, stab_l, A_l, B_l = mk(LazyGroup, t)
        Gt, stab_t, A_t, B_t = mk(Group, t)
        # Element indices agree between backends, so (stab, A, B) is identical
        assert stab_l == stab_t and A_l == A_t and B_l == B_t

        Hx_l, Hz_l = C.assemble(Gl, stab_l, A_l, B_l)
        Hx_t, Hz_t = C.assemble(Gt, stab_t, A_t, B_t)
        assert np.array_equal(Hx_l, Hx_t), f"{mk.__name__} t={t}: Hx mismatch"
        assert np.array_equal(Hz_l, Hz_t), f"{mk.__name__} t={t}: Hz mismatch"

        il = C.inspect(Gl, stab_l, A_l, B_l)
        it = C.inspect(Gt, stab_t, A_t, B_t)
        for k in ("n", "coset_count_D", "normal_flags", "degenerate_LP",
                  "abelian", "local_terms_canonical", "stab_sizes"):
            assert il[k] == it[k], f"{mk.__name__} t={t}: inspect[{k}] mismatch"


# --------------------------------------------------------------------------- #
# 3. Large-group smoke test: q > 2000; the lazy backend builds the group and runs #
#    assemble without a table and without running out of memory                   #
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_large_groups_no_table():
    G = dihedral_group(6000, cls=LazyGroup)        # q = 12000 >> 2000
    assert G.q == 12000 and not hasattr(G, "mult_table")
    assert G.mul(G.e, 123) == 123
    for a in (1, 100, 6000, 11999):
        assert G.mul(a, int(G.inv[a])) == G.e      # a·a^-1 = e
    P = psl2(17, cls=LazyGroup)                     # q = 2448 > 2000
    assert P.q == 2448 and not hasattr(P, "mult_table")
    assert P.mul(P.e, 200) == 200


@pytest.mark.slow
def test_assemble_above_old_cap():
    # Dihedral group with m = t, K = <f>, 2x3 shape; t = 1100 -> q = 2200 > 2000
    G, stab, A, B = _mk_dihedral(LazyGroup, 1100)
    assert G.q == 2200 and not hasattr(G, "mult_table")
    Hx, Hz = C.assemble(G, stab, A, B)
    assert css_check_commute(Hx, Hz)               # construction still yields a CSS code
    assert Hx.shape[1] == Hz.shape[1] > 2200        # block length grows with the group
