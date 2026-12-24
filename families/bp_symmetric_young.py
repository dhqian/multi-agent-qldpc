"""BP tier — beyond-LP balanced product over the symmetric group S_N.

The flagship beyond-LP example: a Young/parabolic subgroup

    H = S_N,   K = S_a x S_{N-a}   (a = floor(N/2)),   NON-normal for 0 < a < N, N >= 3.

Here H/K is the set of a-element subsets of {0..N-1}, and the double cosets
K\\H/K are classified by the intersection size of two a-subsets, giving
|K\\H/K| = min(a, N-a) + 1 double cosets. Local terms are chosen from these
double-coset representatives (e.g. the identity and a block-crossing transposition).

    n = (nA*nB + mA*mB) * |K\\H/K|.

This is *not* a lifted product (K is non-normal, S_N is non-abelian). It scales by
N, the group parameter -- again a fixed-shape family in the SCE style, but strictly
beyond LP.

Run:  ``python families/bp_symmetric_young.py``  (S_6+ works but is slow; |S_N| = N!).
"""
from toolkit import (symmetric_group, subgroup, double_cosets, degenerates_to_LP,
                     balanced_product, css_report)

SPEC = {
    "tier": "BP",
    "construction": "coset_orbit_balanced_product",
    # 1. group family
    "group_family": "S_N  (symmetric group, non-abelian)",
    "valid_t": "N >= 4  (a = N//2)",
    # 2. stabilizer  <-- the beyond-LP knob
    "stabilizer_K": "S_a x S_{N-a}  (Young subgroup, a = N//2; NON-normal)",
    # 3. protograph shape
    "shape": {"A": [2, 2], "B": [2, 2]},
    # 4. local terms: double-coset reps of K\\H/K (intersection-size classes)
    "local_terms": "F_2 sums of double-coset reps dc[0]=e, dc[1], dc[2] (see generate)",
    "scaling_rule": "n = (nA*nB + mA*mB) * (min(a,N-a)+1) = 8 * |K\\H/K|",
    "beyond_LP": True,
}


def _group_and_K(N):
    """S_N with the Young subgroup K = S_a x S_{N-a}, a = N//2."""
    G = symmetric_group(N)
    a = N // 2
    gens = []
    for i in list(range(a - 1)) + list(range(a, N - 1)):   # adjacent swaps within each block
        p = list(range(N))
        p[i], p[i + 1] = p[i + 1], p[i]
        gens.append(G.index[tuple(p)])
    return G, subgroup(G, gens)


def generate(N):
    """Beyond-LP symmetric family member N."""
    G, K = _group_and_K(N)
    dc = double_cosets(G, K)                 # dc[0] = identity
    d0, d1 = dc[0], dc[1]
    d2 = dc[2] if len(dc) > 2 else dc[1]
    A = [[[d0, d1], [d0, d1]],
         [[d0, d1], [d0, d1]]]
    B = [[[d0, d2], [d0, d2]],
         [[d1], [d0, d2]]]
    return balanced_product(G, K, A, B)


FAMILY_T = [4, 5]        # S_6+ works but |S_N|=N! makes it slow; keep the self-check quick
PAPER_INSTANCES = {}     # constructed here (paper has no BP examples)


if __name__ == "__main__":
    G0, K0 = _group_and_K(4)
    dc0 = double_cosets(G0, K0)
    print(f"[{SPEC['tier']}] {SPEC['group_family']}  K={SPEC['stabilizer_K']}  "
          f"shape={SPEC['shape']}")
    print(f"  S_4, K=S_2xS_2: double-coset reps (perms) = {[G0.elements[r] for r in dc0]}")
    print(f"  degenerates_to_LP? {degenerates_to_LP(G0, K0)}   (False => genuine beyond-LP)")
    assert not degenerates_to_LP(G0, K0)
    for N in FAMILY_T:
        G, K = _group_and_K(N)
        D = len(double_cosets(G, K))
        rep = css_report(*generate(N))
        assert rep["css_ok"], f"CSS failed at N={N}"
        assert rep["k"] > 0, f"k=0 at N={N}"
        print(f"  N={N}: [[{rep['n']},{rep['k']}]]  D=|K\\H/K|={D}  "
              f"overall_weight={rep['overall_weight']}")
    print("BP symmetric tier OK  (beyond-LP: non-normal Young stabilizer)")
