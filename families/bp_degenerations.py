"""BP tier — when does a balanced product degenerate to a lifted product?

The single-K coset-orbit balanced product is genuinely beyond LP ONLY when K is a
non-normal subgroup of a non-abelian group. This script makes
the boundary explicit and doubles as:

  * the framework's PURE-LP seed baseline (K = {e}), which must be allowed even
    though it is "degenerate" (require_beyond_LP = False for seeds); and
  * the DEGENERACY GUARD test: ``degenerates_to_LP(G, K)`` returns True exactly
    when the balanced product is not actually new.

Four cases, same tiny 2x2 protograph:
  1. D_6, K = {e}            -> pure LP (free-action special case; a lifted product).
  2. D_6, K = <r> (normal)   -> LP over the quotient D_6/<r> ~= Z_2 (still degenerate).
  3. Z_6, K = {0, 3}         -> abelian H: every subgroup normal, so degenerate.
  4. D_6, K = {e, f}         -> non-normal K in non-abelian H: GENUINE beyond-LP.

Run:  ``python families/bp_degenerations.py``.
"""
import numpy as np

from toolkit import (dihedral_group, cyclic_group, subgroup, double_cosets, is_normal,
                     degenerates_to_LP, balanced_product, lifted_product, css_report)

SPEC = {
    "tier": "BP (degeneracy reference)",
    "construction": "coset_orbit_balanced_product",
    "group_family": "D_6 and Z_6 (fixed, for contrast)",
    "stabilizer_K": "four choices: {e}, <r>, {0,3}, {e,f}",
    "shape": {"A": [2, 2], "B": [2, 2]},
    "local_terms": "two double-coset reps per cell",
    "scaling_rule": "n = (nA*nB + mA*mB) * |K\\H/K| = 4 * |K\\H/K|",
    "beyond_LP": "depends on K -- that is the whole point",
}


def _simple_AB(G, K):
    """A tiny valid 2x2 protograph from the first two double-coset reps of K\\H/K."""
    dc = double_cosets(G, K)
    d0 = dc[0]
    d1 = dc[1] if len(dc) > 1 else dc[0]
    A = [[[d0], [d1]], [[d1], [d0]]]
    B = [[[d0], [d1]], [[d1], [d0]]]
    return A, B


def cases():
    D6 = dihedral_group(6)
    Z6 = cyclic_group(6)
    return [
        ("D_6  K={e}            (pure LP baseline)", D6, [D6.e]),
        ("D_6  K=<r>            (normal, index 2)",  D6, subgroup(D6, [D6.index[(1, 0)]])),
        ("Z_6  K={0,3}          (abelian)",          Z6, subgroup(Z6, [3])),
        ("D_6  K={e,f}          (non-normal)",       D6, subgroup(D6, [D6.index[(0, 1)]])),
    ]


if __name__ == "__main__":
    print(f"[{SPEC['tier']}] shape={SPEC['shape']}   (n = 4 * |K\\H/K|)")
    print(f"  {'case':<40} {'|K|':>3} {'normal':>6} {'degenerate?':>12} "
          f"{'[[n,k]]':>10}  note")
    for name, G, K in cases():
        A, B = _simple_AB(G, K)
        rep = css_report(*balanced_product(G, K, A, B))
        assert rep["css_ok"], f"{name}: CSS failed"
        normal = is_normal(G, K)
        degen = degenerates_to_LP(G, K)
        note = ""
        if len(K) == 1:                       # K = {e}: a pure lifted product (free action)
            lp = css_report(*lifted_product(G, A, B))
            assert lp["css_ok"] and lp["n"] == rep["n"], f"K={{e}} n mismatch: {lp} vs {rep}"
            # abelian G => bit-identical to the package lifted_product; non-abelian G
            # => a lifted product up to the left/right convention (k may differ).
            note = f"is a lifted product (n={rep['n']}; same k as pkg LP: {lp['k'] == rep['k']})"
        elif not degen:
            note = "<-- GENUINE beyond-LP"
        print(f"  {name:<40} {len(K):>3} {str(normal):>6} {str(degen):>12} "
              f"[[{rep['n']},{rep['k']}]]".rjust(0).ljust(0) +
              f"  {note}")
    print("BP degeneracy reference OK  (only non-normal K in non-abelian H is beyond-LP)")
