"""Lazy group backend: no q×q multiplication table; products are computed on demand.

Motivation (see the module docstring of construction.py): the BP search constructor only
needs the query "which element is a·b". Storing it as a q×q Cayley table costs O(q²) memory,
which runs out of memory for large groups and forces a `group_order_cap`. `LazyGroup`
computes products on the fly, reducing memory to **O(q·deg)** (element list + index
dictionary + inverse array) and removing that quadratic memory wall.

**Used only by `construction.assemble` (the free-form build(t) code of seeds/workers), never
on the scoring path.** Scoring uses the table-based `Group` (`qec_score.lifted_product`),
which builds regular-representation matrices.

The interface is a subset of the table-based `Group` methods, so the two are
interchangeable inside construction:
    q, e, index, elements, abelian, inv, mul(a,b), mul_row(a, barr)
The same construction can therefore run on both backends, which is the basis of the
bit-for-bit equivalence tests.

**O(q) inverses**: via the closed-form `inv_fn` (element -> inverse) supplied by the
constructor; without it, an O(q²) scan is used as a fallback (the normal path always
supplies inv_fn).
"""
from __future__ import annotations

import numpy as np


class LazyGroup:
    def __init__(self, elements, mult, abelian=False, inv_fn=None):
        self.elements = list(elements)
        self.q = len(self.elements)
        self.index = {g: i for i, g in enumerate(self.elements)}
        self._mult = mult
        self.abelian = bool(abelian)

        # Identity: a·g0 = g0 implies a = e (cancellation law), so probing one g0 suffices, O(q).
        g0 = self.elements[0]
        self.e = next(i for i, g in enumerate(self.elements)
                      if self._mult(g, g0) == g0)

        # Inverse array: closed-form inv_fn (O(q)) if given; otherwise an O(q²) scan fallback.
        if inv_fn is not None:
            self.inv = np.array([self.index[inv_fn(g)] for g in self.elements],
                                dtype=int)
        else:
            self.inv = self._inv_by_scan()

    # ------------------------------------------------------------------ #
    def mul(self, a: int, b: int) -> int:
        """Index of the element a·b (computed on demand)."""
        return self.index[self._mult(self.elements[a], self.elements[b])]

    def mul_row(self, a: int, barr) -> np.ndarray:
        """Multiply a by every element of barr -> array of indices (vectorised hot path in construction)."""
        ga = self.elements[a]
        idx, mult = self.index, self._mult
        return np.fromiter((idx[mult(ga, self.elements[int(b)])] for b in barr),
                           dtype=int, count=len(barr))

    # ------------------------------------------------------------------ #
    def _inv_by_scan(self) -> np.ndarray:
        e_elem = self.elements[self.e]
        inv = np.full(self.q, -1, dtype=int)
        for a, ga in enumerate(self.elements):
            if inv[a] >= 0:
                continue
            for b, gb in enumerate(self.elements):
                if self._mult(ga, gb) == e_elem:
                    inv[a] = b
                    inv[b] = a          # a·b=e ⟹ b·a=e
                    break
        return inv
