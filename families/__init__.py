"""Example code-family gallery for the BP search framework.

Each module in this package generates a *family* of CSS quantum codes spanning
the hierarchy the project is built around:

    Balanced Product (BP)  ⊃  Lifted Product (LP)  ⊃  Bivariate Bicycle (BB)

and shows how a whole family is pinned down by four axes: a group family H(t),
a stabilizer subgroup K (BP's extra knob over LP), a protograph shape, and the
concrete matrix entries. See ``families/README.md``.

These are illustrative seed examples, kept separate from the tested ``qec_score``
package; they reuse its verified constructors via ``families.toolkit``.
"""
