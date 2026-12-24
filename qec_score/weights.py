"""Canonical CSS LDPC weight policy shared by every runtime subsystem."""
from __future__ import annotations

import numpy as np


def _max_or_zero(values) -> int:
    values = np.asarray(values)
    return int(values.max()) if values.size else 0


def css_weight_report(Hx, Hz) -> dict[str, int]:
    """Compute the only search-weight definition used by this repository.

    ``row_wt_max``
        Maximum row sum across both check matrices.
    ``col_wt_max``
        Maximum, over physical qubits, of the X-column sum plus the Z-column
        sum on that same qubit.
    ``overall_weight``
        Maximum of those two quantities.

    The explicitly named per-sector fields are diagnostic check-row values,
    never alternative search weights.
    """
    bx = np.asarray(Hx) != 0
    bz = np.asarray(Hz) != 0
    if bx.ndim != 2 or bz.ndim != 2:
        raise ValueError("Hx and Hz must both be two-dimensional")
    if bx.shape[1] != bz.shape[1]:
        raise ValueError("Hx and Hz must have the same number of columns")

    check_row_wt_x = _max_or_zero(bx.sum(axis=1))
    check_row_wt_z = _max_or_zero(bz.sum(axis=1))
    row_wt_max = max(check_row_wt_x, check_row_wt_z)
    col_wt_max = _max_or_zero(bx.sum(axis=0) + bz.sum(axis=0))
    return {
        "check_row_wt_x": check_row_wt_x,
        "check_row_wt_z": check_row_wt_z,
        "row_wt_max": row_wt_max,
        "col_wt_max": col_wt_max,
        "overall_weight": max(row_wt_max, col_wt_max),
    }
