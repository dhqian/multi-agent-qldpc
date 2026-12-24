"""Unified credible score and champion selection used by the search.

QDistEvol returns an upper bound on the distance. For every non-exact row,
regardless of search budget or provenance, the distance term is scored as
``min(d_probe, credible_ratio * sqrt(n))``. A larger budget helps by tightening the
upper bound, not by loosening the credibility threshold.

``d_cap > 0`` (config.score_d_cap) adds an absolute cap for all rows, exact ones
included: the distance term becomes ``min(d, d_cap)``, so distance beyond d_cap
earns nothing. 0 = no absolute cap.
"""
from __future__ import annotations

import math


def raw_score(row: dict) -> float:
    """Return the raw score of a row; falls back to S_score for old rows without S_raw."""
    value = row.get("S_raw")
    return float(value) if value is not None else float(row.get("S_score") or 0.0)


def score_distance_cap(row: dict, credible_ratio: float,
                       d_cap: float = 0.0) -> float | None:
    """Cap on the row's distance term; None = uncapped.

    Non-exact rows: ``credible_ratio·sqrt(n)`` (disabled when ratio <= 0); with
    ``d_cap > 0`` every row (exact included) additionally takes ``min(·, d_cap)``.
    Very old rows lacking d or n are not capped.
    """
    d, n = row.get("d_probe"), row.get("n")
    if not d or not n:
        return None
    cap = None
    if (row.get("d_source") != "exact_proven"
            and credible_ratio and credible_ratio > 0):
        cap = float(credible_ratio) * math.sqrt(float(n))
    if d_cap and d_cap > 0:
        cap = float(d_cap) if cap is None else min(cap, float(d_cap))
    return cap


def credible_score(row: dict, credible_ratio: float, d_cap: float = 0.0) -> float:
    """Return the credible score after the unified cap.

    ``credible_ratio <= 0`` is used by internal paths that explicitly disable the
    credibility cap (cheap backend, probes). Very old rows lacking d or n keep their
    raw score, so that resume does not zero them out.

    With ``d_cap > 0`` many rows sit exactly on the cap: ``S_raw·(cap/d)²`` and the
    ``S_raw`` of a row with d = cap differ only by last-digit floating-point noise,
    which would otherwise decide strict ``>`` comparisons (parent/child credit, elite
    replacement, champion tie rules). Scores are therefore rounded to 9 decimals;
    with d_cap = 0 the value is returned unrounded.
    """
    score = _credible_score(row, credible_ratio, d_cap)
    return round(score, 9) if d_cap and d_cap > 0 else score


def _credible_score(row: dict, credible_ratio: float, d_cap: float) -> float:
    score = raw_score(row)
    if score <= 0:
        return score
    cap = score_distance_cap(row, credible_ratio, d_cap)
    if cap is None:
        return score
    distance = float(row["d_probe"])
    if distance <= cap:
        return score
    return score * (cap / distance) ** 2


def choose_credible_champion(per_t: list[dict], credible_ratio: float,
                             d_cap: float = 0.0) -> dict | None:
    """Choose the credible champion among the fully scored representatives.

    Primary key is the credible score; ties prefer exact distances, then higher k/n,
    then smaller n, and finally smaller t for determinism. The raw S stays in the row
    for auditing.
    """
    scored = [row for row in per_t if row.get("scored")]
    if not scored:
        return None

    def key(row: dict) -> tuple:
        n = int(row.get("n") or 0)
        rate = row.get("k_over_n")
        if rate is None and n > 0:
            rate = float(row.get("k") or 0) / n
        return (
            credible_score(row, credible_ratio, d_cap),
            row.get("d_source") == "exact_proven",
            float(rate or 0.0),
            -n,
            -int(row.get("t") or 0),
        )

    return max(scored, key=key)


def weight_fields_of_row(row: dict) -> dict[str, int]:
    """Return unambiguous row/total-column/overall weights.

    New evaluations always persist ``overall_weight``. Historical rows may lack it;
    ``structural.row_wt`` and ``structural.col_deg`` were already computed from the
    stacked ``[Hx; Hz]`` matrix and therefore permit an exact, non-ambiguous recovery.
    The retired ``stab_weight`` and historical ``col_wt_max`` are deliberately not
    fallbacks because they used the wrong convention.
    """
    if (row.get("overall_weight") is not None
            and row.get("row_wt_max") is not None
            and row.get("col_wt_max") is not None):
        row_w = int(row["row_wt_max"])
        col_w = int(row["col_wt_max"])
        return {
            "row_wt_max": row_w,
            "col_wt_max": col_w,
            "overall_weight": max(row_w, col_w),
        }
    structural = row.get("structural") or {}
    row_range = structural.get("row_wt")
    col_range = structural.get("col_deg")
    if (isinstance(row_range, (list, tuple)) and len(row_range) >= 2
            and isinstance(col_range, (list, tuple)) and len(col_range) >= 2
            and row_range[1] is not None and col_range[1] is not None):
        row_w = int(row_range[1])
        col_w = int(col_range[1])
        return {
            "row_wt_max": row_w,
            "col_wt_max": col_w,
            "overall_weight": max(row_w, col_w),
        }
    return {}


def overall_weight_of_row(row: dict) -> int | None:
    """Return the unique overall weight, or None when an old row cannot be recovered."""
    return weight_fields_of_row(row).get("overall_weight")


# "Verifiable distance" threshold for weight_class_objective: for codes with d_probe
# (QDistEvol upper bound) below this value an exact distance proof remains feasible
# (d=16 can be proven, d≈24 cannot). Used only in prompts and record tables, never in
# scoring.
VERIFIABLE_D_BELOW = 20


_WORKER_ROW_KEYS = (
    "t", "n", "k", "k_over_n", "d_probe", "d_source",
    "d_probe_pre_escalation", "coset_count_D", "structural",
)


def credible_row_summary(row: dict, credible_ratio: float,
                         d_cap: float = 0.0) -> dict:
    """Build a worker-facing row summary containing only credible decision information.

    ``d_used_for_score`` is merely the truncated value used in scoring, neither a
    distance proof nor a lower bound. Raw ``S_raw/S_score`` and the legacy ``G_gain``
    are never shown to the worker.
    """
    out = {key: row.get(key) for key in _WORKER_ROW_KEYS
           if row.get(key) is not None}
    out.update(weight_fields_of_row(row))
    d = row.get("d_probe")
    cap = score_distance_cap(row, credible_ratio, d_cap)
    d_used = float(d) if d is not None else None
    capped = False
    if cap is not None:
        capped = float(d) > cap
        d_used = min(float(d), cap)

    out.update({
        "d_score_cap": None if cap is None else round(cap, 6),
        "d_used_for_score": (None if d_used is None else round(d_used, 6)),
        "capped": bool(capped),
        "credible_S": round(credible_score(row, credible_ratio, d_cap), 6),
    })
    return out


def credible_family_summary(per_t: list[dict], credible_ratio: float,
                            d_cap: float = 0.0) -> dict:
    """Build the worker-facing credible summary of a family/node under the current configuration."""
    champion = choose_credible_champion(per_t, credible_ratio, d_cap)
    out = {
        "score_metric": "credible_F",
        "credible_ratio": float(credible_ratio),
    }
    if d_cap and d_cap > 0:
        out["score_d_cap"] = float(d_cap)
    out.update({
        "credible_F": (0.0 if champion is None
                       else round(credible_score(champion, credible_ratio, d_cap), 6)),
        "champion_t": None if champion is None else champion.get("t"),
        "champion": (None if champion is None
                     else credible_row_summary(champion, credible_ratio, d_cap)),
    })
    return out
