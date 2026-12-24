"""Distance probe via QDistEvol (codeDistance package, REQUIRED).

Returns an UPPER BOUND on the true distance. Its accuracy is set by `genCount`
(see config); QDistEvol is accurate and is the sole distance used for scoring.

A BP-OSD / decoderDist probe is deliberately not used: it systematically
over-estimates the distance and adds nothing to QDistEvol (min(d_BP, d_QDist)
is essentially always d_QDist). For a *proven* exact distance use
`qec_score.exact_distance` (MILP) instead.

CSS: the X- and Z-distance are computed separately and the smaller is kept
(the true code distance is the min of the two).
"""
from __future__ import annotations

import numpy as np

from . import gf2


def _call_codedistance(Hx, Hz, method, params, seed):
    """min over component 'X','Z' of CSScodeDistance(...)['d']."""
    from codedistance.distance import CSScodeDistance

    Hx = np.asarray(gf2.as_gf2(Hx))
    Hz = np.asarray(gf2.as_gf2(Hz))
    ds = []
    for comp in ("Z", "X"):
        res = None
        # tolerate minor call-convention differences across codeDistance versions
        for attempt in (
            lambda: CSScodeDistance(Hx, Hz, method, params, comp, seed),
            lambda: CSScodeDistance(Hx, Hz, method=method, params=params,
                                    component=comp, seed=seed),
            lambda: CSScodeDistance(Hx, Hz, method, params, comp),
        ):
            try:
                res = attempt()
                break
            except TypeError:
                continue
        if res is None:
            raise RuntimeError("CSScodeDistance call signature not recognised")
        d = res["d"] if isinstance(res, dict) else int(res)
        if d is not None:
            ds.append(int(d))
    return min(ds) if ds else None


def codedistance_qdistevol(Hx, Hz, cfg):
    return _call_codedistance(Hx, Hz, "QDistEvol",
                              {"iterCount": cfg.cd_qdistevol_iters,
                               "genCount": cfg.cd_qdistevol_gencount}, cfg.seed)


def distance_probes(Hx, Hz, cfg):
    """Return (d, details). d is the QDistEvol upper-bound distance (min over the
    X- and Z-components). Requires the codeDistance package."""
    try:
        import codedistance  # noqa: F401
        from codedistance.distance import CSScodeDistance  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise ImportError(
            "The codeDistance package is required for the distance probe. "
            "Install it with:  pip install codedistance"
        ) from e

    d = codedistance_qdistevol(Hx, Hz, cfg)
    details = {"method": "QDistEvol",
               "iterCount": cfg.cd_qdistevol_iters,
               "genCount": cfg.cd_qdistevol_gencount}
    return d, details
