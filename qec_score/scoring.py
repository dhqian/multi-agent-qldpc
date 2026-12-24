"""Top-level single-CSS-code score S(C).

S(C) = gamma * (k/n) * d^2, with gamma = 1 here and d = QDistEvol distance.
"""
from __future__ import annotations

from . import gf2, distance
from .config import Config
from .weights import css_weight_report


def score_css_code(Hx, Hz, cfg: Config | None = None, name: str | None = None,
                   verbose: bool = True, archive=None) -> dict:
    """archive: an optional qec_score.novelty.Archive. If None or empty,
    gamma is fixed to 1 (current default). Otherwise gamma is the Tanner-graph
    novelty factor relative to same-block-length archive entries."""
    cfg = cfg or Config()
    Hx = gf2.as_gf2(Hx)
    Hz = gf2.as_gf2(Hz)

    res = {
        "name": name,
        "noise_model": "code-capacity depolarizing (I/X/Y/Z = 1-p,p/3,p/3,p/3)",
        "P": list(cfg.P),
        "N": cfg.N,
        "seed": cfg.seed,
        "gamma": 1.0,
        "decoder_settings": {
            "lib": "ldpc.BpOsdDecoder", "bp_method": cfg.bp_method,
            "schedule": cfg.bp_schedule, "ms_scaling_factor": cfg.ms_scaling_factor,
            "bp_max_iter": cfg.mc_bp_max_iter, "osd_method": cfg.mc_osd_method,
            "osd_order": cfg.mc_osd_order, "bp_prior_per_qubit": "2p/3",
        },
    }

    # ---- Step 0: validity & parameters ------------------------------------ #
    if Hx.shape[1] != Hz.shape[1]:
        res.update(status="invalid", reason="Hx/Hz column mismatch", S=0.0)
        return _finish(res, verbose)
    if not gf2.css_check_commute(Hx, Hz):
        res.update(status="invalid", reason="CSS condition Hx Hz^T != 0", S=0.0)
        return _finish(res, verbose)

    n, k, rx, rz = gf2.css_params(Hx, Hz)
    weights = css_weight_report(Hx, Hz)
    res.update(n=n, k=k, rate=(k / n if n else 0.0),
               rank_x=rx, rank_z=rz,
               **weights)

    if k <= 0:
        res.update(status="k<=0", reason="no logical qubits", S=0.0)
        return _finish(res, verbose)
    if (cfg.max_overall_weight
            and weights["overall_weight"] > cfg.max_overall_weight):
        res.update(status="overall_weight_exceeded",
                   reason=(f"overall weight {weights['overall_weight']} > "
                           f"cap {cfg.max_overall_weight}"),
                   S=0.0)
        return _finish(res, verbose)

    # ---- Step 1: distance probe (QDistEvol, codeDistance) ---------------- #
    d_probe, ddet = distance.distance_probes(Hx, Hz, cfg)
    res.update(d_probe=d_probe, distance_details=ddet)
    if d_probe is None:
        res.update(status="no_distance",
                   reason="no logical operator found within distance-probe budget",
                   S=None)
        return _finish(res, verbose)

    # ---- Step 2: decoding gain disabled ---------------------------------- #
    # Keep G=1 in the result for downstream schema compatibility.  BP+OSD
    # Monte Carlo is intentionally skipped; the search merit is k*d^2/n.
    G = 1.0
    res.update(
        G=1.0,
        failures_by_p={},
        p_block_by_p={},
        p_LQ_by_p={},
        gain_by_p={},
    )

    # ---- Step 3: novelty factor gamma ------------------------------------ #
    gamma = 1.0
    novelty_info = {"gamma": 1.0, "reason": "no archive supplied -> gamma=1"}
    if archive is not None and len(archive) > 0:
        novelty_info = archive.gamma(Hx, Hz)
        gamma = novelty_info["gamma"]
    res["gamma"] = float(gamma)
    res["novelty"] = novelty_info

    # ---- Step 4: final score --------------------------------------------- #
    rate = k / n
    S_raw = rate * (d_probe ** 2)       # score without novelty
    S = gamma * S_raw                   # gamma applied (1.0 if no archive)
    res.update(S_raw=float(S_raw), S=float(S), status="ok")
    return _finish(res, verbose)


def _finish(res, verbose):
    if verbose:
        print(format_result(res))
    return res


def format_result(res) -> str:
    L = []
    L.append("=" * 64)
    L.append(f"CSS score  |  candidate: {res.get('name')}")
    L.append("-" * 64)
    L.append(f"status      : {res.get('status')}"
             + (f"  ({res.get('reason')})" if res.get("reason") else ""))
    if "n" in res:
        L.append(f"n, k        : {res.get('n')}, {res.get('k')}    "
                 f"rate k/n = {res.get('rate'):.4f}")
        L.append(
            f"weight       : overall={res.get('overall_weight')} "
            f"(row={res.get('row_wt_max')}, total-X+Z-col={res.get('col_wt_max')})")
        L.append(
            f"check rows   : X={res.get('check_row_wt_x')}, "
            f"Z={res.get('check_row_wt_z')}")
    if res.get("status") == "ok":
        L.append(f"distance d    : {res.get('d_probe')}  (QDistEvol upper bound)")
        L.append(f"P            : {res.get('P')}   N = {res.get('N')}")
        L.append(f"failures/p   : {res.get('failures_by_p')}")
        L.append(f"p_block/p    : "
                 + ", ".join(f"{p}:{v:.3e}" for p, v in res['p_block_by_p'].items()))
        L.append(f"p_LQ/p       : "
                 + ", ".join(f"{p}:{v:.3e}" for p, v in res['p_LQ_by_p'].items()))
        L.append(f"gain g_i/p   : "
                 + ", ".join(f"{p}:{v:.3f}" for p, v in res['gain_by_p'].items()))
        L.append(f"G (disabled) : {res.get('G'):.4f}")
        L.append("-" * 64)
        g = res.get("gamma", 1.0)
        nv = res.get("novelty") or {}
        if nv.get("reason") in (None, "ok"):
            L.append(f"gamma        : {g:.4f}  (eps={nv.get('eps')}, "
                     f"delta={nv.get('delta')}, nearest={nv.get('nearest')})")
        else:
            L.append(f"gamma        : {g:.4f}  ({nv.get('reason')})")
        L.append(f"S_raw = (k/n)*d^2          = {res.get('S_raw'):.6g}")
        L.append(f"S     = gamma * S_raw      = {res.get('S'):.6g}")
    L.append("=" * 64)
    return "\n".join(L)
