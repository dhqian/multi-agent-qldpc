"""Monte-Carlo decoding gain under code-capacity depolarizing noise.

Follows the SCE paper (arXiv:2606.24808): X- and Z-type errors are decoded
INDEPENDENTLY with BP(min-sum) + OSD-CS from the `ldpc` package. A shot is a
block logical failure if either sector leaves a nontrivial logical residual.

Depolarizing channel: each qubit is I/X/Y/Z with prob 1-p, p/3, p/3, p/3.
The BP prior per qubit is the true marginal flip probability 2p/3 (cfg.prior).
"""
from __future__ import annotations

import numpy as np

from . import gf2


def build_bposd(H, error_rate, cfg, max_iter=None, osd_order=None):
    """Construct a BP+OSD decoder from the ldpc package for parity matrix H."""
    from ldpc import BpOsdDecoder

    H = np.asarray(gf2.as_gf2(H))
    kwargs = dict(
        error_rate=float(error_rate),
        bp_method=cfg.bp_method,
        schedule=cfg.bp_schedule,
        ms_scaling_factor=cfg.ms_scaling_factor,
        max_iter=int(cfg.mc_bp_max_iter if max_iter is None else max_iter),
        osd_method=cfg.mc_osd_method,
        osd_order=int(cfg.mc_osd_order if osd_order is None else osd_order),
    )
    try:
        return BpOsdDecoder(H, **kwargs)
    except (TypeError, ValueError):
        # be tolerant to minor API/string differences across ldpc versions
        alt = dict(kwargs)
        alt["bp_method"] = {"minimum_sum": "ms", "product_sum": "ps"}.get(
            cfg.bp_method, cfg.bp_method)
        return BpOsdDecoder(H, **alt)


def sample_depolarizing(n, p, rng):
    """Return (eX, eZ): X- and Z-components of one depolarizing error pattern."""
    is_err = rng.random(n) < p
    which = rng.integers(0, 3, size=n)          # 0=X, 1=Y, 2=Z
    eX = (is_err & (which != 2)).astype(np.uint8)  # X or Y has an X-component
    eZ = (is_err & (which != 0)).astype(np.uint8)  # Z or Y has a Z-component
    return eX, eZ


def shot_failure(lx, lz, eX, eZ, cX, cZ):
    """Given errors and corrections, return (failX, failZ).

    X-sector residual rX = eX ^ cX is a nontrivial X-logical iff it anticommutes
    with some Z-logical (lz @ rX odd). Symmetric for the Z-sector with lx.
    """
    rX = (gf2.as_gf2(eX).reshape(-1) ^ gf2.as_gf2(cX).reshape(-1))
    rZ = (gf2.as_gf2(eZ).reshape(-1) ^ gf2.as_gf2(cZ).reshape(-1))
    failX = bool(np.any((gf2.as_gf2(lz) @ rX) & 1)) if lz.shape[0] else False
    failZ = bool(np.any((gf2.as_gf2(lx) @ rZ) & 1)) if lx.shape[0] else False
    return failX, failZ


def monte_carlo_failures(Hx, Hz, lx, lz, p, N, cfg, rng,
                         decoder_x=None, decoder_z=None):
    """Count block logical failures over N depolarizing shots at rate p.

    decoder_x decodes X-errors (syndrome from Hz); decoder_z decodes Z-errors
    (syndrome from Hx). Decoders are built once per p if not supplied (for tests).
    """
    Hx = np.asarray(gf2.as_gf2(Hx))
    Hz = np.asarray(gf2.as_gf2(Hz))
    n = Hx.shape[1]
    if decoder_x is None:
        decoder_x = build_bposd(Hz, cfg.prior(p), cfg)
    if decoder_z is None:
        decoder_z = build_bposd(Hx, cfg.prior(p), cfg)

    fails = 0
    for _ in range(N):
        eX, eZ = sample_depolarizing(n, p, rng)
        sX = ((Hz @ eX) & 1).astype(np.uint8)
        cX = np.asarray(decoder_x.decode(sX)).astype(np.uint8)
        sZ = ((Hx @ eZ) & 1).astype(np.uint8)
        cZ = np.asarray(decoder_z.decode(sZ)).astype(np.uint8)
        failX, failZ = shot_failure(lx, lz, eX, eZ, cX, cZ)
        if failX or failZ:
            fails += 1
    return fails


def decoding_gain(Hx, Hz, lx, lz, k, cfg, rng):
    """Compute G = (prod_i g_i)^(1/|P|) and the per-p breakdown.

    g_i = p_i / p_LQ,   p_LQ = 1-(1-p_block)^(1/k),   p_block = (f_i+0.5)/(N+1).
    """
    gains = []
    per_p = {}
    for p in cfg.P:
        dec_x = build_bposd(Hz, cfg.prior(p), cfg)  # decodes X errors
        dec_z = build_bposd(Hx, cfg.prior(p), cfg)  # decodes Z errors
        f = monte_carlo_failures(Hx, Hz, lx, lz, p, cfg.N, cfg, rng, dec_x, dec_z)
        p_block = (f + 0.5) / (cfg.N + 1)
        p_lq = 1.0 - (1.0 - p_block) ** (1.0 / k)
        g = p / p_lq
        gains.append(g)
        per_p[p] = dict(failures=int(f), p_block=float(p_block),
                        p_LQ=float(p_lq), gain=float(g))
    G = float(np.prod(gains) ** (1.0 / len(cfg.P)))
    return G, per_p
