"""Tanner-graph novelty factor gamma (SCE paper Supplemental Material S5,
arXiv:2606.24808), Weisfeiler-Lehman-style fingerprint.

Pipeline for one CSS code C with checks (H_X, H_Z):
  1. Sample M variable (qubit) nodes, with a FIXED seed per block length n, so
     every code of the same n is probed at identical node positions.
  2. From each sampled qubit node, BFS to radius r_max=3 in the H_X and the
     H_Z Tanner graph (bipartite: qubit nodes = columns, check nodes = rows).
  3. At each radius r=1,2,3 summarize the layer by three quantities:
        - local degree : histogram of the Tanner-degrees of the nodes reached at r
        - growth       : number of newly reached nodes at r
        - revisits     : number of edges folding back onto already-visited nodes
     The whole layer summary is hashed to ONE discrete token (WL-style).
  4. Count token occurrences over all sampled roots, normalize -> phi_X, phi_Z.

Structural distance between two same-n codes:
        rho(C,C') = 1/2 * ||phi_X(C)-phi_X(C')||_1 + 1/2 * ||phi_Z(C)-phi_Z(C')||_1

Novelty factor (eps = distance to nearest same-n archived neighbour):
        gamma = 1 - exp(-eps / tau),   tau = 0.01   (SCE eq. S6)
        eps <= 1e-9  ->  exact fingerprint duplicate  ->  gamma = 0
        no same-n archive entry       ->  gamma = 1

This factor only drives search diversity; it is NOT an error-correction metric.
"""
from __future__ import annotations

import numpy as np

from . import gf2

DUP_TOL = 1e-9


# --------------------------------------------------------------------------- #
# Sampling and Tanner-graph adjacency                                         #
# --------------------------------------------------------------------------- #
def sample_qubit_nodes(n, M, seed):
    """M qubit-node indices, deterministic per (n, seed). All columns if n<=M."""
    if n <= M:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n, size=M, replace=False)).astype(int)


def _adjacency(H):
    """Bipartite Tanner graph. Node ids: qubit j in [0,n); check a -> n+a."""
    H = gf2.as_gf2(H)
    m, n = H.shape
    # These are sector-local fingerprint features, not the search's CSS-wide
    # col_wt_max/row_wt_max/overall_weight metrics.
    col_deg = np.asarray(H.sum(axis=0)).reshape(-1).astype(int)
    row_deg = np.asarray(H.sum(axis=1)).reshape(-1).astype(int)
    qubit_nbrs = [(np.nonzero(H[:, j])[0] + n).astype(int) for j in range(n)]
    check_nbrs = [np.nonzero(H[a, :])[0].astype(int) for a in range(m)]
    return n, m, col_deg, row_deg, qubit_nbrs, check_nbrs


def _bfs_tokens(root, n, col_deg, row_deg, qubit_nbrs, check_nbrs, r_max):
    """Return the list of per-layer discrete tokens for one BFS root."""
    def degree(node):
        return int(col_deg[node]) if node < n else int(row_deg[node - n])

    def nbrs(node):
        return qubit_nbrs[node] if node < n else check_nbrs[node - n]

    visited = {root}
    frontier = [root]
    tokens = []
    for r in range(1, r_max + 1):
        new_nodes = []
        seen_this_layer = set()
        revisit_edges = 0
        for u in frontier:
            for w in nbrs(u):
                w = int(w)
                if w in visited or w in seen_this_layer:
                    revisit_edges += 1            # edge folds back onto a known node
                else:
                    seen_this_layer.add(w)
                    new_nodes.append(w)
        # degree histogram of the nodes newly reached at this radius
        hist = {}
        for w in new_nodes:
            d = degree(w)
            hist[d] = hist.get(d, 0) + 1
        deg_key = tuple(sorted(hist.items()))
        tokens.append((r, deg_key, len(new_nodes), revisit_edges))
        visited |= seen_this_layer
        frontier = new_nodes
    return tokens


# --------------------------------------------------------------------------- #
# Fingerprints and structural distance                                        #
# --------------------------------------------------------------------------- #
def fingerprint(H, sampled_cols, r_max=3):
    """Normalized token-frequency histogram phi_H (dict token -> probability)."""
    n, m, cd, rd, qn, cn = _adjacency(H)
    counts = {}
    total = 0
    for root in sampled_cols:
        for tok in _bfs_tokens(int(root), n, cd, rd, qn, cn, r_max):
            counts[tok] = counts.get(tok, 0) + 1
            total += 1
    if total == 0:
        return {}
    return {k: v / total for k, v in counts.items()}


def fingerprint_css(Hx, Hz, M=128, r_max=3, seed=0):
    """(phi_X, phi_Z) for a CSS code; both use the SAME sampled qubit nodes."""
    n = gf2.as_gf2(Hx).shape[1]
    cols = sample_qubit_nodes(n, M, seed)
    return (fingerprint(Hx, cols, r_max), fingerprint(Hz, cols, r_max))


def _l1(a, b):
    keys = set(a) | set(b)
    return float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys))


def structural_distance(fp_a, fp_b):
    """rho = 1/2 L1(phi_X) + 1/2 L1(phi_Z). Range [0, 2]."""
    return 0.5 * _l1(fp_a[0], fp_b[0]) + 0.5 * _l1(fp_a[1], fp_b[1])


# --------------------------------------------------------------------------- #
# Archive and gamma                                                           #
# --------------------------------------------------------------------------- #
class Archive:
    """Holds fingerprints of evaluated codes and computes the novelty factor."""

    def __init__(self, M=128, r_max=3, seed=0, tau=0.01, delta_mode="fixed",
                 bliss_dedup=True):
        self.M = M
        self.r_max = r_max
        self.seed = seed
        self.tau = tau
        self.delta_mode = delta_mode          # 'fixed' (tau) or 'median' (adaptive)
        # bliss_dedup: when the WL fingerprint says eps~0 ("duplicate"), confirm with
        # an EXACT BLISS Tanner-graph isomorphism test before setting gamma=0. This
        # prevents the WL fingerprint's frequent false gamma=0 on regular (quasi-cyclic)
        # codes, where DIFFERENT codes can share identical local statistics.
        self.bliss_dedup = bool(bliss_dedup)
        self._bliss_ok = None                  # lazy availability of qec_score.dedup
        self.entries = []                      # list of dict(name, n, fp, sig)

    def __len__(self):
        return len(self.entries)

    def fingerprint_of(self, Hx, Hz):
        return fingerprint_css(Hx, Hz, self.M, self.r_max, self.seed)

    def _bliss_signature(self, Hx, Hz):
        """BLISS canonical hash of the Tanner graph, or None if dedup is disabled
        or python-igraph is unavailable (then we fall back to the WL-only rule)."""
        if not self.bliss_dedup:
            return None
        if self._bliss_ok is None:
            try:
                import igraph  # noqa: F401  -- the BLISS backend used by dedup
                self._bliss_ok = True
            except Exception:  # noqa: BLE001  (python-igraph not installed)
                self._bliss_ok = False
        if not self._bliss_ok:
            return None
        from . import dedup
        return dedup.canonical_signature(Hx, Hz)[0]

    def add(self, Hx, Hz, name=None):
        n = gf2.as_gf2(Hx).shape[1]
        self.entries.append(dict(name=name, n=n, fp=self.fingerprint_of(Hx, Hz),
                                 sig=self._bliss_signature(Hx, Hz)))
        return self

    def same_n(self, n):
        return [e for e in self.entries if e["n"] == n]

    def _adaptive_delta(self, same_n_entries):
        """Median positive nearest-neighbour distance within the same-n archive."""
        nn = []
        for i, e in enumerate(same_n_entries):
            others = [structural_distance(e["fp"], o["fp"])
                      for j, o in enumerate(same_n_entries) if j != i]
            pos = [d for d in others if d > DUP_TOL]
            if pos:
                nn.append(min(pos))
        pos = [d for d in nn if d > 0]
        return float(np.median(pos)) if pos else None

    def gamma(self, Hx, Hz):
        """Return dict(gamma, eps, delta, n_same, nearest, reason).

        When the nearest WL-fingerprint distance is ~0, an EXACT BLISS isomorphism
        check (if enabled/available) decides whether it is a TRUE duplicate
        (gamma=0) or merely a local-fingerprint collision between distinct codes
        (then it is NOT penalised as a duplicate; gamma comes from the nearest
        neighbour with a positive, meaningful WL distance)."""
        n = gf2.as_gf2(Hx).shape[1]
        An = self.same_n(n)
        if not An:
            return dict(gamma=1.0, eps=None, delta=None, n_same=0,
                        nearest=None, reason="empty same-n archive")
        fp = self.fingerprint_of(Hx, Hz)
        scored = sorted(((structural_distance(fp, e["fp"]), e) for e in An),
                        key=lambda t: t[0])
        eps, nearest_e = scored[0]

        if eps <= DUP_TOL:
            cand_sig = self._bliss_signature(Hx, Hz)
            if cand_sig is not None:
                dup = next((e for d, e in scored
                            if d <= DUP_TOL and e.get("sig") == cand_sig), None)
                if dup is not None:
                    return dict(gamma=0.0, eps=eps, delta=self.tau, n_same=len(An),
                                nearest=dup["name"],
                                reason="BLISS-confirmed exact duplicate")
                # WL collision but BLISS says distinct -> not a duplicate; use the
                # nearest neighbour with a positive (meaningful) WL distance
                pos = [(d, e) for d, e in scored if d > DUP_TOL]
                if not pos:
                    return dict(gamma=1.0, eps=eps, delta=self.tau, n_same=len(An),
                                nearest=nearest_e["name"],
                                reason="WL collision but BLISS-distinct from all -> novel")
                eps, nearest_e = pos[0]
            else:
                # BLISS disabled / unavailable: fall back to WL-only rule
                return dict(gamma=0.0, eps=eps, delta=self.tau, n_same=len(An),
                            nearest=nearest_e["name"],
                            reason="WL fingerprint duplicate (no BLISS check)")

        delta = (self._adaptive_delta(An) or self.tau) if self.delta_mode == "median" else self.tau
        g = 1.0 - float(np.exp(-eps / delta))
        return dict(gamma=g, eps=float(eps), delta=float(delta), n_same=len(An),
                    nearest=nearest_e["name"], reason="ok")

    @classmethod
    def from_config(cls, cfg):
        return cls(M=cfg.novelty_M, r_max=cfg.novelty_r_max, seed=cfg.novelty_seed,
                   tau=cfg.novelty_tau, delta_mode=cfg.novelty_delta_mode,
                   bliss_dedup=getattr(cfg, "novelty_bliss_dedup", True))
