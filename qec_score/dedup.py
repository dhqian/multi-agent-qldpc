"""Exact CSS-code deduplication via BLISS canonical labeling (python-igraph).

SearchRun uses this exact archive for every formally scored candidate.  The
standalone qec_score API may still use the separate soft novelty metric.

Difference from the novelty factor gamma (qec_score/novelty.py):
  - gamma  : APPROXIMATE local Weisfeiler-Lehman fingerprint -> a soft [0,1]
             diversity penalty. Coarse: same-lattice/same-weight BB codes hash
             to the same fingerprint even when they are different codes.
  - this   : EXACT test. Two CSS codes are duplicates iff their Tanner graphs
             are isomorphic under the 3-coloring qubit / X-check / Z-check, i.e.
             some permutation of qubits (shared by X and Z) together with
             permutations of the X- and Z-checks turns one (H_X,H_Z) into the
             other. This is the IBM 2606.02418 BLISS deduplication notion.

Scope note: this is generator-level Tanner-graph isomorphism (it compares the
given check rows, not the full stabilizer groups). Two codes with the same
stabilizer group but a different generating set are NOT detected as duplicates;
for construction-based search (fixed generators per construction) this is the
standard and intended dedup criterion.

Requires `python-igraph` (BLISS), available in the search environment
(`pip install igraph`).
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import gf2


def _tanner_igraph(Hx, Hz):
    """Colored Tanner graph: qubit nodes (color 0), X-checks (1), Z-checks (2)."""
    import igraph as ig

    Hx = gf2.as_gf2(Hx)
    Hz = gf2.as_gf2(Hz)
    mx, n = Hx.shape
    mz = Hz.shape[0]
    colors = [0] * n + [1] * mx + [2] * mz
    ax, jx = np.nonzero(Hx)              # X-check a (-> n+a)  --  qubit j
    az, jz = np.nonzero(Hz)              # Z-check b (-> n+mx+b) -- qubit j
    edges = list(zip((ax + n).tolist(), jx.tolist())) + \
            list(zip((az + n + mx).tolist(), jz.tolist()))
    g = ig.Graph(n=n + mx + mz, edges=edges, directed=False)
    return g, colors


def canonical_signature(Hx, Hz):
    """Return (hash_hex, full_sig). Isomorphic codes share both; the full_sig is
    kept to resolve the (astronomically rare) hash collision exactly."""
    g, colors = _tanner_igraph(Hx, Hz)
    perm = g.canonical_permutation(color=colors)
    gc = g.permute_vertices(perm)
    nc = [0] * len(colors)
    for old, new in enumerate(perm):
        nc[new] = colors[old]
    el = tuple(sorted((a, b) if a <= b else (b, a) for a, b in gc.get_edgelist()))
    sig = (len(colors), tuple(nc), el)
    return hashlib.sha1(repr(sig).encode()).hexdigest(), sig


def are_isomorphic(code_a, code_b):
    """Exact pairwise BLISS test for two codes (Hx,Hz), with cheap short-circuits."""
    gA, cA = _tanner_igraph(*code_a)
    gB, cB = _tanner_igraph(*code_b)
    if gA.vcount() != gB.vcount() or gA.ecount() != gB.ecount() or sorted(cA) != sorted(cB):
        return False
    return gA.isomorphic_bliss(gB, color1=cA, color2=cB)


class DedupSet:
    """Incremental archive of unique CSS codes, keyed by canonical signature.

    O(1) membership via the canonical-signature hash (exact-verified on collision).
    """

    def __init__(self):
        self._by_hash = {}     # hash_hex -> list[(name, full_sig)]
        self.members = []      # names of accepted unique codes, in insertion order

    def __len__(self):
        return len(self.members)

    def find(self, Hx, Hz):
        """Return the name of an isomorphic archived code, or None."""
        h, sig = canonical_signature(Hx, Hz)
        for nm, s in self._by_hash.get(h, []):
            if s == sig:
                return nm
        return None

    def classify_and_add(self, Hx, Hz, name=None):
        """Classify and archive a code with one BLISS canonicalization.

        Returns an audit-friendly dict.  Unlike calling ``find`` followed by
        ``add``, this computes the canonical form only once.
        """
        h, sig = canonical_signature(Hx, Hz)
        for nm, archived_sig in self._by_hash.get(h, []):
            if archived_sig == sig:
                return {
                    "is_new": False,
                    "duplicate_of": nm,
                    "canonical_hash": h,
                }
        self._by_hash.setdefault(h, []).append((name, sig))
        self.members.append(name)
        return {
            "is_new": True,
            "duplicate_of": None,
            "canonical_hash": h,
        }

    def add(self, Hx, Hz, name=None):
        """Add iff new. Return (is_new: bool, duplicate_of: name|None)."""
        result = self.classify_and_add(Hx, Hz, name=name)
        return result["is_new"], result["duplicate_of"]


def find_duplicate(x, archive):
    """x = (Hx, Hz); archive = iterable of (name, Hx, Hz).
    Return the name of an archived code isomorphic to x, else None."""
    ds = DedupSet()
    for name, hx, hz in archive:
        ds.add(hx, hz, name=name)
    return ds.find(*x)


def unique_representatives(codes):
    """codes = iterable of (name, Hx, Hz). Deduplicate the whole batch.
    Return (unique_names, groups) where groups maps each representative name to
    the list of names isomorphic to it (including itself)."""
    ds = DedupSet()
    groups = {}
    for name, hx, hz in codes:
        is_new, dup_of = ds.add(hx, hz, name=name)
        if is_new:
            groups[name] = [name]
        else:
            groups[dup_of].append(name)
    return ds.members, groups
