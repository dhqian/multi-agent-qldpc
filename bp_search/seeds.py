"""Initial seed catalog of a run (config.seeds_set).

* ``public``: the five public literature seeds of the paper, one per overall-weight
  class w = 6..10 (``bp_search/seeds_public.py``).  Default for every configuration.
* ``none``: empty clean start; no seeds and no pre-registered families, the first
  researcher council opens the search.

Seeds go through the same Repair -> Evaluator pipeline as ordinary candidates;
``scaling_rule.n_window`` is overwritten with the current search window in
initial_seeds() (the rest of each spec is kept as is).
"""
from __future__ import annotations

import copy

from bp_search.family_registry import GroupFamily, family_from_draft
from bp_search.models import Node
from bp_search import seeds_public

_ACTIVE_SEEDS = seeds_public.SEEDS
_ACTIVE_FAMILY_DRAFTS: list[dict] = list(seeds_public.FAMILIES)


def set_seeds_set(name: str | None) -> None:
    """Select the active seed catalog from config.seeds_set (default ``public``)."""
    global _ACTIVE_SEEDS, _ACTIVE_FAMILY_DRAFTS
    name = (name or "public").lower()
    if name == "public":
        _ACTIVE_SEEDS = seeds_public.SEEDS
        _ACTIVE_FAMILY_DRAFTS = list(seeds_public.FAMILIES)
        return
    if name == "none":
        _ACTIVE_SEEDS = []
        _ACTIVE_FAMILY_DRAFTS = []
        return
    raise ValueError(f"unknown seeds_set {name!r}; expected 'public' or 'none'")


def initial_seeds(n_window) -> list[Node]:
    out = []
    families_by_name = {
        family.canonical_name: family for family in initial_families()
    }
    for s in _ACTIVE_SEEDS:
        spec = copy.deepcopy(s["spec"])
        spec.setdefault("scaling_rule", {})["n_window"] = list(n_window)
        family = None
        if isinstance(s.get("family"), dict):
            family = family_from_draft(s["family"])
        elif s.get("family_name"):
            family = families_by_name.get(str(s["family_name"]))
            if family is None:
                raise ValueError(
                    f"seed {s.get('id')} references unknown family_name "
                    f"{s.get('family_name')!r}")
        if family is not None:
            spec["group_family"] = family.display_name
        out.append(Node(
            id=s["id"], task_kind="seed", requested_level="L4",
            mutation_level="L4",
            family_id=(family.family_id if family else
                       str(s.get("family_id") or "")),
            spec=spec,
            build_components_src=str(s.get("build_components_src") or ""),
            generate_src=str(s.get("src") or "")))
    return out


def initial_families() -> list[GroupFamily]:
    """Families embedded in the selected clean-start seed catalog.

    A seed entry may carry an inline ``family`` draft alongside its first node.
    Repeated exact builders collapse by deterministic family_id.
    """
    by_id: dict[str, GroupFamily] = {}
    for draft in _ACTIVE_FAMILY_DRAFTS:
        family = family_from_draft(draft)
        by_id[family.family_id] = family
    for seed in _ACTIVE_SEEDS:
        draft = seed.get("family")
        if not isinstance(draft, dict):
            continue
        family = family_from_draft(draft)
        by_id[family.family_id] = family
    return list(by_id.values())


def seed_proven_distances(seed_id: str) -> dict[int, int]:
    """Return exact distances that should survive re-evaluation of a seed."""
    entry = next((s for s in _ACTIVE_SEEDS if s["id"] == seed_id), None)
    if entry is None:
        return {}
    return {int(t): int(d) for t, d in (entry.get("proven_distances") or {}).items()}


def seed_verified_upper_bounds(seed_id: str) -> dict[int, dict]:
    """Return historical validated upper bounds carried by a seed.

    These include validated QDistEvol witnesses and explicitly sourced paper
    upper bounds; they are never exact distances.
    A fresh run applies them monotonically after ordinary seed evaluation:
    larger historical bounds cannot replace a tighter newly found bound.
    """
    entry = next((s for s in _ACTIVE_SEEDS if s["id"] == seed_id), None)
    if entry is None:
        return {}
    return {
        int(t): copy.deepcopy(record)
        for t, record in (entry.get("verified_upper_bounds") or {}).items()
    }


def seed_must_score_ts(seed_id: str) -> list[int]:
    """Return every evidence anchor that a fresh run must actually score.

    A catalog may record a selected historical t even when its distance is only
    an ordinary probe upper bound. Proven and independently rerun upper-bound
    anchors are included as well, defensively.
    """
    entry = next((s for s in _ACTIVE_SEEDS if s["id"] == seed_id), None)
    if entry is None:
        return []
    return sorted({
        *(int(t) for t in (entry.get("must_score_ts") or [])),
        *(int(t) for t in (entry.get("proven_distances") or {})),
        *(int(t) for t in (entry.get("verified_upper_bounds") or {})),
    })


def seed_distance_matrix_hashes(seed_id: str) -> dict[int, str]:
    """Return matrix hashes pinning inherited distance evidence to a recipe."""
    entry = next((s for s in _ACTIVE_SEEDS if s["id"] == seed_id), None)
    if entry is None:
        return {}
    out: dict[int, str] = {}
    for t, value in (entry.get("matrix_hashes") or {}).items():
        if value:
            out[int(t)] = str(value)
    for t, proof in (entry.get("exact_proofs") or {}).items():
        value = str((proof or {}).get("matrix_hash") or "")
        if value:
            out[int(t)] = value
    for t, record in (entry.get("verified_upper_bounds") or {}).items():
        value = str(
            ((record or {}).get("verification") or {}).get("matrix_hash")
            or ""
        )
        if value:
            previous = out.get(int(t))
            if previous and previous != value:
                raise ValueError(
                    f"seed {seed_id} has conflicting matrix hashes at t={t}"
                )
            out[int(t)] = value
    return out


def active_seed_catalog() -> list[dict]:
    """Deep-copy the selected catalog for the run manifest."""
    return copy.deepcopy(_ACTIVE_SEEDS)


# --------------------------------------------------------------------------- #
# Test fixture: a small self-contained beyond-LP example that tests use as an
# "arbitrary valid parent". Not part of initial_seeds; do not use on production paths.
# --------------------------------------------------------------------------- #
def seed_bp_dihedral(n_window) -> Node:
    src = '''\
from bp_search.group import LazyGroup
from families.toolkit import dihedral_group, subgroup


def build(t):
    G = dihedral_group(t, cls=LazyGroup)
    def el(rot, flip):
        return G.index[(rot % t, flip % 2)]
    K = subgroup(G, [el(0, 1)])                  # <f> = {e, f} (order-2 reflection)
    A = [[[el(0, 0)], [el(1, 0)], [el(3, 0)]],
         [[el(2, 0)], [el(0, 0)], [el(1, 0)]]]
    B = [[[el(0, 0)], [el(2, 0)], [el(5, 0)]],
         [[el(1, 0)], [el(4, 0)], [el(0, 0)]]]
    return {"G": G, "stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}


def valid_ts():
    return range(4, 321)
'''
    spec = {
        "construction": "coset_orbit_balanced_product",
        "group_family": "D_m (dihedral, non-abelian)",
        "valid_t": "t = m >= 4",
        "stabilizers": {"mode": "single_K",
                        "K": "K = <f> = {e, f} (order-2 reflection, non-normal for m >= 3)",
                        "normal_flags": {"K": False}},
        "shape": {"A": [2, 3], "B": [2, 3]},
        "local_terms": {
            "A": [[["e"], ["r"], ["r^3"]], [["r^2"], ["e"], ["r"]]],
            "B": [[["e"], ["r^2"], ["r^5"]], [["r"], ["r^4"], ["e"]]],
        },
        "scaling_rule": {"group_order": "|D_m| = 2m",
                         "coset_count_D": "D(m) = |K\\H/K| (computed by enumeration)",
                         "block_length": "n = (9 + 4) * D(m) = 13 * D(m)",
                         "n_window": list(n_window)},
        "constraints": {"max_local_terms_per_block": 4,
                        "max_stabilizer_size": 16,
                        "require_beyond_LP": True},
    }
    return Node(id="seed-bp-dihedral-2x3", task_kind="seed",
                mutation_level="L4", spec=spec, generate_src=src)
