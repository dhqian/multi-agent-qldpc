"""Tag merging: self-reported class tags inherited from an idea must not coexist with
the structurally derived (inspect) classification.

A node's initial tags are copied verbatim from task.idea.tags (main_loop). A plain union
would place the idea's self-reported non_normal_K / beyond_LP / family:X next to the
correct derived tags, producing contradictions such as normal_K + non_normal_K and making
niche_key (priority order / first of sorted()) pick the wrong bucket.
"""
from __future__ import annotations

from bp_search.graph_manager import GraphManager
from bp_search.models import Evaluation, Node
from bp_search.spec import derive_tags, merge_derived_tags


# --------------------------------------------------------------------------- #
# merge_derived_tags unit tests                                               #
# --------------------------------------------------------------------------- #
def test_merge_strips_conflicting_idea_class_tags():
    # The idea self-reports non_normal_K / beyond_LP; on the inspect-determined axes
    # the derived values override them.
    existing = ["L1", "asymmetry", "frobenius", "local_term",
                "non_normal_K", "beyond_LP"]
    derived = ["family:semidirect", "stab:single_K", "normal_K",
               "degenerate_LP", "shape:A1x1_B1x1"]
    out = set(merge_derived_tags(existing, derived))
    # Inspect-determined axes: only the derived values remain.
    assert "normal_K" in out and "non_normal_K" not in out
    assert "degenerate_LP" in out and "beyond_LP" not in out
    # Descriptive tags are kept unchanged.
    assert {"L1", "asymmetry", "frobenius", "local_term"} <= out


def test_merge_family_axis_is_authoritative_single_valued():
    # family is an authoritative structural axis. group_family carries a stable
    # "<stable_family_name>: ..." prefix, so the derived family is read from the prefix
    # rather than guessed from free text (the naming convention avoids misreading a
    # symmetric shape as S_n). The idea's self-reported family is always dropped, each
    # node has exactly one family tag, and niche bucketing cannot split over two families.
    existing = ["non_normal_K", "family:dicyclic", "family:dihedral", "folding"]
    derived = ["family:S_n", "stab:single_K", "normal_K"]
    out = set(merge_derived_tags(existing, derived))
    assert {t for t in out if t.startswith("family:")} == {"family:S_n"}
    assert "normal_K" in out and "non_normal_K" not in out
    assert "folding" in out                              # semantic tag kept


def test_merge_replaces_all_authoritative_axes_with_derivation():
    # Existing authoritative structural tags (K/LP/family/stab/shape) are always replaced
    # wholesale by the derived ones; self-reported values are never kept. Protecting an
    # existing K classification for legacy records without per-t ground truth is handled
    # by the routing in GraphManager._finalize_family_tag (see the legacy cases in
    # test_structural_writeback), not by axis-retention rules in merge.
    existing = ["K:trivial", "beyond_LP", "family:cyclic", "literature"]
    derived = ["family:abelian", "stab:single_K"]        # no K/LP classification derived
    out = set(merge_derived_tags(existing, derived))
    assert out == {"family:abelian", "stab:single_K", "literature"}


def test_merge_specpure_derive_keeps_semantic_tags_only():
    # Spec-only derivation (no inspect): existing authoritative tags are replaced and
    # semantic tags kept. For evaluated nodes the true K/LP values are injected from the
    # per_t inspect_summary by _finalize_tags (covered by a separate integration test).
    spec = {"group_family": "abelian: Z_2 x Z_t",
            "stabilizers": {"mode": "single_K"},
            "shape": {"A": [1, 1], "B": [1, 1]}}
    existing = ["K:trivial", "family:cyclic", "new_direction"]
    out = set(merge_derived_tags(existing, derive_tags(spec, None)))
    assert "new_direction" in out
    assert {t for t in out if t.startswith("family:")} == {"family:abelian"}
    assert "K:trivial" not in out                        # self-reported K is not recorded as fact


# --------------------------------------------------------------------------- #
# End to end: write_evaluated -> _finalize_tags -> niche bucketing            #
# --------------------------------------------------------------------------- #
def _idea_node():
    """A node generated from an idea: initial tags = idea.tags (including a wrong
    non_normal_K); the spec reports K as normal, and inspect confirms that K is normal
    and the code degenerates to an LP code."""
    r = {"t": 4, "n": 100, "k": 10, "k_over_n": 0.1, "d_probe": 8,
         "G_gain": 1.0, "gamma_novelty": 1.0, "S_raw": 6.4, "S_score": 6.4,
         "d_source": "qdistevol_upper", "overall_weight": 6, "coset_count_D": 4,
         "scored": True}
    ev = Evaluation(per_t=[r], F_family=6.4, champion_t=4)
    return Node(
        spec={"group_family": "Z_84 rtimes_29 Z_t (semidirect)",
              "stabilizers": {"mode": "single_K", "normal_flags": {"K": True}},
              "shape": {"A": [1, 1], "B": [1, 1]}},
        tags=["L1", "asymmetry", "frobenius", "non_normal_K", "family:semidirect"],
        evaluation=ev, status="evaluated")


def test_finalize_tags_resolves_idea_contamination():
    gm = GraphManager()
    node = _idea_node()
    inspect_info = {"normal_flags": {"K": True}, "all_K_trivial": False,
                    "degenerate_LP": True}
    gm.write_evaluated(node, inspect_info=inspect_info)

    assert "normal_K" in node.tags and "non_normal_K" not in node.tags
    assert "degenerate_LP" in node.tags and "beyond_LP" not in node.tags
    assert "family:semidirect" in node.tags
    assert {"L1", "asymmetry", "frobenius"} <= set(node.tags)  # descriptive tags kept

    # The stab bucket of niche_key is not taken by non_normal_K; it is the correct normal_K.
    key = gm.niche_key(node)
    assert key is not None
    _family, stab_bucket, _rate, _wbin = key
    assert stab_bucket == "normal_K"
