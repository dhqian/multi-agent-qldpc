"""Unit tests for structural fingerprints, credible-distance capping and the
write-back of proven distances.

Structural fingerprints need numpy (plus optional scipy/igraph); write-back and
credibility only touch plain dataclasses. When scipy/igraph is missing the
corresponding structural entries degrade to None and the related assertions
are skipped (see the individual tests).
"""
from __future__ import annotations

from collections import deque
import sys
import types

import numpy as np

from bp_search.graph_manager import GraphManager
from bp_search.models import Evaluation, Node
from bp_search.scheduler import Scheduler


# --------------------------------------------------------------------------- #
# structural_report                                                            #
# --------------------------------------------------------------------------- #
class _ExactTestGraph:
    """Minimal stand-in for igraph.Graph so the girth tests do not depend on the optional igraph."""
    def __init__(self, n, edges, directed=False):
        self.n = int(n)
        self.adj = [[] for _ in range(self.n)]
        for u, v in edges:
            self.adj[int(u)].append(int(v))
            self.adj[int(v)].append(int(u))

    def girth(self):
        best = self.n + 1
        for source in range(self.n):
            dist = [-1] * self.n
            parent = [-1] * self.n
            dist[source] = 0
            queue = deque([source])
            while queue:
                u = queue.popleft()
                for v in self.adj[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1
                        parent[v] = u
                        queue.append(v)
                    elif parent[u] != v:
                        best = min(best, dist[u] + dist[v] + 1)
        return 0 if best == self.n + 1 else best


def _patch_igraph(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "igraph", types.SimpleNamespace(Graph=_ExactTestGraph))


def test_structural_report_4cycle(monkeypatch):
    from bp_search.construction import structural_report
    _patch_igraph(monkeypatch)
    # In each sector two checks share two qubits -> Hx and Hz each have one 4-cycle.
    H = np.array([[1, 1], [1, 1]], dtype=np.int64)
    rep = structural_report(H, H)
    if rep["n4_x"] is not None:                  # needs scipy
        assert rep["n4_x"] == 1
        assert rep["n4_z"] == 1
    assert rep["girth_hx"] == 4
    assert rep["girth_hz"] == 4
    assert "girth" not in rep                    # the uninformative merged girth must not come back
    if rep["col_deg"] is not None:
        assert rep["col_deg"] == [4, 4]          # each qubit is touched by 2 X + 2 Z checks
    if rep["components"] is not None:
        assert rep["components"] == 1
        assert rep["decomposable"] is False


def test_structural_report_sector_girth_ignores_cross_xz_4cycle(monkeypatch):
    from bp_search.construction import structural_report
    _patch_igraph(monkeypatch)
    # Hx and Hz each have a single check on two qubits, so neither sector has a
    # cycle; wrongly merging both check types into one graph would create the
    # cross-sector 4-cycle X-q0-Z-q1-X. The report must not count it.
    Hx = np.array([[1, 1, 0]], dtype=np.int64)
    Hz = np.array([[1, 1, 0]], dtype=np.int64)
    assert int((Hx @ Hz.T)[0, 0]) == 2            # commutes mod 2 (CSS) and has a cross-sector square
    rep = structural_report(Hx, Hz)
    assert "girth" not in rep
    assert rep["girth_hx"] is None and rep["girth_hz"] is None
    if rep["n4_x"] is not None:
        assert rep["n4_x"] == 0 and rep["n4_z"] == 0


def test_structural_report_sector_girth_six(monkeypatch):
    from bp_search.construction import structural_report
    _patch_igraph(monkeypatch)
    # Three checks and three qubits joined in a ring: each sector's Tanner graph is one 6-cycle.
    H = np.array([[1, 1, 0],
                  [0, 1, 1],
                  [1, 0, 1]], dtype=np.int64)
    rep = structural_report(H, H)
    assert rep["girth_hx"] == 6
    assert rep["girth_hz"] == 6
    if rep["n4_x"] is not None:
        assert rep["n4_x"] == 0 and rep["n4_z"] == 0


def test_structural_report_direct_sum():
    from bp_search.construction import structural_report
    # Block diagonal -> a direct-sum "fake" code with two disconnected components.
    Hx = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int64)
    Hz = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int64)
    rep = structural_report(Hx, Hz)
    if rep["components"] is not None:            # needs scipy
        assert rep["components"] == 2
        assert rep["decomposable"] is True


def test_structural_report_never_raises_on_junk():
    from bp_search.construction import structural_report
    # Empty or degenerate input degrades to None and never raises: structural
    # analysis must not interrupt the evaluation path.
    rep = structural_report(np.zeros((0, 0), dtype=np.int64),
                            np.zeros((0, 0), dtype=np.int64))
    assert isinstance(rep, dict)
    assert "girth_hx" in rep and "girth_hz" in rep and "girth" not in rep


# --------------------------------------------------------------------------- #
# Fixture: an evaluated node with two scored per_t rows                        #
# --------------------------------------------------------------------------- #
def _scored_row(t, n, k, d, G=1.0, gamma=1.0, source="qdistevol_upper"):
    kon = k / n
    s_raw = kon * (d * d) * G
    return {"t": t, "n": n, "k": k, "k_over_n": round(kon, 6),
            "d_probe": d, "G_gain": G, "gamma_novelty": gamma,
            "S_raw": s_raw, "S_score": gamma * s_raw, "d_source": source,
            "overall_weight": 6, "coset_count_D": 4, "scored": True,
            "structural": {"girth_hx": 6, "girth_hz": 6,
                           "n4_x": 0, "n4_z": 0}}


def _node_with_two_rows():
    # Champion = t4 (S=10); t6 has S=7.2. F_family=10, champion_t=4.
    r4 = _scored_row(t=4, n=100, k=10, d=10)    # S = 0.1*100 = 10
    r6 = _scored_row(t=6, n=200, k=10, d=12)    # S = 0.05*144 = 7.2
    # K/LP are per-t facts: if an exact-distance write-back changes the champion,
    # the tags must change with it.
    r4["inspect_summary"] = {
        "t": 4, "normal_flags": {"K": False}, "stab_sizes": {"K": 2},
        "all_K_trivial": False, "degenerate_LP": False,
    }
    r6["inspect_summary"] = {
        "t": 6, "normal_flags": {"K": True}, "stab_sizes": {"K": 1},
        "all_K_trivial": True, "degenerate_LP": True,
    }
    ev = Evaluation(per_t=[r4, r6], F_family=10.0, champion_t=4)
    node = Node(spec={"group_family": "test"},
                tags=["family:test", "non_normal_K", "beyond_LP"],
                evaluation=ev, status="evaluated")
    return node


def _seed(gm, node):
    gm.nodes[node.id] = node
    gm._recompute_archive()


# --------------------------------------------------------------------------- #
# apply_verified_distance (proven-distance write-back)                         #
# --------------------------------------------------------------------------- #
def test_apply_verified_distance_lowers_F_and_repicks_champion():
    gm = GraphManager()
    node = _node_with_two_rows()
    _seed(gm, node)
    assert gm.best_F == 10.0 and node.evaluation.champion_t == 4

    # The exact distance lowers d at t4 from 10 to 6: S(t4)=0.1*36=3.6 < S(t6)=7.2
    # -> the champion switches to t6.
    changed = gm.apply_verified_distance(node.id, 4, 6, d_x=6, d_z=8)
    assert changed is True
    r4 = next(p for p in node.evaluation.per_t if p["t"] == 4)
    assert r4["d_probe"] == 6 and r4["d_source"] == "exact_proven"
    assert abs(r4["S_score"] - 3.6) < 1e-9
    assert abs(node.F - 7.2) < 1e-9               # F_family = max(3.6, 7.2)
    assert node.evaluation.champion_t == 6
    assert "K:trivial" in node.tags and "degenerate_LP" in node.tags
    assert "non_normal_K" not in node.tags and "beyond_LP" not in node.tags
    assert abs(gm.best_F - 7.2) < 1e-9            # archive and best_F are lowered too


def test_scheduler_score_stats_rebuild_after_champion_switch():
    gm = GraphManager()
    node = _node_with_two_rows()
    gm.write_evaluated(node)
    scheduler = Scheduler(gm)
    scheduler.backprop(node)
    assert "non_normal_K" in scheduler.tag_stats
    assert "beyond_LP" in scheduler.tag_stats
    assert scheduler._sched_max == 10.0
    assert scheduler.level_stats["L1"]["best_F"] == 10.0

    assert gm.apply_verified_distance(node.id, 4, 6)
    scheduler.rebuild_score_stats(persist=False)
    assert "K:trivial" in scheduler.tag_stats
    assert "degenerate_LP" in scheduler.tag_stats
    assert "non_normal_K" not in scheduler.tag_stats
    assert "beyond_LP" not in scheduler.tag_stats
    assert scheduler._sched_max == 7.2
    assert scheduler.level_stats["L1"]["best_F"] == 7.2


def test_legacy_rows_still_repick_lp_without_guessing_k():
    gm = GraphManager()
    node = _node_with_two_rows()
    for row in node.evaluation.per_t:
        row.pop("inspect_summary")
        row["degenerated_to_LP"] = row["t"] == 6
    node.tags = ["family:wrong", "non_normal_K", "beyond_LP"]
    _seed(gm, node)

    assert gm.apply_verified_distance(node.id, 4, 6)
    assert "family:test" in node.tags
    assert "degenerate_LP" in node.tags and "beyond_LP" not in node.tags
    # Legacy rows have no per-t K facts: keep the old K tag rather than guess K
    # from LP or from the idea.
    assert "non_normal_K" in node.tags


def test_apply_verified_distance_guards():
    gm = GraphManager()
    node = _node_with_two_rows()
    _seed(gm, node)
    assert gm.apply_verified_distance("no-such-node", 4, 6) is False
    assert gm.apply_verified_distance(node.id, 999, 6) is False  # no such t
    assert gm.apply_verified_distance(node.id, 4, None) is False  # d missing (e.g. k<=0)


def test_distance_writeback_stamps_provenance():
    """Write-backs stamp d_provenance to separate distances inherited with a seed
    from those obtained in this run. Regression test: seed upper bounds reuse the
    escalated/1m d_source labels and were otherwise indistinguishable from the
    same labels produced during the run."""
    gm = GraphManager()
    node = _node_with_two_rows()
    _seed(gm, node)
    # Seeding path: main_loop passes seed_inherited explicitly.
    assert gm.apply_verified_distance(node.id, 4, 6, provenance="seed_inherited")
    r4 = next(p for p in node.evaluation.per_t if p["t"] == 4)
    assert r4["d_provenance"] == "seed_inherited"
    # Verification write-back during the search defaults to in_run.
    assert gm.apply_distance_upper_bound(node.id, 6, 10, "qdistevol_upper_1m")
    r6 = next(p for p in node.evaluation.per_t if p["t"] == 6)
    assert r6["d_provenance"] == "in_run"


# --------------------------------------------------------------------------- #
# Credible distance                                                            #
# --------------------------------------------------------------------------- #
def test_credible_caps_suspicious_upper_bound():
    gm = GraphManager(credible_ratio=1.3)
    # n=100 -> cap = 1.3*10 = 13; d=20 is suspicious (20 > 13).
    upper = _scored_row(t=4, n=100, k=10, d=20)   # S = 0.1*400 = 40
    assert gm._d_reliable(upper) is False
    cred = gm._credible_S(upper)                   # 40 * 13^2 / 20^2 = 16.9
    assert cred < upper["S_score"]
    assert abs(cred - 40.0 * 169.0 / 400.0) < 1e-9


def test_credible_trusts_exact_and_inrange():
    gm = GraphManager(credible_ratio=1.3)
    exact = _scored_row(t=4, n=100, k=10, d=20, source="exact_proven")
    assert gm._d_reliable(exact) is True
    assert gm._credible_S(exact) == exact["S_score"]   # exact distances are not capped
    inrange = _scored_row(t=6, n=200, k=10, d=12)      # 12 <= 1.3*sqrt(200)=18.4
    assert gm._d_reliable(inrange) is True
    assert gm._credible_S(inrange) == inrange["S_score"]


def test_node_brief_carries_structural_and_reliability():
    gm = GraphManager()
    node = _node_with_two_rows()
    _seed(gm, node)
    brief = gm._node_brief(node)
    assert "credible_F" in brief
    champ = brief["champion"]
    assert champ["d_source"] == "qdistevol_upper"
    assert champ["d_reliable"] is True             # d=10 <= 1.3*sqrt(100)=13
    assert champ["structural"] == {
        "girth_hx": 6, "girth_hz": 6, "n4_x": 0, "n4_z": 0}


# --------------------------------------------------------------------------- #
# --resume consistency after a write-back                                      #
# --------------------------------------------------------------------------- #
def test_resume_reflects_writeback(tmp_path):
    gm = GraphManager(run_dir=str(tmp_path))
    node = _node_with_two_rows()
    gm.nodes[node.id] = node
    gm._persist_node(node)                         # initial record (d=10, F=10)
    gm._recompute_archive()
    gm.apply_verified_distance(node.id, 4, 6)      # appends a corrected record (F=7.2) to disk

    gm2 = GraphManager(run_dir=str(tmp_path))
    gm2.load()
    assert gm2.evaluated_count == 1                # two records with the same id count once
    loaded = gm2.nodes[node.id]
    assert loaded.evaluation.champion_t == 6       # last wins = the corrected record
    assert "K:trivial" in loaded.tags and "degenerate_LP" in loaded.tags
    assert abs(gm2.best_F - 7.2) < 1e-9            # archive rebuilt from the final state; no stale 10


def test_best_F_and_elites_use_credible_not_raw():
    """best_F and the elite pool are built from credible_F (inflated d^2 -> cap^2),
    so spurious QDistEvol upper bounds cannot skew them. auto_refine samples
    parents from elite_nodes and the summary reports best_F, so both must use
    the capped d as well."""
    gm = GraphManager(credible_ratio=1.3)
    # Inflated d: n=900, d=60 -> d/sqrt(n)=2.0 > 1.3 (not credible); raw S=(8/900)*3600*2=64
    r = _scored_row(t=39, n=900, k=8, d=60, G=2.0)
    ev = Evaluation(per_t=[r], F_family=r["S_score"], champion_t=39)
    node = Node(spec={"group_family": "Z_12 x Z_t"},
                tags=["family:abelian", "K:trivial"], evaluation=ev, status="evaluated")
    gm.write_evaluated(node, inspect_info={})
    raw, cred = node.F, gm.credible_F(node)
    assert raw > cred > 0.0                        # inflated -> credible is capped (64 -> 27)
    assert abs(gm.best_F - cred) < 1e-9            # best_F uses credible, not raw
    assert gm.best_node_id == node.id
    elite_F = next(f for nid, f in gm.elites.values() if nid == node.id)
    assert abs(elite_F - cred) < 1e-9             # the elite pool also stores credible (what auto_refine samples)


def test_match_parents_ranks_by_credible_not_raw():
    """Parent selection for mutation ranks by credible_F (inflated d^2 capped at
    cap^2). Otherwise a code with an inflated QDistEvol upper bound would be
    preferred as a parent on its raw F, bypassing the credibility cap."""
    gm = GraphManager(credible_ratio=1.3)

    def _mk(d, G):
        r = _scored_row(t=4, n=900, k=8, d=d, G=G)
        ev = Evaluation(per_t=[r], F_family=r["S_score"], champion_t=4)
        node = Node(spec={"group_family": "test"},
                    tags=["family:test", "K:trivial"],
                    evaluation=ev, status="evaluated")
        gm.write_evaluated(node, inspect_info={})
        return node

    honest = _mk(d=35, G=3.0)     # d=35 is in the trusted range (<=1.3*sqrt(900)=39): raw=credible=32.67
    inflated = _mk(d=78, G=1.0)   # d=78 (d/sqrt(n)=2.6, inflated): raw=54.08 but credible capped to 13.52

    assert inflated.F > honest.F                              # raw F: the inflated code is higher
    assert gm.credible_F(honest) > gm.credible_F(inflated)    # credible F: the honest code is higher

    ranked = gm.match_parents({}, k=2)                        # ranked by credible: honest code first
    assert [n.id for n in ranked] == [honest.id, inflated.id]

    # score_range also filters on credible: with >40 neither credible score
    # qualifies -> empty (on raw F the inflated code, raw=54, would slip in).
    assert gm.match_parents({"score_range": ">40"}, k=2) == []
