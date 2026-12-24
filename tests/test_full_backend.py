"""Integration test of the full scoring backend (complete qec_score protocol).

Needs ldpc + codedistance; the whole module is skipped if they are missing.
Uses a small N and a small block-length window and only checks the pipeline wiring
(Evaluator -> score_css_code), not the score values.
"""
import pytest

pytest.importorskip("ldpc")
pytest.importorskip("codedistance")

from bp_search.evaluator import EvalSettings, Evaluator, make_archive
from bp_search.repair import Repair
from bp_search.sandbox import Sandbox
from bp_search.seeds import seed_bp_dihedral

pytestmark = [pytest.mark.heavy, pytest.mark.slow]


def test_full_scoring_pipeline(tmp_path):
    from qec_score.config import Config
    eval_cfg = Config()
    eval_cfg.N = 60                     # smoke-test-sized Monte Carlo
    eval_cfg.P = [0.05]
    eval_cfg.cd_qdistevol_iters = 300
    eval_cfg.cd_qdistevol_gencount = 40

    sandbox = Sandbox(timeout_s=180, mem_mb=2048, group_order_cap=800)
    settings = EvalSettings(n_window=(40, 120), t_min=4, t_max=24,
                            K_rate=1, scoring_backend="full")
    archive = make_archive(eval_cfg=eval_cfg)
    ev = Evaluator(settings, sandbox, eval_cfg=eval_cfg, archive=archive,
                   matrices_dir=str(tmp_path))

    node = seed_bp_dihedral((40, 120))
    repair = Repair(sandbox, t_min=4, t_max=24)
    r = repair.check(node.spec, node.generate_src)
    assert r.passed, r.notes

    result = ev.run(node, repair_probes=r.probes, valid_t_hint=r.valid_t_hint)
    assert result.failure_reason is None
    assert result.F_family > 0
    scored = [p for p in result.per_t if p.get("scored")]
    assert scored[0]["d_probe"] is not None and scored[0]["d_probe"] >= 1
    assert scored[0]["G_gain"] is not None
    assert scored[0]["tanner_fingerprint"] is None
    assert scored[0]["tanner_canonical_hash"]
    # Distance-source label and structural fingerprint: the real full-backend
    # evaluation path must fill both into per_t
    assert scored[0]["d_source"] == "qdistevol_upper"
    assert isinstance(scored[0]["structural"], dict)
    structural = scored[0]["structural"]
    assert "girth_hx" in structural and "girth_hz" in structural
    assert "n4_x" in structural and "n4_z" in structural
    assert "girth" not in structural
