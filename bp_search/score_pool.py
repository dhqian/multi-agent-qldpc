"""Scoring process pool: runs score_css_code (including QDistEvol) in persistent
worker processes.

Why processes rather than threads:
    QDistEvol (codedistance package) is numba njit code without nogil, so it holds
    the GIL and threads would run serially. Multiple processes avoid the GIL.

Why a persistent pool rather than a new process per job:
    Those njit functions have no cache=True (no on-disk cache), so every new process
    recompiles them on first use. A persistent pool compiles once per worker and then
    reuses the compiled code for hundreds or thousands of codes.

Why the start method is chosen explicitly:
    The main process is multi-threaded (the ThreadPoolExecutor of main_loop). Forking
    a multi-threaded process on Linux risks fork+threads deadlocks, so Linux uses
    forkserver (forks from a clean single-threaded server process) and Windows uses
    spawn, independent of the default of any Python version.

Only the archive-independent heavy computation runs in the pool
(score_css_code(..., archive=None) returns S_raw, d_probe, G). Novelty gamma,
fingerprints and archive.add stay in the main process and run in order (see evaluator).

Note: spawn/forkserver import the entry module in the child, so the program entry
point must have an `if __name__ == "__main__":` guard (run_search.py does); otherwise
the children would rerun the entry code.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

# Placeholder returned when a pool worker crashes or raises
# (evaluator._finalize_score treats status != ok as S=0)
_ERR = {"status": "error", "S": 0.0, "S_raw": 0.0}


def _score_task(npz_path: str, cfg, name: str,
                verify_cfg=None, credible_ratio: float = 0.0) -> dict:
    """Run in a pool worker: only the archive-independent heavy computation
    (QDistEvol + BP-OSD).

    archive=None gives gamma = 1 and S = S_raw; the main process applies novelty
    afterwards, in order. With verify_cfg/credible_ratio set, a row with d/sqrt(n)
    above the threshold has its distance rerun with the heavier budget and S
    recomputed inside this subprocess (QDistEvol holds the GIL, so escalation must
    happen in the process that computes it, not in the main thread).
    """
    from bp_search.sandbox import load_matrices
    from qec_score.scoring import score_css_code
    Hx, Hz = load_matrices(npz_path)
    result = score_css_code(Hx, Hz, cfg=cfg, name=name, verbose=False, archive=None)
    if verify_cfg is not None and credible_ratio and credible_ratio > 0:
        from bp_search.distance_escalation import maybe_escalate_distance
        result = maybe_escalate_distance(Hx, Hz, result, verify_cfg, credible_ratio)
    return result


def _warmup_task() -> bool:
    """Minimal scoring run that triggers numba compilation and ldpc loading: the
    [[4,2,2]] code (k=2>0, so the distance probe runs).

    The distance probe (QDistEvol, the main compilation cost) runs before decoding,
    so QDistEvol is compiled even if decoding fails. All exceptions are swallowed:
    warm-up is only an optimisation and does not affect correctness.
    """
    try:
        import numpy as np
        from qec_score.config import Config
        from qec_score.scoring import score_css_code
        H = np.array([[1, 1, 1, 1]], dtype=np.uint8)   # [[4,2,2]], Hx·Hzᵀ=0
        cfg = Config(N=1, cd_qdistevol_iters=1, cd_qdistevol_gencount=1)
        score_css_code(H, H, cfg=cfg, name="_warmup", verbose=False, archive=None)
    except Exception:
        pass
    return True


def _pick_context():
    """Windows -> spawn; Unix -> forkserver (safe for a multi-threaded parent), else spawn."""
    import multiprocessing as mp
    if sys.platform.startswith("win"):
        return mp.get_context("spawn")
    try:
        return mp.get_context("forkserver")
    except ValueError:                       # not supported on this platform
        return mp.get_context("spawn")


class ScorePool:
    """Persistent scoring process pool. map() returns results in input order; an
    exception in one task gives a placeholder error dict; a crash of the whole pool
    (BrokenProcessPool) rebuilds it and the current batch falls back to in-process
    scoring.

    With workers<=1 no pool is created and scoring runs in-process (tests, debugging,
    single core). task_fn can be injected (default _score_task); it must be a picklable
    module-level function (spawn/forkserver).
    """

    def __init__(self, workers: int, warmup: bool = True, task_fn=None):
        self.workers = max(1, int(workers))
        self._task_fn = task_fn or _score_task
        self._ctx = None
        self._ex = None
        if self.workers <= 1:
            self.start_method = "inprocess"
            return
        # One thread per scoring process (children inherit this environment), so BLAS
        # threads of different processes do not compete for cores.
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        self._ctx = _pick_context()
        self.start_method = self._ctx.get_start_method()
        self._ex = self._make_executor()
        if warmup:
            self._warmup()

    # ------------------------------------------------------------------ #
    def map(self, jobs: list[tuple]) -> list[dict]:
        """jobs: [(npz_path, cfg, name), ...]. Returns one result dict per job, in input order."""
        if not jobs:
            return []
        if self._ex is None:
            return [self._run_local(j) for j in jobs]
        try:
            futs = [self._ex.submit(self._task_fn, *j) for j in jobs]
        except BrokenProcessPool:
            self._recreate()
            return [self._run_local(j) for j in jobs]

        out: list[dict] = []
        broken = False
        for i, fut in enumerate(futs):
            if broken:                       # pool broken: score the remaining jobs in-process
                out.append(self._run_local(jobs[i]))
                continue
            try:
                out.append(fut.result())
            except BrokenProcessPool:
                broken = True
                out.append(self._run_local(jobs[i]))
            except Exception as e:           # single-task failure: does not affect the others
                out.append({**_ERR, "reason": f"score_task: {e}"})
        if broken:
            self._recreate()
        return out

    def shutdown(self) -> None:
        if self._ex is not None:
            try:
                self._ex.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            self._ex = None

    # ------------------------------------------------------------------ #
    def _make_executor(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=self.workers, mp_context=self._ctx)

    def _recreate(self) -> None:
        try:
            if self._ex is not None:
                self._ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        try:
            self._ex = self._make_executor()
        except Exception:
            self._ex = None                  # cannot rebuild: stay on the in-process fallback

    def _run_local(self, job: tuple) -> dict:
        try:
            return self._task_fn(*job)
        except Exception as e:
            return {**_ERR, "reason": f"score_local: {e}"}

    def _warmup(self) -> None:
        """Warm-up: submit 2 x workers warm-up tasks so that every worker starts and
        compiles once. Best effort; no exception affects later scoring."""
        try:
            futs = [self._ex.submit(_warmup_task) for _ in range(self.workers * 2)]
            for f in futs:
                try:
                    f.result()
                except Exception:
                    pass
        except Exception:
            pass
