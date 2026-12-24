"""Sandbox client: runs a candidate's single-module or split (family + components) program in a subprocess.

Isolation: separate process + kill on timeout + RLIMIT_AS memory cap + group-order cap +
stdout/stderr capture. generate_src is LLM-written code and is never exec'd in the main
process.

(Note: this is not a security-boundary sandbox; there is no network/filesystem allow-list.
A production deployment can replace the runner with a container; the protocol is unchanged.)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid


class SandboxError(Exception):
    pass


class Sandbox:
    def __init__(self, timeout_s: float = 120.0, mem_mb: int = 2048,
                 group_order_cap: int = 2000, scratch_root: str | None = None):
        self.timeout_s = timeout_s
        self.mem_mb = mem_mb
        self.group_order_cap = group_order_cap
        self.scratch_root = scratch_root

    def run(self, src: str | None, requests: list[dict],
            keep_dir: str | None = None, *,
            family_src: str | None = None,
            components_src: str | None = None) -> list[dict]:
        """Run a batch of requests and return one result per request (same length as requests).

        If keep_dir is not None, the matrix npz files are written to a unique subdirectory
        of it and kept (unique so that parallel tasks do not overwrite each other's
        job/result files). Otherwise the directory is deleted afterwards (the npz paths of
        generate requests are then invalid and only the report fields remain).
        """
        if keep_dir is not None:
            keep_root = os.path.abspath(keep_dir)
            os.makedirs(keep_root, exist_ok=True)
            out_dir = tempfile.mkdtemp(prefix="job_", dir=keep_root)
        else:
            out_dir = tempfile.mkdtemp(
                prefix=f"bp_sandbox_{uuid.uuid4().hex[:8]}_",
                dir=self.scratch_root)
        out_dir = os.path.abspath(out_dir)
        job = {
            "src": src or "",
            "requests": requests,
            "out_dir": out_dir,
            "mem_mb": self.mem_mb,
            "group_order_cap": self.group_order_cap,
        }
        if family_src is not None or components_src is not None:
            job["family_src"] = family_src or ""
            job["components_src"] = components_src or ""
        job_path = os.path.join(out_dir, "job.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False)

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cmd = [sys.executable, "-m", "bp_search._sandbox_runner", job_path]
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": out_dir,
            "PYTHONPATH": root,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        try:
            proc = subprocess.run(
                cmd, cwd=out_dir, env=env, timeout=self.timeout_s,
                capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            if keep_dir is None:
                shutil.rmtree(out_dir, ignore_errors=True)
            return [{"ok": False, "error": f"timeout: exceeded {self.timeout_s}s"}
                    for _ in requests]

        result_path = os.path.join(out_dir, "result.json")
        if not os.path.exists(result_path):
            err = (proc.stderr or "")[-1500:] or f"runner exit {proc.returncode}"
            if keep_dir is None:
                shutil.rmtree(out_dir, ignore_errors=True)
            return [{"ok": False, "error": f"runner_crash: {err}"}
                    for _ in requests]

        with open(result_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        results = payload.get("results") or []
        # Pad to the request count (error entries if the runner crashed midway)
        while len(results) < len(requests):
            results.append({"ok": False, "error": "runner_incomplete"})
        if keep_dir is None:
            shutil.rmtree(out_dir, ignore_errors=True)
        return results

    # ---- convenience wrappers ------------------------------------------- #
    def meta(self, src: str | None, *, family_src: str | None = None,
             components_src: str | None = None) -> dict:
        return self.run(
            src, [{"op": "meta"}], family_src=family_src,
            components_src=components_src)[0]

    def inspect(self, src: str | None, ts: list[int], *,
                family_src: str | None = None,
                components_src: str | None = None) -> list[dict]:
        return self.run(
            src, [{"op": "inspect", "t": t} for t in ts],
            family_src=family_src, components_src=components_src)

    def generate(self, src: str | None, ts: list[int], keep_dir: str, *,
                 family_src: str | None = None,
                 components_src: str | None = None) -> list[dict]:
        return self.run(
            src, [{"op": "generate", "t": t} for t in ts],
            keep_dir=keep_dir, family_src=family_src,
            components_src=components_src)

    def inspect_family(self, family_src: str, ts: list[int]) -> list[dict]:
        return self.run(
            None, [{"op": "family_inspect", "t": t} for t in ts],
            family_src=family_src)


def load_matrices(npz_path: str):
    import numpy as np
    with np.load(npz_path) as data:
        return data["Hx"].astype("uint8"), data["Hz"].astype("uint8")
