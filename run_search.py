#!/usr/bin/env python
"""Multi-agent qLDPC code search: main-loop command line.

LLM backend: claude_agent (tool-using agents through the Claude Agent SDK; needs
claude-agent-sdk, its bundled Claude Code CLI and ANTHROPIC_API_KEY).

Usage:
    # controlled comparison, one paired run (rng_seed 42, 43 or 44)
    python run_search.py --config configs/comparison_complete.toml --set rng_seed=42 --run-dir runs/complete_42
    python run_search.py --config configs/comparison_simplified.toml --set rng_seed=42 --run-dir runs/simplified_42

    # discovery campaign
    python run_search.py --config configs/discovery.toml --run-dir runs/discovery

    # quick smoke profile (cheap scoring + small window; still needs agent credentials)
    python run_search.py --config configs/discovery.toml --demo --run-dir runs/smoke

    # resume an interrupted non-formal run
    python run_search.py --config configs/discovery.toml --run-dir runs/discovery --resume

    # override any configuration field
    python run_search.py --config configs/discovery.toml --set max_candidates=50 --set parallelism=2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bp_search.config import SearchConfig  # noqa: E402


def parse_override(s: str) -> tuple[str, object]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"--set requires the form key=value: {s!r}")
    key, raw = s.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


def _campaign_label(cfg: SearchConfig) -> str:
    from bp_search.run_manifest import formal_campaign
    return formal_campaign(cfg).capitalize()


def main(argv=None) -> int:
    # Windows consoles default to a legacy code page (e.g. GBK): LLM output (idea titles,
    # lessons, specs) may contain characters it cannot encode, and a UnicodeEncodeError in
    # print would abort the whole search. Use errors="replace" on stdout/stderr
    # (events.log / *.jsonl still store the real characters as UTF-8).
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(
        description="Automated search for balanced-product (BP) code families (bp_search)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage:", 1)[-1])
    ap.add_argument("--config", default="configs/discovery.toml",
                    help="search configuration TOML (default configs/discovery.toml)")
    ap.add_argument("--run-dir", default=None,
                    help="run directory (default runs/<timestamp>)")
    ap.add_argument("--resume", action="store_true",
                    help="restore graph/queue/statistics from run-dir and continue")
    ap.add_argument("--demo", action="store_true",
                    help="quick smoke profile: small window + cheap scoring + small budget"
                         " (scores not comparable with the full protocol)")
    ap.add_argument("--budget", type=int, default=None,
                    help="override max_candidates")
    ap.add_argument("--parallelism", type=int, default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE", help="override any SearchConfig field"
                    " (value parsed as JSON, e.g. --set n_window=[400,900])")
    args = ap.parse_args(argv)

    if os.path.exists(args.config):
        cfg = SearchConfig.from_toml(args.config)
    else:
        print(f"[warn] config file {args.config} not found; using built-in defaults")
        cfg = SearchConfig()

    if args.demo:
        cfg.demo_profile()
    if args.budget is not None:
        cfg.max_candidates = args.budget
    if args.parallelism is not None:
        cfg.parallelism = args.parallelism
    for item in args.overrides:
        key, value = parse_override(item)
        cfg.apply_overrides({key: value})

    if cfg.formal_one_shot:
        campaign = _campaign_label(cfg)
        override_keys = [parse_override(item)[0] for item in args.overrides]
        if args.demo or args.budget is not None or args.parallelism is not None:
            print(f"[error] formal {campaign} arm: --demo, --budget and --parallelism "
                  "are forbidden; the frozen configuration must be used.")
            return 2
        disallowed = [key for key in override_keys if key != "rng_seed"]
        if disallowed:
            print(f"[error] formal {campaign} arm: only --set rng_seed=<seed> is allowed, "
                  "to select a preregistered paired seed (42/43/44); "
                  f"rejected overrides: {disallowed}")
            return 2
    if cfg.formal_one_shot and args.resume:
        campaign = _campaign_label(cfg)
        print(f"[error] formal {campaign} arm is a single complete run; --resume is "
              "forbidden. An interrupted run is marked invalid and rerun in a fresh "
              "directory.")
        return 2

    # full scoring needs heavy dependencies; check them up front for a clear error message
    if cfg.scoring_backend == "full":
        try:
            import ldpc  # noqa: F401
            import codedistance  # noqa: F401
        except ImportError as e:
            print(f"[error] scoring_backend=full requires the search environment"
                  f" (pip install -r requirements.txt -r requirements-extra.txt): missing {e.name}\n"
                  f"        to smoke-test the pipeline, use --demo (cheap scoring)")
            return 2

    # SearchRun always applies exact BLISS deduplication to every scored candidate; it never
    # falls back to WL hashing.
    try:
        import igraph  # noqa: F401  (python-igraph, BLISS backend)
    except ImportError:
        print("[error] the search requires python-igraph (exact BLISS isomorphism "
              "dedup of every candidate).\n"
              "        install: pip install python-igraph"
              " (or conda env create -f environment.yml).")
        return 2

    run_dir = args.run_dir or os.path.join(
        "runs", time.strftime("%Y%m%d_%H%M%S"))
    if cfg.formal_one_shot:
        campaign = _campaign_label(cfg)
        from bp_search.run_manifest import write_immutable_manifest
        try:
            manifest_path = write_immutable_manifest(
                cfg, run_dir, config_path=args.config,
                invocation={
                    "config": str(args.config), "run_dir": str(run_dir),
                    "demo": bool(args.demo), "budget": args.budget,
                    "parallelism": args.parallelism,
                    "override_keys": [parse_override(item)[0]
                                      for item in args.overrides],
                })
        except (ValueError, OSError) as exc:
            print(f"[error] {campaign} pre-run check failed: {exc}")
            return 2
        print(f"{campaign} immutable manifest: {manifest_path}")
    from bp_search.main_loop import SearchRun
    run = SearchRun(cfg, run_dir, resume=args.resume)
    summary = run.run()

    print("\n========== Summary ==========")
    print(f"candidates processed: {summary['evaluated_count']}")
    print(f"best_F: {summary['best_F']:.6f}  "
          f"(backend={summary['scoring_backend']})")
    if summary.get("best_node"):
        bn = summary["best_node"]
        print(f"best candidate: {bn['id']}  {bn['spec_summary']}")
        if bn.get("champion"):
            print(f"  champion: {bn['champion']}")
    print(f"MAP-Elites niches: {len(summary['map_elites'])}")
    print(f"lessons: {len(summary['lessons'])} entries")
    print(f"output directory: {run_dir}/")
    if cfg.formal_one_shot and not summary.get("completion", {}).get(
            "normal_completion", False):
        print("[error] this formal run did not reach normal completion; it must not "
              "enter the controlled comparison.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
