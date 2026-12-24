"""Search-quality metrics of the controlled comparison (Methods, Fig. 2, Supplementary Table S1).

    python analysis/comparison_metrics.py --pair runs/complete_42 runs/simplified_42 \
        [--pair runs/complete_43 runs/simplified_43 ...] [--out comparison_metrics.json]

For each run directory (written by run_search.py):

* the trajectory uses every candidate's FIRST stored record in nodes.jsonl, i.e. its first
  ordinary-budget evaluation (later records of the same node carry high-budget updates);
* q_w(b) is the best capped score (Eq. proxy-score, d~ = min(d_ub, 1.3 sqrt n)) over all
  scored representatives of overall weight w among the seeds and the first b candidates;
* g(b) = (1/5) sum_{w=6}^{10} [q_w(b) - q_w(0)] / q_w(0) and M = mean of g(b) over b = 1..B;
* a record is a candidate whose first evaluation raises q_w in at least one weight class; it is
  attributed to the researcher council or curator if the candidate was produced for a task
  proposed by that agent, to a descendant of a proposal if its nearest proposal ancestor has that
  source, and otherwise to automatic refinement;
* cost is the sum of the terminal per-call cost records in agent_logs/; elapsed time comes from
  summary.json.

For each pair the script also reports
* the first candidate at which the complete system's g(b) reaches the simplified system's final
  g(B), with the complete system's model cost (calls whose agent log was last written before that
  candidate was created) and elapsed time up to that candidate (for a resumed run, the
  interruption between its last candidate and the resumption is excluded);
* the share of proposed tasks among the complete system's candidates and, from the complete
  system's first proposed task onwards, the fraction of proposed tasks, of automatic refinements in
  the complete system and of automatic refinements in the simplified system that set a record.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bp_search.score_policy import credible_score  # noqa: E402

WEIGHTS = tuple(range(6, 11))
CREDIBLE_RATIO = 1.3
TOL = 1e-6          # relative tolerance: float-noise re-finds of the same code are not records


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _utc(stamp: str) -> float:
    return dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=dt.timezone.utc).timestamp()


def _call_costs(run: Path) -> list[tuple[float, float]]:
    """(cost, log mtime) of every agent call; cost from the terminal result event, else
    from the llm_calls record."""
    calls = {c["call_id"]: c for c in _jsonl(run / "llm_calls.jsonl")}
    out = []
    for log in sorted((run / "agent_logs").glob("*.jsonl")):
        call_id = log.stem.removeprefix("agent_")
        results = [e for e in _jsonl(log) if e.get("type") == "result"]
        if results:
            cost = float(results[-1].get("total_cost_usd") or 0.0)
        else:
            cost = float(calls.get(call_id, {}).get("cost_usd") or 0.0)
        out.append((cost, log.stat().st_mtime))
    return out


def analyse(run: Path) -> dict:
    first: dict[str, dict] = {}
    for node in _jsonl(run / "nodes.jsonl"):
        first.setdefault(node["id"], node)
    state = json.loads((run / "scheduler_state.json").read_text(encoding="utf-8"))
    ideas = state.get("ideas", {})
    parents = {i: list(n.get("parent_ids") or []) for i, n in first.items()}

    def origin(node_id: str) -> str:
        node = first[node_id]
        if node["task_kind"] == "idea":
            return ideas[node["idea_id"]]["source"] + "_proposal"
        seen, frontier = set(), list(parents[node_id])
        while frontier:                        # breadth first: nearest proposal decides
            sources, nxt = set(), []
            for q in frontier:
                if q in seen or q not in first:
                    continue
                seen.add(q)
                if first[q]["task_kind"] == "idea":
                    sources.add(ideas[first[q]["idea_id"]]["source"])
                else:
                    nxt += parents.get(q, [])
            if sources:
                return "descendant_of_" + "+".join(sorted(sources)) + "_proposal"
            frontier = nxt
        return "automatic_refinement"

    best = {w: 0.0 for w in WEIGHTS}
    seeds = None
    trajectory, records, candidates = [], [], []
    b = 0
    for node_id, node in first.items():
        is_seed = node["task_kind"] == "seed"
        if not is_seed and seeds is None:
            seeds = dict(best)
            if min(seeds.values()) <= 0:
                raise ValueError(f"{run}: some weight class has no scored seed")
        if not is_seed:
            b += 1
        raised = set()
        rows = [r for r in (node.get("evaluation") or {}).get("per_t", []) if r.get("scored")]
        for row in rows:
            w = row.get("overall_weight")
            if w not in best:
                continue
            value = credible_score(row, CREDIBLE_RATIO, 0.0)
            if value > best[w] * (1 + TOL):
                if not is_seed:
                    raised.add(w)
                best[w] = value
        if is_seed:
            continue
        gain = sum(best[w] / seeds[w] - 1 for w in WEIGHTS) / len(WEIGHTS)
        trajectory.append(gain)
        candidates.append({"candidate": b, "task": node["task_kind"],
                           "created_at": float(node.get("created_at") or 0.0)})
        if raised:
            records.append({"candidate": b, "node": node_id, "weights": sorted(raised),
                            "origin": origin(node_id)})
    start = _utc(json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))["created_utc"]) \
        if (run / "run_manifest.json").is_file() else candidates[0]["created_at"]
    resumes = [_utc(r["resumed_utc"]) for r in _jsonl(run / "resume_log.jsonl")]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    costs = _call_costs(run)
    return {
        "run": str(run),
        "candidates": b,
        "seed_scores": seeds,
        "final_best": best,
        "M": sum(trajectory) / len(trajectory),
        "final_gain": trajectory[-1],
        "trajectory": trajectory,
        "records": records,
        "tasks": [c["task"] for c in candidates],
        "created_at": [c["created_at"] for c in candidates],
        "start": start,
        "resumes": resumes,
        "cost_usd": sum(c for c, _ in costs),
        "call_costs": costs,
        "elapsed_s": (summary.get("completion") or {}).get("elapsed_seconds"),
    }


def _elapsed_until(result: dict, index: int) -> float:
    """Running time from the start to candidate `index` (1-based), excluding interruptions."""
    t = result["created_at"][index - 1]
    elapsed, segment_start = 0.0, result["start"]
    for resumed in sorted(result["resumes"]):
        if resumed >= t:
            break
        last = max(c for c in result["created_at"] if c < resumed)
        elapsed += last - segment_start
        segment_start = resumed
    return elapsed + (t - segment_start)


def compare(c: dict, s: dict) -> dict:
    reach = next((i + 1 for i, g in enumerate(c["trajectory"]) if g >= s["final_gain"] - 1e-12), None)
    pair = {"M_ratio": c["M"] / s["M"], "complete_reaches_simplified_final_gain_at": reach,
            "simplified_total_cost_usd": s["cost_usd"], "simplified_elapsed_s": s["elapsed_s"]}
    if reach:
        t = c["created_at"][reach - 1]
        pair["complete_cost_usd_at_match"] = sum(cost for cost, m in c["call_costs"] if m <= t)
        pair["complete_elapsed_s_at_match"] = _elapsed_until(c, reach)
    first = next((i + 1 for i, task in enumerate(c["tasks"]) if task == "idea"), None)
    pair["first_proposed_task_at"] = first
    if first:
        def after(result, kind):
            return sum(1 for i, task in enumerate(result["tasks"], 1) if i >= first and task == kind)

        def hits(result, pred):
            return sum(1 for r in result["records"] if r["candidate"] >= first and pred(r))

        pair["thereafter"] = {
            "proposed_tasks": (hits(c, lambda r: r["origin"].endswith("_proposal")
                                    and not r["origin"].startswith("descendant")),
                               after(c, "idea")),
            "complete_automatic_refinements": (hits(c, lambda r: r["origin"] == "automatic_refinement"
                                                    or r["origin"].startswith("descendant")),
                                               after(c, "auto_refine")),
            "simplified_automatic_refinements": (hits(s, lambda r: True), after(s, "auto_refine")),
        }
    return pair


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--pair", nargs=2, action="append", required=True,
                    metavar=("COMPLETE_RUN", "SIMPLIFIED_RUN"))
    ap.add_argument("--out", default=None, help="write all results as JSON")
    args = ap.parse_args()
    out, totals = [], {"candidates": 0, "proposed": 0, "records": 0, "by_origin": {},
                       "thereafter": {}}
    for complete_dir, simple_dir in args.pair:
        c, s = analyse(Path(complete_dir)), analyse(Path(simple_dir))
        pair = compare(c, s)
        out.append({"complete": c, "simplified": s, **pair})
        print(f"{complete_dir} vs {simple_dir}")
        print(f"  M {c['M']:.2f} vs {s['M']:.2f} (ratio {pair['M_ratio']:.2f}); final gain "
              f"{100 * c['final_gain']:.0f}% vs {100 * s['final_gain']:.0f}%")
        n_direct = sum(not r["origin"].startswith(("descendant", "automatic")) for r in c["records"])
        n_desc = sum(r["origin"].startswith("descendant") for r in c["records"])
        print(f"  records {len(c['records'])} ({n_direct + n_desc} from proposals or their descendants) "
              f"vs {len(s['records'])}")
        for w in WEIGHTS:
            print(f"  w{w}: seed {c['seed_scores'][w]:.4f}  final {c['final_best'][w]:.2f} "
                  f"vs {s['final_best'][w]:.2f}")
        print(f"  cost ${c['cost_usd']:.0f} vs ${s['cost_usd']:.0f}; elapsed "
              f"{c['elapsed_s'] / 3600:.1f} h vs {s['elapsed_s'] / 3600:.1f} h")
        if pair.get("complete_reaches_simplified_final_gain_at"):
            print(f"  complete reaches the simplified final gain at candidate "
                  f"{pair['complete_reaches_simplified_final_gain_at']}, after "
                  f"{100 * pair['complete_cost_usd_at_match'] / s['cost_usd']:.0f}% of the simplified "
                  f"total cost and {100 * pair['complete_elapsed_s_at_match'] / s['elapsed_s']:.0f}% of "
                  f"its elapsed time")
        totals["candidates"] += c["candidates"]
        totals["proposed"] += sum(t == "idea" for t in c["tasks"])
        totals["records"] += len(c["records"])
        for r in c["records"]:
            totals["by_origin"][r["origin"]] = totals["by_origin"].get(r["origin"], 0) + 1
        for key, (hit, n) in pair.get("thereafter", {}).items():
            h0, n0 = totals["thereafter"].get(key, (0, 0))
            totals["thereafter"][key] = (h0 + hit, n0 + n)
    if len(args.pair) > 1 or totals["candidates"]:
        print("complete system, all pairs:")
        print(f"  proposed tasks {totals['proposed']}/{totals['candidates']} "
              f"({100 * totals['proposed'] / totals['candidates']:.0f}% of candidates); "
              f"{totals['records']} records by origin {totals['by_origin']}")
        for key, (hit, n) in totals["thereafter"].items():
            print(f"  from the first proposed task on, {key}: {hit}/{n} set a record "
                  f"({100 * hit / n:.1f}%)")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
