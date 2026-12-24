# Multi-agent discovery of finite-length quantum LDPC codes

Code for the paper *Multi-agent discovery of finite-length quantum LDPC codes* by Dongheng Qian and Tianyi Li
(preprint: [arXiv:2608.08996](https://arxiv.org/abs/2608.08996)).

The repository contains

* the multi-agent search framework: researcher council, curator, workers, persistent memory, deterministic
  evaluator, MAP-Elites archive and scheduler (`bp_search/`, `qec_score/`, `families/`);
* the configurations of the controlled comparison and of a discovery campaign (`configs/`), and the script
  that computes the search-quality metrics of the comparison (`analysis/`);
* the post-search tools: high-budget QDistEvol upper bounds and MILP distance certification (`dist_tool/`),
  code-capacity simulations (`logical_error_benchmark/`) and circuit-level simulations
  (`circuit_level_benchmark/`).

The reported codes, distance certificates, literature benchmark dataset, decoding counts, circuits and figure
source data are in the data repository, [doi:10.5281/zenodo.23284869](https://doi.org/10.5281/zenodo.23284869).

## Repository layout

| Path | Contents |
|---|---|
| `run_search.py` | Command-line entry point of the search |
| `configs/` | `comparison_complete.toml`, `comparison_simplified.toml` (the two frozen arms of the controlled comparison) and `discovery.toml` (discovery campaign) |
| `config.toml` | Fixed evaluator protocol shared by all candidates (overall-weight limit, ordinary QDistEvol budget, deduplication) |
| `bp_search/` | The framework: main loop (`main_loop.py`), agents and prompts (`llm/`), agent tools (`agent_tools.py`, `skills.py`), graph, archive and persistent memory (`graph_manager.py`, `models.py`), scheduler (`scheduler.py`), sandbox, repair and evaluator (`sandbox.py`, `repair.py`, `construction.py`, `evaluator.py`), scoring (`score_policy.py`, `distance_escalation.py`), high-budget verification (`qdist_verification.py`), seeds (`seeds.py`, `seeds_public.py`) and the run manifest (`run_manifest.py`) |
| `qec_score/` | GF(2) linear algebra, groups and lifted-product constructions, overall weight, QDistEvol distance probe, BLISS deduplication |
| `families/` | Group-construction toolkit used by candidate programs, with annotated example families |
| `analysis/` | `comparison_metrics.py`: g(b), M, record events and their origins, cost at the matching point (Fig. 2, Supplementary Table S1); `pseudo_threshold.py`: code-capacity pseudo-thresholds (Extended Data Table 2) |
| `dist_tool/` | `compute_distance_qdist.py` (1e6-iteration QDistEvol upper bounds), `compute_distance.py` (per-logical MILP, Gurobi), `compute_distance_units.py` (symmetry-reduced MILP certificates); `codes/` holds the five codes of the circuit-level simulations |
| `logical_error_benchmark/` | Code-capacity simulation (`run_benchmark.py`) and a validator against published reference curves (`validate_paper.py`) |
| `circuit_level_benchmark/` | Memory circuits, CNOT schedules (`smt_schedule.py`, frozen schedules in `schedules/`), Monte Carlo with BP-LSD/BP-OSD decoding (`persistent_cpu.py`), and the protocols of the paper (`protocols/main.json`, `crosscheck.json`, `idle.json`) |
| `refs/` | Offline reference papers that the curator and researchers may read; `fetch_refs.py` downloads them (they are not redistributed) |
| `scripts/` | `import_data_package.py` copies the code matrices of the data repository into `dist_tool/codes/` |
| `tests/` and `*/tests/` | Offline test suites (no model calls) |

## Installation

Requirements: Python 3.12 on Linux.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-extra.txt
```

`requirements.txt` pins the versions of the comparison runs; a formal comparison run refuses to start with
other versions. On Linux the curator's and researchers' sandboxed shell additionally needs `bwrap` and `socat`
(for example `apt install bubblewrap socat`). The agents run through the Claude Agent SDK and its bundled Claude
Code CLI, which need an Anthropic API key:

```bash
export ANTHROPIC_API_KEY=...
export EXA_API_KEY=...        # optional, discovery configuration only (Exa web search for researchers)
python refs/fetch_refs.py     # optional: offline papers for the curator and researchers
python refs/extract_pdfs.py   # needs PyMuPDF
```

The distance tools run in the search environment; MILP certification additionally needs Gurobi
(`pip install gurobipy`) and a Gurobi licence. The decoding simulations need their own environment, because the
circuit-level protocols of the paper pin `ldpc==2.3.7`, `stim==1.15.0` and `sinter==1.15.0` while the search
uses `ldpc==2.4.1`:

```bash
python3.12 -m venv .venv-decoding && source .venv-decoding/bin/activate
pip install -r requirements-decoding.txt
```

## Tests

```bash
pytest                                                     # search environment: tests/, about 1 min
pytest logical_error_benchmark/tests circuit_level_benchmark/tests   # decoding environment
```

All tests are offline and make no model calls. Two tests need `bwrap` and `socat` on `PATH`, and two tests in
`tests/test_ratelimit_breaker.py` are Linux-only.

## Running the search

Controlled comparison (Methods, "Controlled full-system comparison"): one paired run consists of the complete
and the simplified system with the same scheduler seed. The paper used the seeds 42, 43 and 44.

```bash
python run_search.py --config configs/comparison_complete.toml   --set rng_seed=42 --run-dir runs/complete_42
python run_search.py --config configs/comparison_simplified.toml --set rng_seed=42 --run-dir runs/simplified_42
python analysis/comparison_metrics.py --pair runs/complete_42 runs/simplified_42
```

The two configuration files differ only in `campaign` and `experiment_mode`. Before a comparison run starts,
`bp_search/run_manifest.py` checks every protocol value, the SHA-256 of the configuration file and the package
versions, and writes an immutable `run_manifest.json`; formal runs cannot be resumed or modified with `--set`
(other than `rng_seed`). Each run evaluates 300 new candidates after the five public seeds. In the paper a run
took 44–74 h and USD 510–810 of model usage (Supplementary Table S1). The configurations use 12 scoring
processes and up to 3 × 8 processes for high-budget distance verification, so a machine with at least 36 cores
is recommended.

Discovery campaign (long budget, web access for the curator and researchers):

```bash
python run_search.py --config configs/discovery.toml --run-dir runs/discovery
python run_search.py --config configs/discovery.toml --run-dir runs/discovery --resume
```

A run directory contains the candidate graph (`nodes.jsonl`, `matrices/`), families, lessons, scheduler
state, the high-budget verification records, the full agent transcripts (`agent_logs/`, `llm_calls.jsonl`)
and `summary.json`. Model sampling is not deterministic, so a rerun reproduces the protocol, not the exact
trajectory of the paper; all deterministic parts (seed evaluation, scoring, scheduling for a given candidate
history) are reproducible.

Models (Methods): the curator and the researcher council use Claude Fable 5 (`claude-fable-5`), the worker uses
Claude Sonnet 5 (`claude-sonnet-5`); both are set in the configuration files.

## Post-search evaluation

Codes are read from `dist_tool/codes/<code_id>.npz` (arrays `Hx`, `Hz`). To use the codes of the paper, download
the data repository and run `python scripts/import_data_package.py <path to the unpacked data repository>`.

* Distance tools, run from `dist_tool/` (`cd dist_tool`):
  * high-budget upper bound (eight QDistEvol runs with `iterCount` 1e6 and `genCount` 1e4):
    `python compute_distance_qdist.py <code_id>`
  * MILP certification with all 2k per-logical subproblems: `python compute_distance.py <code_id>`
  * symmetry-reduced MILP certificate, and verification of a certificate without Gurobi:
    `python compute_distance_units.py <code_id> --qdist qdist_results/<code_id>/result.json` and
    `python compute_distance_units.py --verify-evidence <evidence dir>`
* Code-capacity simulation (min-sum BP + OSD-CS order 4, p = 0.02-0.10, up to 1e6 shots or 10,000 block
  errors): `python logical_error_benchmark/run_benchmark.py <code_id>`
* Circuit-level simulation (r = d rounds, BP-LSD-0 on memory-basis detectors, p = 0.003-0.007):
  `python circuit_level_benchmark/run_pipeline.py node-538291e3fec9_t7 --protocol circuit_level_benchmark/protocols/main.json --distance 18 --skip-code-capacity`
  (likewise `crosscheck.json` and `idle.json`; the frozen schedules of the five codes are used automatically)

See the README files in `dist_tool/`, `logical_error_benchmark/` and `circuit_level_benchmark/` for options and
output formats.

## Correspondence with the Methods

| Methods subsection | Code |
|---|---|
| Agent roles and execution | `bp_search/llm/` (`worker.py`, `curator.py`, `council.py`, `prompts.py`, `agent_client.py`), `bp_search/agent_tools.py`, `bp_search/skills.py` |
| Persistent memory: lessons, anti-lessons and their confidence | `bp_search/models.py`, `bp_search/graph_manager.py`, `bp_search/llm/curator.py` |
| Deterministic evaluation and family score | `bp_search/repair.py`, `bp_search/sandbox.py`, `bp_search/construction.py`, `bp_search/evaluator.py`, `bp_search/score_policy.py`, `bp_search/distance_escalation.py`, `qec_score/` |
| Archive, scheduling and feedback | `bp_search/graph_manager.py`, `bp_search/scheduler.py` |
| Agent-directed distance verification | `bp_search/qdist_verification.py`, `dist_tool/compute_distance_qdist.py` |
| Controlled full-system comparison | `configs/comparison_*.toml`, `bp_search/run_manifest.py`, `analysis/comparison_metrics.py` |
| Post-search MILP distance certification | `dist_tool/compute_distance.py`, `dist_tool/compute_distance_units.py` |
| Code-capacity simulations | `logical_error_benchmark/run_benchmark.py`, `analysis/pseudo_threshold.py` |
| Circuit construction and simulation | `circuit_level_benchmark/` |

## Licence

MIT licence (`LICENSE`).
