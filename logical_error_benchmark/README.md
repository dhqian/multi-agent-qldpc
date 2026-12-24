# Code-capacity benchmark

`run_benchmark.py` simulates one CSS code under code-capacity depolarizing noise with the protocol of the
paper (Methods, "Code-capacity simulations"):

- each data qubit receives I, X, Y or Z with probabilities 1 - p, p/3, p/3, p/3;
- the X and Z sectors are decoded independently by `ldpc.BpOsdDecoder` with prior 2p/3: minimum-sum belief
  propagation, parallel schedule, scaling factor 1.0, 5,000 iterations, then combination-sweep OSD of order 4;
- a shot fails if either residual is a nontrivial logical operator (residual stabilizers count as success);
- p = 0.02, 0.03, ..., 0.10; at most 10^6 shots per point, stopping early after exactly 10,000 block errors;
  the bivariate-bicycle references [[144,12,12]], [[288,12,18]] and [[360,12,<=24]] use 10^6 shots throughout.

Reported quantities: the block error rate p_block and the per-logical rate
epsilon_L = 1 - (1 - p_block)^(1/k), with exact Clopper-Pearson intervals for fixed-shot points and exact
negative-binomial intervals for adaptively stopped points; zero-failure points are reported as upper limits.

## Usage

```bash
python logical_error_benchmark/run_benchmark.py --list                     # codes in dist_tool/codes
python logical_error_benchmark/run_benchmark.py node-538291e3fec9_t7       # target plus the BB references
python logical_error_benchmark/run_benchmark.py node-538291e3fec9_t7 --no-benchmarks
python logical_error_benchmark/run_benchmark.py --benchmarks-only --benchmark bb_144
python logical_error_benchmark/run_benchmark.py node-538291e3fec9_t7 --shots 1000   # quick check
```

All defaults are in the `CONFIG` dictionary at the top of the script; `--shots`, `--max-failures`, `--workers`,
`--batch-size` and `--results-dir` override them. Results go to `logical_error_benchmark/results/`: a CSV and a
JSON file with counts, rates and intervals per (code, p), the protocol and its hash, package versions, and a
plot. Point results are cached by matrix contents, protocol and decoder version, so an interrupted run resumes
from the same random stream.

`validate_paper.py <logical_error_results.json>` compares a completed run of the three BB references with the
reference counts digitized from Fig. 3(b) of arXiv:2606.24808v1 (two-sided Fisher exact tests with Holm
correction); it checks the matrices and the complete protocol first.

The counts of the paper are in `05_decoding_data/code_capacity_counts.csv` of the data repository, with the
protocol and package versions in `code_capacity_protocol.json`.
