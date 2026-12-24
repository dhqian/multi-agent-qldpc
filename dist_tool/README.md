# Distance tools

Three standalone scripts for one CSS code at a time. A code is `codes/<code_id>.npz` with binary arrays `Hx`
and `Hz` (`python scripts/import_data_package.py <data repository>` copies the codes of the paper here). Every
script checkpoints its work and resumes after an interruption; options are set in the `CONFIG` block at the top
of each script or on the command line (`compute_distance.py` and `compute_distance_units.py` also accept a
`--config` JSON file). Run the scripts from this directory (`cd dist_tool`): `codes/` and the output folders are
relative to it.

## `compute_distance_qdist.py`: high-budget upper bounds

```bash
python compute_distance_qdist.py node-538291e3fec9_t7
```

Runs QDistEvol (package `codedistance`) independently in the X and Z sectors with four seeds each,
`iterCount` 1e6 and `genCount` 1e4 per run (Methods, "Agent-directed distance verification"). Every returned
logical operator is checked by binary linear algebra before it can lower the bound. Output in
`qdist_results/<code_id>/`: one result per run, `result.json` (the validated upper bound over all runs),
`witness.json` (the lightest validated logical operator), the checkpoint and log, and `evidence/`.

## `compute_distance.py`: MILP certification with all 2k subproblems

```bash
python compute_distance.py node-538291e3fec9_t7 --config my_config.json
```

For a code with k logical qubits the script chooses bases of X- and Z-type logical generators and solves one
mixed-integer minimization per generator in the opposite sector with Gurobi (Methods, "Post-search MILP
distance certification"): minimize the weight of a vector that commutes with the checks and anticommutes with
the generator. The distance is the smallest optimum over the 2k subproblems. A validated QDistEvol result
(`qdist_result_path` in the config, the `result.json` above) supplies upper-bound cutoffs and MIP starts.
Output in `results/<code_id>/`: `checkpoint.jsonl` (one record per subproblem), `distances.jsonl`,
`witness.json`, the log, and `evidence/`, a self-contained bundle with inputs, configuration, solver logs and
hashes. `python dist_tool/compute_distance.py --verify-evidence results/<code_id>/evidence` re-checks a bundle
without Gurobi.

## `compute_distance_units.py`: symmetry-reduced certificates

```bash
python compute_distance_units.py node-538291e3fec9_t7 --qdist qdist_results/node-538291e3fec9_t7/result.json --plan
python compute_distance_units.py node-538291e3fec9_t7 --qdist qdist_results/node-538291e3fec9_t7/result.json --workers 4 --threads 6
python compute_distance_units.py --verify-evidence results_units/node-538291e3fec9_t7/evidence
```

Proves d >= D, where D is the weight of the lightest validated witness, with only the subproblems that the
code's symmetries require. Qubit permutations that preserve both check matrices map logical operators to
logical operators of the same weight, an X/Z swap makes the two sectors equivalent, and an all-ones check
combination makes every logical even. Each selected subproblem is solved with the cap weight <= D - 1 (D - 2
with parity); INFEASIBLE for all of them, together with the exactly checked spanning condition, certifies
d = D. `--plan` prints the selected subproblems without solving; `--verify-evidence` checks the permutations,
every solver record against its log, the spanning argument and the witness without Gurobi. The certificates of
the paper are in `02_distance_evidence/` of the data repository (see its README).

Requirements: the search environment (`requirements.txt` and `requirements-extra.txt`, which include
`codedistance` and `numba` for QDistEvol) plus `gurobipy` and a Gurobi licence for the MILP scripts.
