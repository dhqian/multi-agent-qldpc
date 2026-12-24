# Circuit-level benchmark

Memory experiments under uniform circuit-level depolarizing noise (Methods, "Circuit construction and
simulation"; Extended Data Fig. 2, Supplementary Tables S3-S5).

- One simulation per logical basis: data qubits are prepared in the X or Z basis, followed by r = d rounds of
  syndrome extraction and a final data measurement. Every row of Hx and Hz, including dependent rows, has its
  own reset-and-measure ancilla; X checks use ancilla-to-data CNOTs, Z checks data-to-ancilla CNOTs.
- CNOT schedules (`smt_schedule.py`) solve the scheduling constraints of Zhang et al. (no qubit in two gates at
  once, every Tanner edge exactly once, compatible order for overlapping X and Z checks) with OR-Tools CP-SAT,
  minimizing the depth. The frozen schedules of the five codes of the paper are in `schedules/` (seven CNOT
  layers per round each); they are keyed by the matrix hash and re-validated on load.
- Noise: DEPOLARIZE1(p) after preparation and before measurement, DEPOLARIZE2(p) after every CNOT; the `idle`
  protocol adds DEPOLARIZE1(0.1p) on idle qubits in every CNOT layer.
- Decoding (`persistent_cpu.py`): Stim detector error models, each basis decoded on its own memory-basis
  detectors with min-sum BP (100 iterations, parallel, scaling 0.625) followed by LSD-0 (`main`, `idle`) or
  OSD-0 (`crosscheck`), using `ldpc`. Workers are persistent processes with one decoder thread each; every
  decoder output is checked to reproduce its syndrome.
- Stopping: 500,000 trials or at least 500 block failures per task, checked after batches.

## Protocols and codes

| Protocol | p | Decoder | Idle noise |
|---|---|---|---|
| `protocols/main.json` | 0.003, 0.004, 0.005, 0.006, 0.007 | BP-LSD-0 | none |
| `protocols/crosscheck.json` | 0.004 | BP-OSD-0 | none |
| `protocols/idle.json` | 0.004, 0.005 | BP-LSD-0 | 0.1p |

Codes (matrices in `../dist_tool/codes/`, distances = rounds): `node-538291e3fec9_t7` [[378,22,18]],
`node-def082ab1f55_t6` [[360,20,18]], `node-d75cf070e752_t1` [[378,24,16]], and the literature references
`gt_340` [[340,16,18]] (generalized toric code, Liang et al.) and `bb_288` [[288,12,18]] (Bravyi et al.).

The protocols pin `ldpc==2.3.7`, `stim==1.15.0` and `sinter==1.15.0` and refuse other versions; use a
separate environment (`requirements-decoding.txt`).

## Usage

```bash
python circuit_level_benchmark/run_pipeline.py node-538291e3fec9_t7 \
    --protocol circuit_level_benchmark/protocols/main.json --distance 18 --skip-code-capacity
python circuit_level_benchmark/run_pipeline.py node-d75cf070e752_t1 \
    --protocol circuit_level_benchmark/protocols/main.json --distance 16 --skip-code-capacity --workers 32
```

`--workers`, `--batch-size`, `--max-shots` and `--max-errors` override the Monte Carlo settings (the paper used
94 workers per machine). Results go to `circuit_level_benchmark/results/<protocol_id>/<code_id>/`: the
generated Stim circuits, per-basis and pooled counts (`circuit_level_results.csv/.json`), the pooled per-round
rates with intervals (`circuit_level_combined.csv`), a plot, the effective protocol and a run manifest. A
new code needs a schedule first:

```bash
python circuit_level_benchmark/smt_schedule.py <code_id> --workers 16
```

The circuits, counts and settings of the paper are in `05_decoding_data/` of the data repository; each Stim
circuit there is identical to the one this code generates from the same matrices and schedule.
