# Phase 2A audit — LightGBM determinism probe

**Question.** Run A and rerun B produced different interval-objective LightGBM models. The best iteration of grid point 0 was 458 in run A and 427 in run B; final test predictions differed by up to 673 s on single rows; aggregate metrics differed by at most 0.016 s. The Phase 2A report called histogram nondeterminism the "likely" cause. This probe tests that claim.

**Data.** Training and validation data only; the test set was not scored.
- A fixed sample of 1,956,491 training rows (whole runs; the run-hash rule `hash(run) % 1000 < 250` applied within the Phase 2A 50% LightGBM sample).
- All 2,208,681 validation rows, used only to measure prediction differences.

**Model setup.** The frozen Phase 2A settings: learning rate 0.1, 63 leaves, feature and bagging fraction 0.8, seed 2026, and the same features, init score and AFT objective (σ 0.25).
- Experiment 1 used 60 rounds per fit.
- Experiment 2 used early stopping on validation mean violation, up to 1,000 rounds.

**Procedure.** Every fit ran in its own Python process, so automatic choices are made afresh each time. Model identity was measured by the SHA-256 of `model_to_string()` with the parameter block and the custom-objective memory address removed, so it reflects the trees only.

**Commands**

- Prepare: `python scripts/audit/phase_2a_determinism_probe.py --stage prepare --work <p2a work> --data <p2a_det>/data.npz`
- Experiment 1: `python scripts/audit/phase_2a_determinism_probe.py --stage drive --data <p2a_det>/data.npz --out <p2a_det>`
- Experiment 2: `python scripts/audit/phase_2a_determinism_probe.py --stage amplify --data <p2a_det>/data.npz --out <p2a_det>`

**Raw results:** `determinism_runs.json` and `determinism_amplify.json`, in the work cache and copied next to this file.

## Experiment 1: 5 configurations × 2 objectives × 3 replicates

The three replicates of each configuration are:
- (a) `PYTHONHASHSEED=101`, idle machine;
- (b) `PYTHONHASHSEED=202`, idle machine;
- (c) `PYTHONHASHSEED=101` with a competing CPU-bound process (simulating run A, whose grid point 0 ran while the NNKF job used the CPU).

| Configuration | Interval objective: distinct models across 3 replicates | L1 objective: distinct models | Histogram mode LightGBM auto-chose |
|---|---|---|---|
| As in Phase 2A: auto mode, 2 threads, `deterministic=true` | 1 | 1 | interval: row-wise ×3; L1: row, row, **col under load** |
| `force_row_wise`, 2 threads, deterministic | 1 | 1 | forced |
| `force_col_wise`, 2 threads, deterministic | 1 | 1 | forced |
| auto mode, 1 thread, deterministic | 1 | 1 | interval: row ×3; L1: row, row, **col under load** |
| auto mode, 2 threads, `deterministic=false` | **2** | 1 | interval: row, row, **col under load**; L1: **col**, row, row |

**Findings**

1. **`PYTHONHASHSEED` has no effect.** Replicates (a) and (b) are byte-identical in every configuration.
2. **The automatic histogram mode depends on timing.** LightGBM's row-wise/col-wise choice changed between replicates in 4 of the 18 auto-mode runs, three of them under CPU load. One flip, for L1 with `deterministic=false`, happened on an idle machine.
3. **The mode changes the interval-objective model.**
   - `force_row_wise` and `force_col_wise` give different interval-objective models (hashes `19575b4b…` vs `6d6df576…`).
   - The L1 model is identical in every configuration. Its gradients are ±1, so per-bin sums are exact in floating point and the order of summation does not matter.
   - The interval objective's real-valued gradients make bin sums depend on accumulation order.
4. **With the mode, thread count and `deterministic=true` pinned, fits are byte-identical** across processes, hash seeds and CPU load, for both objectives.
5. **`deterministic=false` adds a second source of variation:** a different model in the same mode (`e8accede…` vs `19575b4b…`).
6. **Thread count is part of the accumulation order.** Auto mode with 1 thread produced the same interval model as forced col-wise with 2 threads (`6d6df576…`), even though it reported row-wise.

At 60 rounds the cross-mode prediction differences are tiny: at most 1.2e-10 s, with identical validation mean violation (6.505824 s).

## Experiment 2: full-length early-stopped fits

| Fit | Best iteration | Validation mean violation | Max difference from row-wise, per row |
|---|---|---|---|
| `force_row_wise` | 217 | 6.4226690 s | 0 |
| `force_col_wise` | 217 | 6.4226758 s | **3.59 s** |
| `force_row_wise`, repeated in a new process | 217 | 6.4226690 s | 0 (byte-identical model) |

**Finding:** differences that start near 1e-10 s grow over hundreds of boosting rounds to seconds on single rows. On this sample the early-stopping iteration did not move. On the full Phase 2A selection run it did move (458 vs 427), which explains why run A vs B per-row differences were larger (up to 673 s).

## Conclusion

**Demonstrated:**
- the automatic histogram mode is chosen by timing and can flip under CPU load;
- for the interval objective, a mode flip changes the model and, after full training, single predictions by seconds;
- pinning the mode removes the variation.

**Not demonstrated:** that run A's grid point 0 actually ran in a different mode from run B's. Both ran with `verbose=-1`, so the chosen mode was never logged. The explanation is consistent with every observation (run A shared the CPU with the NNKF job, run B did not), but it is not proven for those two runs.

**Ruled out:** hash seeds, data differences (all 104 feature and history files were byte-identical between the runs), and nondeterminism within a process.

## Recommended configuration for Phase 2B

```json
"lightgbm": { "fixed": { "deterministic": true, "force_row_wise": true, "num_threads": 2, "seed": 2026, "verbose": 1 } }
```

Use `verbose: 1`, or at least log the chosen mode and the LightGBM version. Pin the LightGBM version (4.7.0 here) and keep the thread count fixed. Then reruns on the same machine are expected to be byte-identical, as shown for both objectives here.

Across different CPUs or library builds, exact equality is not guaranteed. The documented tolerance there is: aggregate test metrics within 0.02 s of mean violation and 0.1 percentage points of coverage, which is the largest run A vs B difference observed, rounded up. Single-row predictions may differ by seconds.

The frozen Phase 2A models are not changed by this recommendation.
