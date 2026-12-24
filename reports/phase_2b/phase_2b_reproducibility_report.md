# Phase 2B — Reproducibility report

## Result in one line

With the pinned configuration, LightGBM training in this project is **byte-reproducible across separate processes**:

| Fit | Size | Result |
|---|---|---|
| Final model, refitted twice in separate processes with different `PYTHONHASHSEED` | 7,541,596 rows, 790 rounds | Identical SHA-256 model files: `7369136956eb…208d` |
| Historical-benchmark predictions from those two models | 2,373,076 values | Identical |
| Smoke test, two separate processes | 1.1 M rows, 60 rounds | Identical models (`8c7d1c03…1393`) and validation predictions |

## Pinned configuration

| Setting | Value | Why |
|---|---|---|
| LightGBM version | 4.7.0, asserted at runtime (`lgb_params` raises otherwise) | Histogram code and default parameters change between versions |
| `force_row_wise` | true | Phase 2A audit: LightGBM's auto mode picks row-wise or col-wise from CPU timing. For the interval objective the two modes give different models (up to 3.59 s per row at full length). Pinning removes that choice. |
| `deterministic` | true | Makes LightGBM's parallel reductions deterministic for a fixed thread count |
| `num_threads` | 2 (the machine's cores) | Floating-point summation order depends on the thread count |
| `seed` | 2026 | Bagging and feature-fraction draws |
| `verbose` | 1 | Shows LightGBM's own messages. With `force_row_wise` set, LightGBM prints no mode line, so the parameter record in each `result.json` is the evidence of the mode. |
| Row order | Global ascending `rid` (same as Phase 2A's loader) | Bagging draws depend on row positions |
| Python hash seed | Varied on purpose (1 / 12345 / 4242 / 7 / 99) | Shows that results do not depend on it |

Environment (from `phase_2b_preflight.json`): Python 3.13.18, numpy 2.5.3, pandas 3.0.5, pyarrow 26.0.1, lightgbm 4.7.0, scipy 1.18.1, numba 0.68.1. Linux x86_64, 2 CPUs, 8 GB RAM.

## What still varies, and by how much

**Row removal shifts the bagging draws.** E0 and E1 differ by only 17 removed training rows: the non-positive-upper labels, out of 3,922,022. LightGBM bagging draws by row position, so removing any row changes every later draw.

| Experiment | Best iteration | Validation mean violation |
|---|---|---|
| E0 | 517 | 6.3556 s |
| E1 | 419 | 6.3641 s |

The 0.0085 s gap is resampling noise, not an effect of the 17 rows. That matches the Phase 2A audit, where excluding those rows changed no metric beyond the fourth decimal. Differences below about 0.01–0.02 s between experiments therefore cannot be read as real. That is why the selection rule declares a 0.02 s tie band in advance.

**Route code relabelling has no effect.** E1 used the Phase 2A all-partition route dictionary. E2_cat uses a training-only dictionary that assigns different integer codes. Their model files differ only in the category labels. Their validation predictions are bit-identical (prediction SHA `5117f57e…` for both). LightGBM's categorical splits do not depend on code values. Routes that appear in the Phase 2A dictionary but have no training rows behave exactly like the reserved unseen code.

**Phase 2A runs cannot be reproduced exactly.** They used the auto histogram mode with logging switched off, so their mode cannot be recovered. This is unchanged from the Phase 2A audit.

## Fingerprints

All fingerprints are SHA-256.

| Artefact | Fingerprint |
|---|---|
| Frozen model (`final/refit_A/model.txt`, same as `refit_B`) | `7369136956eb8e02f72aba6977dd0b7be3735107bc46e4498bdd9355415d208d` |
| Freeze record (`final/phase_2b_freeze_record.json`) | `4cacc43ee2b4568b458830f5c7693263afc38889c501255d81854fb034dace4e` |
| Historical-benchmark prediction file | `645916306f8781e2392cec6f002b466a2a586faaaf1c418ba550745718431826` |
| Historical-benchmark prediction values (float64 bytes) | `829cab3d21101222f3febedcf3c103e7258cc3b9174204f44a2076e22babf9f9` |
| Config 2b.2 | `a23107f66310f65663e35c1c7cb1346ec954f50c94e833e216bb228c3f320f53` |

Per-experiment model and prediction fingerprints are listed in `phase_2b_model_comparison.csv`. Every file is listed in `phase_2b_manifest_sha256.csv`.

## How to re-run

```
python scripts/modelling_2b/phase_2b_run.py    --work <W>/.cache/p2a --out <R>/modelling_phase2b/experiments --plan all
python scripts/modelling_2b/phase_2b_select.py --out <R>/modelling_phase2b/experiments --tables <R>/modelling_phase2b/tables
python scripts/modelling_2b/phase_2b_freeze.py --work <W>/.cache/p2a --exp ... --tables ... --out <R>/modelling_phase2b/final --p2a-preds <R>/modelling_phase2a/artifacts/test_predictions_core.parquet
```

The driver skips any experiment that already has a `result.json`. Delete an experiment's folder to re-run it.

On this 2-CPU machine the runs took:

| Step | Time each |
|---|---|
| 50% experiment | 8–12 min |
| 75% experiment | 19 min |
| 100% experiment | 25 min |
| Final refit | 19–20 min |

## Limits

- The determinism claim covers one machine type, one thread count and one LightGBM build. A different CPU instruction set, thread count or LightGBM version may give a different but equally valid model. That is why the version is asserted and the fingerprints are recorded.
- The feature tables reused from Phase 2A were checked by hash at preflight. They were not rebuilt in Phase 2B.
