# Phase 2D: one-time holdout scoring run, execution report

**Executed once, 26 Dec 2026, at the approved commit `9f0bfb47f9c46288a0e3afc4af056c3b51ccda3f`.** Exit status **0**. The model loaded once, and scoring completed.

Nothing was retrained, refitted or tuned. No threshold, population, protocol or metric was changed. This was not a rerun.

## 1. Pre-execution conditions (all met)

| Condition | Evidence |
|---|---|
| Approved commit checked out in a fresh detached worktree | `/tmp/p2d_run`; `git rev-parse HEAD` = `9f0bfb47f9c46288a0e3afc4af056c3b51ccda3f`; worktree clean |
| Script SHA-256 | `cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674` |
| Protocol v1.0 | marker present; SHA-256 `c93f55618e9f37c8e00490dabd302f2d986dfc21cd2dabb62788e50764bdb480` |
| No ledger markers | `/home/claude/results/holdout_phase2d` absent before the run; no `phase_2d_scoring_started_*` file anywhere |
| No `__pycache__` folders | `find scripts tests -name __pycache__` printed nothing |
| Bytecode guard | `-B -X pycache_prefix=<new empty folder>` |
| Interpreter | the execution interpreter, Python 3.13.18, LightGBM 4.7.0 distribution |
| `BUSWISE_RESULTS` | unset |
| `--reviewed-commit` | `9f0bfb47f9c46288a0e3afc4af056c3b51ccda3f` |

The command, exactly as in the execution instructions, is recorded in full in `phase_2d_execution_run.log`.

## 2. Run

- Started 10:07:15 UTC. Wall time 530 s.
- Exit status 0. stderr was empty.
- **Ledger** (copied unchanged to `ledger/`):
  - one started marker, written after the preflight;
  - one `model_loaded` note;
  - one finished record.
- **Outputs** in `/home/claude/results/holdout_phase2d/scoring/`:
  - both prediction parquets, preserved in results/ and not copied into git;
  - the metrics JSON;
  - the metrics CSV;
  - the run record;
  - the outputs SHA-256 list.

The output hashes are those in `phase_2d_outputs_sha256.csv`:

| File | SHA-256 |
|---|---|
| phase_2d_predictions_primary.parquet | cdfdb839859925fa503444ad640178e294514153923b991571e5918b5e78b879 |
| phase_2d_predictions_sensitivity.parquet | fc0e7137c2f06446ef600d642b045a9bb874b24b329ad4b5c527c102e25dbd05 |
| phase_2d_holdout_metrics.json | 849977af6716052023b80784bc0f27156b42e19a7ec858f90c7ec5db350fab9c |
| phase_2d_holdout_metrics_long.csv | b24201c49caa72f76a29bd516d98065a9bc9775120954067ef1ff0b6aa4c60fd |
| phase_2d_run_record.json | 584e6f69e3e9723aaae9e95d7814122cb82b3ab04abfefe56e82e72d2a7b0337 |

## 3. Post-run integrity verification: 54 of 54 checks pass

`scripts/holdout_2c/evaluation/phase_2d_postrun_verify.py` reads only the outputs and the frozen inputs, and does not load the model. Results are in `phase_2d_postrun_verification.json`. It verified the following.

**Files and hashes**
- Every output hash matches the outputs list, the run record and the ledger record.
- There are exactly six output files, and no `.partial` folder remains.

**Run record**
- All preflight checks passed.
- The model loaded after the preflight finished, with 790 trees and the feature names matching.
- Git head is the approved commit, and the script hash matches.
- Every input was unchanged after the run, and the frozen manifests and raw files were re-verified.
- LightGBM was imported from the installed distribution.
- This is not a rerun.

**Each prediction file (primary and sensitivity)**
- 3,302,804 rows, with unique IDs and the same IDs and bounds as the labels.
- Subgroup counts 1,582,097 / 729,732 / 649,981 / 340,994 / 3,350 / 16 / 1,452 and the six date counts equal the frozen counts.
- `ha_init` comes from its own feature file (primary features with cap 2026-12-18; alternative features with cap 2026-12-03).
- `pred_model = max(exp(log(ha_init)+raw), 1)` and `pred_ha = max(ha_init, 1)` hold exactly, and the violations recompute.
- All predictions are finite and at least 1.

**Metrics**
- Every overall, subgroup and breakdown metric recomputes exactly with the frozen `interval_metrics`.
- The bootstrap used B = 2,000, seed 2026, and 2,247 route clusters.

**Separation and labelling**
- Sensitivity is labelled as such, with its own feature hash, and kept separate from the primary result.
- The context is labelled as not holdout.
- The long CSV agrees with the JSON.

## 4. Pre-declared results (protocol §3, reported in full; nothing selected)

Metrics: `phase_2a_common.interval_metrics`. Mean violation is in seconds; coverage is the share of labels whose interval contains the prediction. Bootstrap: paired, by route, B = 2,000, seed 2026, 95 % intervals.

### A–C. Primary: all 3,302,804 labels, history cap 2026-12-18

| | Mean violation (s) | 95 % CI | Coverage | 95 % CI |
|---|---:|---|---:|---|
| Frozen Phase 2B LightGBM | 6.626 | 6.458 – 6.795 | 0.8022 | 0.7999 – 0.8044 |
| Historical-average reference | 7.261 | 7.079 – 7.443 | 0.8130 | 0.8105 – 0.8155 |
| Paired difference, model − HA | −0.635 | −0.664 – −0.606 | −0.0108 | −0.0115 – −0.0101 |

The model's mean violation was below the reference's in 100 % of the 2,000 resamples. Its coverage was lower, with a paired interval that excludes 0.

### D. Required subgroups (primary)

| Subgroup | n | Model mean violation | Model coverage | HA mean violation | HA coverage |
|---|---:|---:|---:|---:|---:|
| strong_attachment | 1,582,097 | 6.451 | 0.8060 | 7.047 | 0.8179 |
| acceptable_with_caution | 729,732 | 6.032 | 0.8050 | 6.622 | 0.8149 |
| partial_run | 649,981 | 7.354 | 0.7960 | 7.991 | 0.8087 |
| ambiguous_attachment | 340,994 | 7.321 | 0.7907 | 8.227 | 0.7942 |
| non-positive geometry | 3,350 | 0.021 | 0.9952 | 0.005 | 0.9952 |
| of which upper ≤ 0 | 16 | 4.336 | 0.0000 | 1.000 | 0.0000 |
| unseen segment history | 1,452 | 45.065 | 0.6453 | 52.583 | 0.6632 |

The breakdowns by date, quality tier, route confidence, HA level, hour and non-positive lower bound are in `phase_2d_holdout_metrics.json` and `phase_2d_holdout_metrics_long.csv`.

### F. Sensitivity (history cap 2026-12-03; sensitivity analysis only, not the primary result)

| | Mean violation (s) | Coverage |
|---|---:|---:|
| Model | 6.711 (95 % CI 6.540 – 6.882) | 0.8014 |
| HA | 7.461 | 0.8082 |
| Paired difference, model − HA | −0.750 (−0.783 – −0.719) | −0.0068 (−0.0075 – −0.0061) |

The context section of the metrics file (protocol 3G) holds the Phase 2B validation and historical-benchmark figures. They are labelled as not holdout.

## 5. Preserved

- **Ledger:** `/home/claude/results/holdout_phase2d/`, with a copy in `ledger/` here. It holds the started marker, the model-loaded note and the finished record.
- **Prediction parquets:** in `/home/claude/results/holdout_phase2d/scoring/`, with their hashes above.
- **This approval is used up.** The ledger now contains a finished record, so the script refuses any further run.
