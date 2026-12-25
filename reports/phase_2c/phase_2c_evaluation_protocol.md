# BusWise — One-time holdout evaluation protocol

**Protocol version 1.0 (frozen).** Written on 25 Dec 2026 in Phase 2C (review corrections), **before the frozen model is loaded**. The decisions in §2 were set by the independent reviewer (ChatGPT) in the Phase 2C review brief. This document records them together with the exact files, code paths and report structure.

The protocol is committed to git and its SHA-256 is listed in `phase_2c_manifest_sha256.csv`. Any change needs a new version number, the reason, and the statement that no holdout model output had been seen. The scoring step starts only after ChatGPT's explicit approval.

## 1. What is evaluated

| Item | Fixed value |
|---|---|
| Model | Frozen Phase 2B LightGBM interval model `results/modelling_phase2b/final/refit_A/model.txt`, SHA-256 `7369136956eb8e02f72aba6977dd0b7be3735107bc46e4498bdd9355415d208d`, 790 rounds, no route feature |
| Model inputs | The 27 features in the frozen order: the `feature_names=` line of the model file, which equals `phase_2b_train.BASE_FEATURES` and the freeze record. Matrix = `rows[feature_names].to_numpy(np.float32)`. No other column, and no segment code, is passed. |
| Prediction | `pred = max(exp(log(ha_init) + raw_score), 1.0)`, exactly as `phase_2b_train.predict` (init score = frozen HA segment × hour chain) |
| Labels | `results/holdout_phase2c/tables/phase_2c_holdout_labels.parquet`, SHA-256 `41c77fb0568c5464e637c755efc1157ad9abacc150fc73260b9c7bd268a00b1b`. 3,302,804 passage-to-passage intervals, 18–23 Dec 2026. |
| Features (primary) | `holdout_feature_rows_primary.parquet`, SHA-256 `3fcea8a6971b9dc963147e4f87a4c84a8a357f1dc1928823e9bf6c2f47a7e5bf`. Joined to labels one-to-one by `holdout_rid`. |
| Features (sensitivity only) | `holdout_feature_rows_alternative.parquet`, SHA-256 `f48a3875093f90428ee2207904dff2410553984b4de7839f8915273d259d04c8` |

Before the model is loaded, the scoring step re-verifies every hash above and those of this protocol, the raw holdout files and the frozen Phase 1.3 manifests. It stops on any mismatch.

## 2. Decisions

1. **Primary history cutoff.** Primary history cutoff = **2026-12-18**: historical labels through 17 Dec, under the frozen past-only rule "tables from dates < min(d, cap), cap = first evaluated date". The **2026-12-03** alternative is reported as a **sensitivity analysis only**. It is never used to choose a result, and it is computed and reported whatever it shows.
2. **Primary label population.** Primary label population = **all passage-to-passage labels** (3,302,804), as in the Phase 2A test definition. This includes:
   - ambiguous (`ambiguous_attachment`) and partial (`partial_run`) runs;
   - labels with a non-positive lower bound;
   - the 3,350 labels on non-positive geometry (`flag_nonpositive_segment_length`), including the 16 with upper ≤ 0;
   - the 1,452 labels on segments unseen in the frozen rows (`segment_unseen_in_frozen_rows`).

   All flags are kept, and **no row is removed after model output is seen.** The Phase 2B excluded-label policy (upper ≤ 0 out of the training likelihood) concerns training only. In evaluation these rows are scored like every other row, as in the Phase 2A and 2B test definitions.
3. **Unseen segments.** These are kept with the verified frozen fallback: no segment history (NaN quantiles, zero counts), HA init on the pace level. They are reported separately.
4. **Metric.** The exact Phase 2B validation and test implementation, `phase_2a_common.interval_metrics(pred, lower, upper)`. Primary: `mean_violation_s` (violation = max(lower − pred, 0, pred − upper)) and `coverage`, reported separately and never combined. The remaining fields of that function are secondary. No new primary metric is introduced.

## 3. Reported results (all computed in one run, all reported)

**A. Primary.** The frozen model on the full population with the primary features: every field of `interval_metrics`.

**B. Reference.** The frozen historical-average baseline on the same rows and the same history. This is `phase_2a_models.ha_predict` with the chain segment × hour → segment → pace and minimum count 3, i.e. the model's own init score. It is reported for context; it is **not** a model choice.

**C. Uncertainty.** A paired cluster bootstrap over routes, using `phase_2a_final_audit.route_bootstrap` with B = 2,000 and seed 2026 (the Phase 2A final-audit setting).
- Routes are resampled with all their rows.
- It reports 95 % intervals for:
  - the model's mean violation and coverage;
  - the paired differences against the historical-average reference.
- Cluster = the label's `route_id`, passed to the function as its `route_code` column.

**D. Required subgroups** (model and baseline, each row count stated):

| Subgroup | Definition |
|---|---|
| Attachment status `strong_attachment` | 1,582,097 labels |
| `acceptable_with_caution` | 729,732 |
| `partial_run` | 649,981 |
| `ambiguous_attachment` | 340,994 |
| Non-positive geometry | `flag_nonpositive_segment_length` = true: 3,350 labels, of which 16 have upper ≤ 0 |
| Unseen history | `segment_unseen_in_frozen_rows` = true: 1,452 |

**E. Further breakdowns** (descriptive):
- service date (six days, each shown);
- quality tier;
- frozen route confidence;
- HA history level;
- hour of day;
- non-positive lower bound.

**F. Sensitivity.** Rows A–D repeated with the alternative (2026-12-03) features, labelled "sensitivity".

**G. Context.** Earlier figures, labelled as validation or historical and never as the holdout result:
- Phase 2B validation figures;
- the Phase 2B historical-benchmark figures (already-examined test dates).

## 4. Rules for the one-time run

- The scoring script is written, committed and reviewed **before** it runs. It runs **once**. Its outputs (predictions and metrics) are hashed and committed unchanged.
- No threshold, label subset, feature, history cap, model, round count or metric is changed after any model output is seen.
- If the run fails for a technical reason, it may be repeated only for that reason, documented, and must give byte-identical predictions.
- The holdout result is not used to select or tune any model.

## 5. Readiness evidence

Each piece of evidence is in `phase_2c_readiness_report.md`:

- status reconciliation;
- replay residual;
- ambiguous and partial audit;
- non-positive geometry;
- feature schema;
- feature–label joins;
- history purity;
- tests and mutation tests.
