# BusWise Phase 2A — Final statistical and reproducibility audit

**Date:** 24 Dec 2026.

**Scope.** This audit closes Phase 2A. It is read-only on everything frozen:
- the models, hyperparameters, selections and test predictions;
- the Phase 1.3C labels.

Nothing was re-tuned. The test set was not re-scored for any modelling decision: all test-based numbers below come from the frozen prediction files. The new experiments (determinism and route representation) used training and validation data only.

**Frozen-file check.** SHA-256 hashes of the frozen prediction files were taken before and after the audit and are unchanged (`phase_2a_audit_frozen_check.json`). The test `test_frozen_predictions_unchanged` re-checks them, together with both model files and the comparison table, against the Phase 2A manifest. The Phase 1.3C outputs are checked against their own manifest by `test_phase_1_3c_outputs_unchanged`.

## Summary

| Area | Verdict |
|---|---|
| 45 non-positive-upper targets | Traced and explained; effect on every metric below 0.0001 s and 0.0001 coverage; selection unaffected |
| Bootstrap | Implementation correct (paired, route-level, with replacement); reproduced exactly; recomputed with 2,000 resamples; conclusions unchanged |
| Service dates | 4 in-period and 2 post-gap dates. LightGBM's gain holds on every date, but date-level uncertainty cannot be estimated precisely |
| Route dominance | The gain is spread out. The top 10 routes give 2.2% of it; LightGBM is better on 79% of routes (92% of rows) |
| Reproducibility | Rerun B was **partial**. 121 of 139 files and every prediction column except LightGBM-interval are identical. The cause was demonstrated in a controlled experiment, but not proven for runs A and B themselves. A pinned configuration is recommended |
| Route feature | Correctly categorical and consistently mapped, with no label leakage. The validation-only diagnostic suggests it *hurts* generalisation; Phase 2B recommendation |
| Report wording | Corrected (scope, post-gap meaning, rerun scope, mutation count, 45-row description); one chart relabelled; numbers unchanged |

## 1. The 45 non-positive upper-bound targets

**Files:** `phase_2a_nonpositive_targets_trace.csv` (all 45 rows with provenance), `phase_2a_nonpositive_summary.json`, `phase_2a_nonpositive_target_sensitivity.csv`, `phase_2a_nonpositive_validation_selection_check.csv`.

**What they are**
- **Distribution:** 31 train, 5 validation, 6 in-period test and 3 post-gap test rows.
- **Bounds:** upper is exactly 0 s on every row; lower ranges from −121 to −44 s.
- **Tier and type:** every row is in the overlapping/non-positive tier and is a passage→passage pair.
- **Inversion:** every row has `midpoint_order_inverted`, and every row appears in the Phase 1.3C trace of the 56 Phase 1.3B midpoint-inverted pairs.
- **Location:** all 45 lie on one physical pair of stops, GTFS 5001 and 4742.
  - Pattern `1417|shp_3_178` has 28 rows, on scheduled order 12→13 (5001→4742).
  - Pattern `2817|shp_3_462` has 17 rows, on order 58→59 (4742→5001).
  - Both patterns' Phase 1.3A reference lines place the second stop 9.9 m and 5.0 m *behind* the first: `segment_length_m` is negative.

**Mechanism**
- Upper = `to_upper_ts − from_lower_ts` = 0, because the first GPS point after "passing" B is the same point as the last point before reaching A.
- The two stops are effectively co-located, and the pattern orders them against the direction of travel along its reference line, so B's passage is bracketed no later than A's.
- So these are **neither random timestamp errors nor clock problems.** They are a deterministic label-generation outcome: two near-coincident stops in reversed geometric order.
- All 982 rows on these two segments are in the overlapping tier; none has a positive interval.
- Phase 1.3A has 65 segments with non-positive length (14,277 rows), but only these two produce upper ≤ 0.

**The interval-censored likelihood's 1 s floor.** The likelihood uses max(upper, 1 s).
- **Why a floor is needed.** A log-normal model has support T > 0, so an interval with upper = 0 has zero probability and an infinite negative log-likelihood. Some floor or exclusion is mathematically required.
- **What it does.** The floor turns these rows into "T ≤ 1 s" (left-censored at 1 s). That is a numerical device, not a physical claim; the honest reading of these labels is "no usable timing information".
- **Weight in training.** At the initial score these rows (17 of 3.92 M in the selection sample, 20 of 5.03 M in the refit) carry 6.8 × 10⁻⁶ of the total absolute gradient and 4.4 × 10⁻⁶ of the negative log-likelihood. Their HA initial prediction is already 1 s (the segment's own pooled history sits at 0).
- **Verdict.** Methodologically acceptable as a documented numerical device with negligible weight. Excluding these rows from training would be equally defensible and cleaner (Phase 2B recommendation).

**Effect on validation selection**
- The 5 validation rows cannot move any validation mean by more than 0.008 s, even if each were missed by an hour.
- Recomputing all 12 historical-average candidates with and without them leaves the selected candidate first in both rankings.
- The LightGBM gaps between first and second configuration (0.020 s interval, 0.005 s L1) exceed the possible effect of these 5 rows, which actually miss by about 1–17 s. Selection is unaffected.

**Test results in three views** (full test sets; the common subset contains none of these rows)

| Test set | Model | All records (as originally evaluated) | Positive upper only | The non-positive rows alone |
|---|---|---|---|---|
| In-period | HA | 6.9903 s / 82.13% (n = 1,639,333) | 6.9903 s / 82.13% (n = 1,639,327) | 1.00 s / 0% (n = 6) |
| In-period | Kalman | 6.9617 / 79.58% | 6.9617 / 79.58% | 1.00 / 0% |
| In-period | LightGBM interval | 6.5532 / 80.66% | 6.5533 / 80.66% | 1.04 / 0% |
| In-period | LightGBM L1 | 6.5466 / 80.56% | 6.5465 / 80.56% | 16.08 / 0% |
| Post-gap | HA | 7.6999 / 80.50% (n = 733,743) | 7.6999 / 80.50% (n = 733,740) | 1.00 / 0% (n = 3) |
| Post-gap | Kalman | 7.6617 / 78.11% | 7.6617 / 78.11% | 1.00 / 0% |
| Post-gap | LightGBM interval | 7.1814 / 78.95% | 7.1814 / 78.95% | 1.05 / 0% |
| Post-gap | LightGBM L1 | 7.1572 / 78.89% | 7.1571 / 78.89% | 17.09 / 0% |

**Which view is primary.** The **all-records view stays the primary result.** It is the pre-declared evaluation, it keeps the Phase 1.3C labels unchanged, and it is identical to the positive-upper-only view to the fourth decimal. The positive-upper-only view is the scientifically cleaner reading of the same result, because these 9 test labels carry no timing information. Every model misses them by construction: the prediction floor is 1 s and their upper bound is 0. Either view gives the same conclusions.

## 2. Uncertainty

**Files:** `phase_2a_bootstrap_robustness.csv`, `phase_2a_route_dominance.csv`, `phase_2a_service_date_sensitivity.csv`.

**Implementation check** (`phase_2a_evaluate.boot_diff`):
- Route indices are drawn with replacement (`rng.integers(0, n_routes, (B, n_routes))`).
- Each draw contributes its route's full sum of violations and row count, so all rows of a sampled route are kept.
- Every model's per-route sums come from the same rows and the same index matrix, so the comparisons are paired.
- Each statistic is the ratio of the summed violations to the summed rows.

**Independent re-implementation** (`phase_2a_final_audit.route_bootstrap`):
- It also produces coverage and coverage differences.
- It reproduces the frozen B = 200 intervals exactly for every row of the comparison table (`B200_recomputation_matches_frozen` is true for all 22).
- Synthetic tests confirm the pairing (an identical model gives a difference of exactly 0), the route-level resampling and agreement between the two implementations.

**2,000 paired route resamples, full test sets**

| Test set (routes) | Model | Mean violation, 95% CI | Difference vs HA, 95% CI | Coverage, 95% CI | Coverage difference vs HA, 95% CI |
|---|---|---|---|---|---|
| In-period (2,245) | HA | 6.990 [6.782, 7.213] | — | 82.13% [81.89, 82.40] | — |
| | Kalman | 6.962 [6.752, 7.184] | −0.029 [−0.039, −0.018] | 79.58% | −2.55 pt [−2.62, −2.50] |
| | LightGBM interval | 6.553 [6.352, 6.768] | **−0.437 [−0.466, −0.406]** | 80.66% [80.44, 80.89] | **−1.48 pt [−1.55, −1.40]** |
| | LightGBM L1 | 6.547 [6.343, 6.758] | −0.444 [−0.466, −0.420] | 80.56% | −1.57 pt [−1.65, −1.50] |
| Post-gap (2,188) | HA | 7.700 [7.467, 7.938] | — | 80.50% | — |
| | Kalman | 7.662 | −0.038 [−0.062, −0.005] | 78.11% | −2.39 pt |
| | LightGBM interval | 7.181 [6.957, 7.405] | **−0.519 [−0.553, −0.483]** | 78.95% | −1.55 pt [−1.64, −1.46] |
| | LightGBM L1 | 7.157 | −0.543 [−0.571, −0.514] | 78.89% | −1.60 pt |

**Reading of the full test sets:**
- LightGBM's lower mean violation and its lower coverage are both statistically clear. It trades about 1.5 points of coverage for misses about 0.44–0.52 s smaller.
- The Kalman filter is "significantly" better than HA by only 0.03–0.04 s and loses about 2.5 points of coverage.

**Common subset** (NNKF-applicable rows; 20,111 in-period and 10,006 post-gap): the same order. LightGBM vs HA in-period is −0.171 s [−0.252, −0.070]. The faithful NNKF is worse than HA (+146 s [+5.3, +416]), and so is the constrained NNKF (+2.46 s [+1.60, +3.74]). These intervals rest on **only 10 routes** (one per pattern), so they are much less reliable than the full-set intervals.

**Route dominance (LightGBM interval vs HA)**

The top 10% of routes (225 in-period) hold 44% of test rows but contribute only 35% of the total violation reduction. Without them the gain is *larger*: −0.51 s in-period and −0.57 s post-gap.

| Routes removed (most rows first) | Rows removed | Share of gain removed | LightGBM − HA on the remaining rows |
|---|---|---|---|
| none | 0 | 0 | −0.437 s |
| top 1 | 0.5% | 0.2% | −0.438 s |
| top 10 | 3.8% | 2.2% | −0.444 s |
| top 100 | 25.7% | 20.9% | −0.465 s |

LightGBM is better than HA on 79.5% of in-period routes (91.7% of rows). The improvement is **not** driven by a few high-volume routes.

**Service-date sensitivity** (honest limitation). Only 4 in-period dates exist, one of them a 3,033-row stub, and only 2 post-gap dates; date-to-date variation cannot be estimated with any precision. The data show:

| Date | LightGBM − HA |
|---|---|
| 3 Dec | −0.37 s |
| 4 Dec | −0.44 s |
| 5 Dec | −0.50 s |
| 6 Dec (3k rows) | −0.26 s |
| 16 Dec | −0.49 s |
| 17 Dec | −0.53 s |

Leave-one-date-out in-period differences range from −0.47 to −0.41 s. The sign is the same on all 6 dates. That is consistent with a real effect, but 6 dates are far too few for a date-level confidence interval, and we do not report one. The route bootstrap treats dates as fixed. It therefore understates uncertainty about how the result would transfer to other days, weeks or seasons.

## 3. Reproducibility

**Files:** `phase_2a_reproducibility_audit.csv`, `phase_2a_determinism_probe.md`, and from Phase 2A `phase_2a_rerun.log` and `phase_2a_rerun_comparison.csv`.

**What rerun B actually was: a partial independent rerun, not a complete pipeline reproduction.** It ran from a clean worktree at `5b3a475`, with `PYTHONHASHSEED` 202 against run A's 101.

**Independently re-run in B:**
- the feature build;
- the HA and Kalman validation selection;
- LightGBM grid point 0;
- the NNKF selection (both variants, 10 patterns, 4 architectures);
- the final refits of both LightGBM models;
- the NNKF final fits;
- all test predictions;
- evaluation and charts.

**Not re-run (copied from run A):** LightGBM grid points 1–5. The B selection merge therefore used re-run point 0 plus copied points 1–5.

**Files and columns**
- **Files:** 139 compared and 121 byte-identical, including all 104 feature and history files. 5 of the identical files are identical only because they were copied.
- **Prediction columns** (2,373,076 test rows): HA, Kalman, paper HA, faithful NNKF, constrained NNKF, LightGBM-L1, `achar_K`, `achar_reason` and `ha_level` are value-identical.
- **`lightgbm_interval` differs on 2,372,960 rows:** mean absolute difference 1.23 s, p99 9.1 s, maximum 672.9 s.
- **Aggregate metrics:** the largest change is 0.016 s of mean violation and 0.055 points of coverage. No ranking or conclusion changes.

**Cause.** Rerun B's grid point 0 early-stopped at iteration 427 instead of 458. The final interval model was therefore refitted with a different number of rounds and different trees. The controlled probe (`phase_2a_determinism_probe.md`) shows:
- hash seeds have no effect;
- LightGBM's automatic row-wise/col-wise choice flips with CPU timing;
- for the interval objective, row-wise and col-wise histograms produce different models, and the differences grow to seconds per row after full training;
- with mode, threads and `deterministic=true` pinned, fits are byte-identical across processes, hash seeds and CPU load.

The mechanism is demonstrated. That run A and run B actually used different modes is consistent with the evidence (run A shared the CPU with the NNKF job) but **not proven**, because LightGBM logging was off.

**Phase 2B configuration and tolerance.** Phase 2B should use `force_row_wise: true`, `deterministic: true`, fixed `num_threads`, a pinned LightGBM version and `verbose: 1` (to log the mode). With that configuration, reruns on the same machine are expected to be byte-identical; on other hardware the documented tolerance is aggregate metrics within 0.02 s and 0.1 percentage points. The frozen Phase 2A LightGBM-interval numbers carry that tolerance.

## 4. Route feature

See `phase_2a_route_feature_audit.md`. In brief:

**Verified**
- **Encoding is correct.** `route_code` is passed as `categorical_feature`, and 100% of its splits in both frozen models are categorical. It was never treated as ordinal.
- **Mapping is consistent.** One code per route across all partitions. The ID dictionary was built from all partitions' route IDs, but it uses IDs only and no label information; Phase 2B should build it from training data only.
- **Rare and unseen routes are handled.** 570 refit routes with too few rows are pooled as "other". 8 routes in the test sets were not in training at all (589 rows). All of these rows are harder for every model; LightGBM stays slightly better than HA on them.

**Finding (validation only).** With identical data and rounds, the categorical route feature gave a *worse* validation mean violation than dropping it (6.428 vs 6.332 s), even though it took 34% of the gain. It probably overfits about 2,300 route levels. The frozen test model is unchanged. The reported LightGBM gain holds as measured, but it was obtained with a route representation that the diagnostic suggests is suboptimal. Route generalisation has **not** been demonstrated.

## 5. Interpretation and report corrections

`phase_2a_report.md` was updated in wording only. Numbers were checked against `model_comparison.csv` (18 key figures, no mismatch).

**Changes**
- **Scope box at the top**, stating:
  - the model predicts single-segment passage-to-passage travel time, not journey or passenger-facing arrival time;
  - the labels are GPS-derived intervals;
  - the definitions of coverage and violation (zero inside the interval);
  - HA has the best coverage and LightGBM the best violation;
  - the improvement is modest in absolute terms;
  - the post-gap test is a two-day robustness check, not evidence of long-term drift;
  - the NNKF result covers only 10 high-volume patterns and their applicable rows, and the constrained NNKF is an adaptation;
  - there is no multi-stop claim.
- **Post-gap wording:** "evidence of drift" was replaced by "consistent with conditions changing; not evidence about long-term drift".
- **45-row description:** corrected (one co-located stop pair with reversed geometric order; sensitivity reference added).
- **Reproducibility:** relabelled as a partial independent rerun. The per-row size of the LightGBM-interval difference was added, and the "likely explanation" replaced with the probe's demonstrated and undemonstrated parts.
- **Panel text:** "Twenty-nine deliberate leaks and corruptions were all caught" was wrong; the 29 mutation cases are 19 corruptions and 10 controls. It now reads "19 … caught, and the 10 unmodified controls passed". The phrase "right 82% of the time" became "inside the range 82% of the time". The panel text also says this is single-segment, not full-journey, prediction.
- **Chart 05** now shows plain-language feature names, with the code names in brackets. Values are unchanged; the other five charts redrew byte-identically.

## 6. Tests

`tests/modelling/test_phase_2a_audit.py` adds 8 tests:
- bootstrap pairing and route-level resampling (synthetic);
- agreement of the original and re-implemented bootstrap (synthetic);
- the all-records sensitivity view equals the frozen table;
- the 45 rows are exactly the upper ≤ 0 rows, all with negative segment length and upper = 0;
- 2,000 resamples were used, and B = 200 reproduces the frozen intervals;
- the frozen predictions, model files and comparison table are unchanged against the Phase 2A manifest;
- the route feature is categorical and consistently mapped;
- the pinned LightGBM configurations are reproducible, the histogram mode changes the interval model, and the hash seed has no effect.

**29 of 29 Phase 2A tests pass** (21 existing + 8 new), run from a clean worktree at the audit commit (`1d1a1f0`). Log: `phase_2a_audit_test_execution.log`.

## 7. Remaining limitations

- Only 24 collection days, 6 test dates and 2 post-gap days. No date-level or seasonal uncertainty estimate is possible.
- LightGBM-interval reproducibility holds for aggregate metrics within 0.02 s, not for single predictions. The cause of the A/B difference is demonstrated as a mechanism, not proven for those runs.
- The route-feature diagnostic is a single validation-only experiment.
- The NNKF comparison rests on 10 routes.
- The 1 s likelihood floor is a numerical device for 45 uninformative labels; their geometric cause lies in the Phase 1.3A pattern geometry and was not changed.

## 8. Is Phase 2A ready for formal closure?

**Yes, with the documented limitations.**
- All acceptance criteria are met.
- The frozen benchmark's conclusions survive every check: more resamples, exclusion of the 45 labels, removal of dominant routes, and per-date splits.
- The open items are recommendations for Phase 2B, not defects in the Phase 2A result:
  - pin LightGBM determinism;
  - reconsider or regularise the route feature on validation;
  - build the route dictionary from training only;
  - exclude labels with upper ≤ 0 from likelihood training.
