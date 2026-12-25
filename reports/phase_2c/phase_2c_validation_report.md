# BusWise — Phase 2C validation report: holdout labels for 18–23 December 2026

**Status:** holdout labels generated, validated, tested and documented. The frozen Phase 2B model has **not** been loaded or scored, and no model was trained, refitted or compared. Phase 3 has not started. The one-time holdout evaluation waits for ChatGPT's independent review and approval.

## 1. Summary

| Item | Result |
|---|---|
| Raw-file hashes | All 12 files (6 positions + 6 health) match both pre-registration records, before and after processing |
| Frozen references | Phase 1.3A/1.3B/1.3C, GTFS v32, the Phase 1.2F inventory and the Phase 2B model all match their manifests. Nothing frozen was written to. |
| Method check (replay on frozen 16–17 Dec) | Run classes 157,657 / 157,657 identical. 733,743 / 733,743 frozen passage labels reproduced; 99.991% with identical bounds. The 68 that differ, and 2 extra labels, come from the frozen Phase 1.3B code's dependence on batch composition, which was demonstrated directly. |
| Raw positions | 32,608,687 over six days |
| Candidate runs | 672,744 |
| Label-producing runs | 324,373 (48.2%) |
| Passage-to-passage labels (evaluation target) | **3,302,804**: 514,951–594,687 a day |
| Passage labels with a positive lower bound | 2,452,739 (74.3%) |
| Frozen segments with ≥ 1 holdout label | 85,132 of 106,162 |
| Holdout segments absent from the frozen model's segment map | 682 segments, 1,452 rows (0.04%), flagged |
| Tests | 142 passed, 1 skipped (optional slow rerun), 0 failed, from a clean worktree: Phase 2C 18, Phase 2B 17, Phase 2A 29, Phase 1.3C 14, 1.3B 23, 1.3A 24 (+1 skipped), 1.2F 17 |
| Mutation tests | 28 corruptions all caught; 14 unmutated controls all passed |

## 2. What was done

The method was committed before the holdout was parsed. It is described in `phase_2c_attachment_method.md` and configured in `phase_2c_config.json` (version 2c.1, no later change).

1. **Segmentation.** Each holdout day was split into runs with the frozen Phase 1.3A rule.
2. **Run class.** Each run was classified on the **frozen** reference line of its own live route with the frozen Phase 1.3A rules.
3. **Pattern association.** Full and partial trips were associated with the **frozen** patterns of their own route by the frozen Phase 1.3B rule. A tie between patterns is recorded, never resolved.
4. **Labels.** The frozen Phase 1.3B visit rules and Phase 1.3C pairing produced passage-to-passage, arrival-to-arrival and dwell intervals. Every rule is the frozen code, imported unchanged. Phase 2C adds only:
   - the run-ID namespace;
   - raw-row provenance;
   - the explicit run status;
   - the non-positive-length flag;
   - the feature-compatibility step.
5. **Features.** Each passage label was given the frozen 27-feature interface with past-only history built from frozen labels only. **The model was not loaded.**

**What was not done.** No route pattern, stop placement, segment, reference line or route confidence was created or recomputed from the holdout. No threshold was changed after the holdout was read.

## 3. Method validation: replay on frozen dates

The pipeline was first run on two frozen dates, 16 and 17 Dec, and compared with the frozen Phase 1.3A run classes and Phase 1.3C labels. The output is in `replay/phase_2c_replay_check.json`; the differences are listed in `replay/phase_2c_replay_differences.csv`.

| Check | Result |
|---|---|
| Frozen runs found (by vehicle, trip, first timestamp) | 164,409 / 164,409, identical point counts |
| Extra replay runs | 202, all on live-only route IDs that Phase 1.3A could not give a reference (fewer than 30 points). Phase 2C marks them `unmatched_run`. |
| Run classes on routes with a frozen stop sequence | 157,657 / 157,657 identical |
| Frozen passage labels reproduced | 733,743 / 733,743 |
| Identical lower and upper bounds | 733,675 (99.991%) |
| Differing labels | 68 differ by one observation at one end; 2 labels exist only in the replay |

**Cause of the residual.** On route 2203, the **unchanged frozen** `phase_1_3b.scan_route` was run twice on the same runs:

- with all 3,739 frozen runs (14 Nov–17 Dec), as Phase 1.3B did;
- with only the route's 239 runs of 16–17 Dec.

Five of 7,489 visits of the same runs changed, all at one stop. The frozen code orders observations by composite floating-point keys (run index × 10⁹ + measure along the route), so a crossing that lies within rounding of a stop's measure can resolve differently when the batch holds a different number of runs.

This is a property of the frozen implementation. It is reported here and was **not** changed, because changing it would change the label definition. The holdout labels are computed with all six holdout days together, one batch per route bucket, which is the same situation as the frozen production run. The expected size of this effect is about 0.01% of labels.

## 4. Run attachment

Status order, as pre-declared in config 2c.1:

| Status | Runs | Share | Labels? |
|---|---|---|---|
| Strong attachment (unique pattern, full trip, share ≥ 0.95, route confidence high/medium) | 121,178 | 18.0% | yes |
| Acceptable with caution (unique, full trip, otherwise) | 62,886 | 9.3% | yes |
| Partial run (unique, 20–80% of the reference) | 101,708 | 15.1% | yes |
| Ambiguous attachment (tied frozen patterns; common stops only) | 38,601 | 5.7% | yes, flagged |
| Unmatched run | 84,734 | 12.6% | no |
| Insufficient GPS evidence (short or stationary) | 263,497 | 39.2% | no |
| Rejected, data quality (mixed direction) | 140 | 0.02% | no |
| **Total candidate runs** | **672,744** | | |

Unmatched runs by reason:

| Reason | Runs |
|---|---|
| Off the frozen reference (fewer than half the points project) | 42,480 |
| Live-only route ID with no frozen stop sequence | 29,494 |
| Full or partial trip but no frozen pattern within 40 m of ≥ 80% of its points | 7,564 |
| Reverse direction | 5,196 |

**No unmatched run was attached to another route.**

**Route IDs.** 228 route IDs had no frozen reference, all of them live-only IDs already listed in the Phase 1.3A reconciliation. No route ID appeared that was unseen in 14 Nov–17 Dec. Of the 2,691 route IDs observed, 2,463 have a frozen stop sequence and 2,247 received labels.

**Runs with a status but no label.** 24,239 label-producing runs yield no passage or arrival label. Typically every consecutive pair of the run has an exception, such as insufficient evidence at one end.

**Labelled runs by frozen route confidence:**

| Route confidence | Runs | Passage labels |
|---|---|---|
| High | 251,556 | 2,722,306 |
| Medium | 55,253 | 449,332 |
| Low | 16,725 | 124,782 |
| Insufficient evidence | 839 | 6,384 |

## 5. Labels and quality

Passage-to-passage labels (the evaluation target):

| | Count |
|---|---|
| Total | 3,302,804 |
| Quality tier `passage_interval` (positive lower bound) | 2,452,739 (74.3%) |
| Quality tier `overlapping_or_non_positive_bounds` | 850,065 (25.7%; kept, as in the frozen labels) |
| Upper bound ≤ 0 | 16 |
| `flag_nonpositive_segment_length` (frozen geometry defect, not repaired) | 3,350 rows on 62 frozen segments |
| Implausibly fast / very slow / outlier flags | 95 / 1,078 / 7,177 |
| Midpoint order inverted | 16 |
| By status: strong / caution / partial / ambiguous | 1,582,097 / 729,732 / 649,981 / 340,994 |

The other label types follow the same frozen definitions:

- arrival-to-arrival: 34,836;
- dwell: 409,280.

Candidate pairs with no target have one explicit status each:

| Pair status | Pairs |
|---|---|
| Insufficient GPS evidence | 4,193,382 |
| Ambiguous endpoint | 992,390 |
| Endpoint type mismatch | 448,204 |
| Invalid route or order association | 25,723 |
| Missing endpoint evidence | 1,477 |
| Skipped stop (never bridged) | 168 |

**Comparison with the frozen labels.** The holdout interval widths match the frozen labels: median 66 s, p75 88 s and p90 120 s in both (chart 04). The share with a positive lower bound (74.3%) is close to the frozen validation share, which was about 73% by the Phase 2B breakdowns. **Non-positive segment lengths:** the frozen data had two known negative-length segments with upper = 0. The holdout shows the same defect class on 62 frozen segments, including zero-length segments where two stops share a measure. All are flagged, none are repaired, and 16 rows have upper ≤ 0.

## 6. Daily coverage (no aggregate hides a weak day)

| Date | Raw positions | Candidate runs | Label-producing runs | Unmatched | Insufficient | Matched patterns | Passage labels | Positive lower | Labelled segments | Arrival / dwell labels |
|---|---|---|---|---|---|---|---|---|---|---|
| Fri 18 Dec | 5,474,422 | 112,477 | 54,498 | 13,959 | 43,996 | 2,896 | 539,236 | 400,753 | 71,449 | 6,118 / 71,255 |
| Sat 19 Dec | 5,484,144 | 112,066 | 54,371 | 14,021 | 43,654 | 2,838 | 549,708 | 406,853 | 72,000 | 5,990 / 69,301 |
| Sun 20 Dec | 5,269,936 | 104,019 | 53,780 | 13,085 | 37,117 | 2,670 | 594,687 | 439,901 | 69,705 | 4,295 / 57,288 |
| Mon 21 Dec | 5,415,516 | 113,412 | 54,164 | 13,912 | 45,315 | 2,900 | 550,009 | 409,202 | 71,806 | 5,818 / 68,765 |
| Tue 22 Dec | 5,525,942 | 118,274 | 54,323 | 15,369 | 48,564 | 2,901 | 554,213 | 408,464 | 72,493 | 6,098 / 69,787 |
| Wed 23 Dec | 5,438,727 | 112,496 | 53,237 | 14,388 | 44,851 | 2,904 | 514,951 | 387,566 | 70,879 | 6,517 / 72,884 |

No day is weak:

- label-producing runs vary by 2.4%;
- labelled segments by 4%;
- passage labels by ±7%.

**Sunday 20 Dec** has the fewest candidate runs but the most passage labels and the fewest arrival and dwell labels. With lighter traffic, more stop visits are observed as passages instead of stops, which is consistent with the frozen definitions.

**Wednesday 23 Dec** has the fewest passage labels (−6% against the mean). It is still within the range of the other days.

**Raw-data quality.** Raw-file quality checks found:

- 0 invalid coordinates;
- 0 duplicate vehicle + timestamp rows;
- 0 positions outside the IST day;
- 0 missing route IDs.

Every raw position belongs to a run. "Excluded positions" in `phase_2c_daily_coverage.csv` are positions in runs that produce no labels: 657,335–812,823 a day.

## 7. Segment, route and feature coverage

**Segments** (`phase_2c_segment_coverage.csv`, chart 03):

| | Count |
|---|---|
| Frozen segments | 106,162 |
| With at least one holdout label | 85,132 (median 20 labels each) |
| With frozen training-period labels | 90,049 |
| With holdout labels but no frozen label at all | 682 (1,452 rows) |

Those 682 segments get a new model segment code above the frozen maximum and the flag `segment_unseen_in_frozen_rows`. By the frozen fallback they have no history.

**Routes** (`phase_2c_route_coverage.csv`): 2,247 routes have labels. Each row carries the frozen route confidence and per-status run counts.

**Feature compatibility.** All 3,302,804 passage labels map to the frozen 27-feature interface. Real-time features:

- the previous traversal is available for all but 687 rows (85,740 come from frozen 17 Dec rows, 3,216,377 from earlier holdout rows);
- the upstream feature is missing for 508,530 rows (first segment of a run);
- every source label was available at or before the row's cutoff (tested).

History is the frozen pooled-median builder, using frozen labels only:

| | Primary: cap 18 Dec (history to 17 Dec) | Alternative: cap 3 Dec (the frozen benchmark's history) |
|---|---|---|
| Labels without segment history | 1,452 | 4,664 |
| Labels without segment × hour history | 45,005 | 65,671 |
| HA fallback level: segment × hour | 95.5% | 93.9% |
| HA fallback level: segment | 4.4% | 5.8% |
| HA fallback level: pace | 0.1% | 0.2% |
| Weekly lag available | 116,801 rows (23 Dec, from 16 Dec) | none |

By day, 4.2%–5.0% of labels lack segment × hour history under the primary cap, and 5.7%–6.6% under the alternative (chart 05). **Which cap the one-time evaluation uses is for the reviewer to confirm before scoring.** Both feature files are built and neither has been scored.

## 8. Validation, tests and mutation tests

All checks are in `tests/holdout_2c/checks_2c.py`. They were run from a clean worktree; the log is `phase_2c_test_execution.log`.

| Required check | Test | Result |
|---|---|---|
| Six raw hashes match the pre-registration | `test_raw_hashes_match_preregistration` (re-hashed after processing) | pass |
| No raw input modified | same; the pipeline opens raw files read-only | pass |
| Frozen route patterns and stop sequences unchanged | `test_frozen_phase_1_3_references_unchanged` (1.3A/B/C manifests) | pass |
| Frozen stop and segment IDs preserved | `test_labels_only_on_frozen_segments_and_ids`, `test_frozen_segment_codes_preserved` | pass |
| Accepted runs traceable to raw observations | `test_every_accepted_run_traces_to_raw_observations`; `test_raw_rows_of_a_sample_of_accepted_runs_exist_unchanged` (200 runs re-read from the raw files row by row) | pass |
| No incompatible direction | `test_no_incompatible_direction` (forward full/partial runs only, pattern of the run's own route) | pass |
| No long gap bridged | `test_no_long_gap_bridged` (maximum internal gap 600 s; passage brackets ≤ 120 s) | pass |
| No ambiguous run silently accepted | `test_no_ambiguous_run_silently_accepted` | pass |
| No negative-length segment silently repaired | `test_negative_length_segments_flagged_not_repaired` plus the frozen-length comparison | pass |
| No future observation | `test_no_label_uses_future_observations`; `test_feature_rows_compatible_and_past_only` | pass |
| Valid provenance and bounds | `test_bounds_follow_frozen_definition` | pass |
| No duplicate run / segment / cutoff record | `test_no_duplicate_records` | pass |
| All labels on valid frozen segments | `test_labels_only_on_frozen_segments_and_ids` | pass |
| Every rejection counted and explained | `test_every_run_counted_and_explained` | pass |
| Reproducible output | `test_output_generation_is_reproducible` (one day re-segmented and one bucket re-extracted from scratch: byte-identical) | pass |
| No scoring | `test_processing_code_never_loads_or_scores_a_model`; `test_frozen_model_unchanged` | pass |

The earlier phases' test suites were run in the same worktree at commit `ed852a3`, against the real outputs:

| Suite | Result |
|---|---|
| Phase 2C | 18 passed |
| Phase 2B | 17 passed |
| Phase 2A | 29 passed |
| Phase 1.3C | 14 passed |
| Phase 1.3B | 23 passed |
| Phase 1.3A | 24 passed, 1 skipped |
| Phase 1.2F | 17 passed |

**Total: 142 passed, 1 skipped, 0 failed.**

A first attempt at `2e5366b` was stopped. The Phase 2C reproducibility test was killed for lack of memory, because the test module held the full label table while the test re-ran a pipeline stage. The tests were changed to load only the columns they check, and the whole suite was re-run. Both facts are recorded at the top of the log.

**Mutation tests** (`phase_2c_mutation_results.json`). Each corruption is applied to an in-memory or temporary copy; nothing on disk is changed. The corruptions cover:

- pattern IDs rebuilt from holdout data, and stop measures re-placed;
- a segment absent from the frozen reference, and a foreign stop ID;
- a changed segment code;
- a reverse-direction run accepted, and a run attached to another route's pattern;
- a 30-minute gap inside a run, and a passage bracketed across a long gap;
- a label available before its last bound, a bound from outside the run, and a cutoff after the first bound;
- a previous-traversal source known only after the cutoff, and history including holdout dates;
- duplicated labels, dropped labels, a missing status reason, and dropped exception rows;
- an ambiguous run relabelled strong, and a label from an unmatched run;
- a negative-length segment accepted without a flag, and one silently repaired;
- a midpoint stored as a bound, and a skipped stop bridged;
- one bit changed in a raw holdout file, and a raw file missing;
- a frozen stop sequence edited;
- holdout code that loads and scores a model.

All are caught, and every unmutated control passes.

## 9. Exceptions and unresolved cases

- **Ambiguous runs (38,601; 340,994 labels).** Tied frozen patterns are labelled only on common stops, exactly as Phase 1.3B did for the training labels. The status is on every label. The reviewer may restrict the primary evaluation to non-ambiguous runs; the counts per status are in `phase_2c_label_quality_summary.csv`.
- **Partial runs and "caution" runs** are labelled under the unchanged definition and flagged.
- **Live-only routes (228 IDs, 29,494 runs)** have no frozen stop sequence, so they cannot be labelled without creating new patterns. That is prohibited, so they stay unmatched.
- **The 682 holdout segments with no frozen label** have no history. They are flagged, and are 0.04% of rows.
- **Batch-composition residual** of the frozen Phase 1.3B code: about 0.01% of labels (§3).
- **Outlier flags** are computed on the holdout pairs themselves by the frozen rule. They are label-only flags, never a filter.

## 10. Limitations that could affect the final evaluation

1. **History cap choice.** The primary feature file applies the frozen rule to the holdout fold (history to 17 Dec, including the already-examined 3–6 and 16–17 Dec labels as past data). The alternative matches the frozen benchmark's history (to 2 Dec). The choice changes the missing-history share by about 1.5 points and decides whether weekly-lag features exist for 23 Dec. The reviewer must fix it before scoring.
2. **Label subset.** All passage labels follow the Phase 2A test definition, ambiguous and partial runs included. Restricting to strong or caution runs would change the population. Any restriction must be decided before scoring.
3. **Collection gap.** History for the holdout comes from 14 Nov–6 Dec and 16–17 Dec. Nothing from 7–15 Dec exists.
4. **Seasonal shift.** 18–23 Dec is the week before Christmas, with lower school traffic. Results may not generalise to other weeks; that is a property of the holdout, not a defect.
5. **Shared label method.** The holdout labels come from the same rules as the training labels. Any systematic bias in the label definition (for example passage-only coverage and the 25.7% of non-positive intervals) is common to both, so it is not detected by this evaluation.
6. **Replay residual.** About 0.01% of labels depend on how runs are batched in the frozen Phase 1.3B code.

## 11. Deliverables

| # | File |
|---|---|
| 1 | `phase_2c_preflight_report.md` (+ `phase_2c_preflight.json`) |
| 2 | `phase_2c_attachment_method.md` |
| 3 | `phase_2c_run_attachment.csv.gz` (672,744 runs) |
| 4 | `phase_2c_run_attachment_exceptions.csv.gz` (386,972 run rows + 228 route rows) |
| 5 | `phase_2c_holdout_labels.csv.gz` / `.parquet` (3,302,804 passage labels); arrival and dwell labels as parquet |
| 6 | `phase_2c_label_quality_summary.csv` |
| 7 | `phase_2c_daily_coverage.csv` |
| 8 | `phase_2c_segment_coverage.csv` |
| 9 | `phase_2c_route_coverage.csv` |
| 10 | `phase_2c_validation_report.md` (this file) |
| 11 | `phase_2c_test_execution.log` |
| 12 | `phase_2c_mutation_results.json` |
| 13 | `phase_2c_manifest_sha256.csv` |
| 14 | Charts 01–05 (daily status, daily labels, segment coverage map, width vs frozen, missing history) |
| 15 | `scripts/holdout_2c/` (preflight, pipeline, replay check, tables, charts, config 2c.1), `tests/holdout_2c/`, `scripts/audit/phase_2c_mutations.py` |
| 16 | Journal entry and commits |

The holdout feature files (`holdout_feature_rows_primary.parquet`, `holdout_feature_rows_alternative.parquet`; no labels inside, joined to labels by `holdout_rid`) stay in the work folder and are listed in the manifest. They are inputs for the approved evaluation, not results.
