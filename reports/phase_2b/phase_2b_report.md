# BusWise — Phase 2B report: deterministic training, route feature, label exclusion and data use

**Status:** implemented, validated, tested and frozen. Phase 3 has not been started. The untouched holdout (18–23 Dec) is pre-registered and has not been scored.

## 1. Summary

Phase 2B removed the Phase 2A audit's open issues one factor at a time. Every decision was made on validation data only, by a rule committed before any experiment ran.

| Decision | Evidence (validation 29 Nov–2 Dec) | Outcome |
|---|---|---|
| Deterministic training | Two refits of the final model in separate processes, with different hash seeds, give identical model files; the two models' 2.37 M predictions are also identical | Pinned: LightGBM 4.7.0, `force_row_wise`, `deterministic`, 2 threads, seed 2026 |
| Non-positive-upper labels | The 31 training rows are removed from the likelihood. The 0.008 s change is the same size as resampling noise | **Excluded from the training likelihood only.** Records kept and audited |
| Route feature | No route 6.309 s; grouped route 6.323 s; categorical route 6.364 s. No route is also best at both earlier validation periods | **Route feature removed** |
| Training data | 50% of runs 6.309 s; 75% 6.293 s; 100% 6.284 s (75% and 100% tied within 0.02 s) | **75% of runs** (the smaller of the tied fractions) |

**Frozen model.** LightGBM with the interval-censored log-normal objective, 27 features, no route identity. It was refitted on 15 Nov–2 Dec using 75% of runs (7,541,596 rows) for 790 rounds. Model SHA-256 `73691369…208d`.

**Historical benchmark.** The 2A test dates were already examined and are reported for comparison only, not as an unseen test.

| Test set | Phase 2B | Phase 2A LightGBM | Phase 2A historical average |
|---|---|---|---|
| In-period (3–6 Dec) | 6.495 s | 6.553 s | 6.990 s |
| Post-gap (16–17 Dec) | 7.126 s | 7.181 s | 7.700 s |

Coverage was 80.7% / 79.1% for Phase 2B, against 80.7% / 79.0% for Phase 2A LightGBM. These numbers agree with the validation evidence but cannot confirm it, because these dates are not unseen.

## 2. Evaluation boundary

The full document is `phase_2b_evaluation_boundary.md`, committed in `9f933f9` before any experiment.

| Data | Dates | Use in Phase 2B |
|---|---|---|
| Fitting | 15–28 Nov | 14 Nov has no history |
| Selection | 29 Nov–2 Dec | Early stopping and every choice |
| Rolling-origin checks | Inside the training period | Stability only |
| Phase 2A test dates | 3–6 and 16–17 Dec | Historical benchmark, scored once after the freeze, labelled "already examined, not unseen" |
| Untouched holdout | 18–23 Dec | Downloaded and hashed at preflight, never opened |

**Why the holdout is not scored here.** Its labels need Phase 1.3A–1.3C, and the existing Phase 1.3A rebuilds route patterns from whatever data it is given. Attaching new runs to the frozen patterns is new label-generation code, which needs its own review. Phase 2B therefore freezes the model and leaves holdout labelling and one-time scoring as a separate, reviewed step. The preflight hashes let that step show the files were not swapped.

## 3. Preflight

- **Repository.** At commit `938c9c1` with a clean tree.
- **Frozen artefacts.** All match their manifests: Phase 1.3C (28 files), Phase 2A (36 files) and the Phase 2A audit (25 files).
- **Recorded at preflight** (`phase_2b_preflight.json`): Phase 2A feature-table fingerprints, package versions and machine resources.

  | Item | Value |
  |---|---|
  | Python | 3.13.18 |
  | LightGBM | 4.7.0 |
  | numpy | 2.5.3 |
  | pandas | 3.0.5 |
  | Machine | 2 CPUs, 8 GB RAM |

- **Phase 2A code and outputs.** Reused read-only.
- **New Phase 2B locations.** Code in `scripts/modelling_2b/`; tests in `tests/modelling_2b/`; outputs in `results/modelling_phase2b/`; report in `reports/phase_2b/`.

## 4. What was fixed and kept constant

Only the audited factors changed. The following were fixed at their Phase 2A values:

- objective (AFT, σ 0.25) and init score (past-only HA segment × hour);
- 63 leaves, learning rate 0.1, feature and bagging fraction 0.8, min leaf 200, λ₂ 1, 255 bins;
- early stopping after 50 rounds, with a 1,000-round cap;
- split dates, availability rules and the 27 non-route features.

**Config change before any validation result.** The 2b.1 config set the rare-route threshold for the grouped variant at 5,000 training rows. A training-rows-only profile showed that this kept only 208 of 2,273 routes (42% of rows), which would make "grouped" almost "no route". Version 2b.2 lowered it to 1,000 rows: 1,024 routes, 89.5% of rows. This happened before any validation run and is logged in the config's `change_log`.

## 5. Experiments and results

All experiments below fit 15–28 Nov and validate on 29 Nov–2 Dec. Each ran in its own process.

| Experiment | Changed factor | Route | Training runs | Fit rows | Best iteration | Mean violation (s) | Coverage |
|---|---|---|---|---|---|---|---|
| E0 | Baseline (2A config + determinism) | 2A all-partition code | 50% | 3,922,022 | 517 | 6.356 | 80.67% |
| E1 | Exclude upper ≤ 0 | 2A code | 50% | 3,922,005 | 419 | 6.364 | 80.66% |
| E2_none | Route | none | 50% | 3,922,005 | 521 | **6.309** | 80.77% |
| E2_cat | Route | training-only categorical | 50% | 3,922,005 | 419 | 6.364 | 80.66% |
| E2_grp | Route | grouped (rare < 1,000 rows) | 50% | 3,922,005 | 418 | 6.323 | 80.76% |
| E3_075 | Training fraction | none | 75% | 5,887,686 | 790 | **6.293** | 80.79% |
| E3_100 | Training fraction | none | 100% | 7,849,937 | 818 | 6.284 | 80.81% |

Charts: `01_route_variants_rolling_origin.png`, `02_training_fraction.png` and `04_validation_curves.png`.

### 5.1 Non-positive-upper labels

- **The rows.** There are 45 rows with upper ≤ 0, all with upper exactly 0. By partition: 31 train, 5 validation, 6 in-period test and 3 post-gap test. All lie on two negative-length segments (patterns `1417|shp_3_178` and `2817|shp_3_462`). Each row is listed in `phase_2b_excluded_label_audit.csv` with its run, vehicle, date, bounds, tier and sample membership.
- **Policy.** These rows are removed from the training likelihood only. They stay in every evaluation table, and no Phase 1.3C label is changed.
- **Counts by fit.** 17 rows in the 50% validation-fold sample (the same 17 the Phase 2A audit found), 24 at 75%, 31 at 100%, and 28 in the 75% refit.
- **Comparison with 2A.** Phase 2A kept these rows with upper floored to 1 s. Removing them changes the result by +0.0085 s (E0→E1). That is the same size as the bagging perturbation any removed row causes (reproducibility report). The exclusion has no measurable accuracy effect; its value is correctness, since the likelihood no longer contains a fabricated 1 s bound.
- **Sampling bias.** By route and hour the exclusion removes at most 0.15% of a route's rows and 0.001% of an hour's rows. It does remove 4.5% and 5.7% of the fit rows on the two affected segments (`excluded_label_sampling_bias.csv`). Those segments have negative geometric lengths, so they are already a Phase 1.3A data defect and are named as a limitation.
- **An error caught during the work.** The first audit run hashed run IDs after converting them to text, which gave a different 50% sample (15 rows instead of 17). This was found by comparing against the training loader, fixed to hash the stored int64 ID, and turned into a mutation test ("sample membership hashed on string run IDs").

### 5.2 Route feature

**Training-only mapping.** Each variant builds its dictionary from that fit's own training rows:

- `categorical_train_dict`: 2,273 routes, sorted, plus a reserved unseen code;
- `grouped_regularised`: routes with fewer than 1,000 rows share a "rare" code, unseen routes get a separate code, and LightGBM uses `min_data_per_group` 500, `cat_smooth` 50 and `max_cat_threshold` 16.

Tests check that every dictionary key is a training route, that no training route is missing, and that the unseen code is reserved.

**The Phase 2A dictionary did not leak.** E1 (2A all-partition codes) and E2_cat (training-only codes) produce bit-identical validation predictions. LightGBM's categorical splits do not depend on code values. Routes that are in the 2A dictionary but have no training rows behave exactly like the reserved unseen code. So the 2A all-partition mapping carried no label information, although building it from training data only is still the correct practice.

**Results across three validation periods.** The rolling-origin checks:

| Origin | Fit | Validate | Fit rows | Validation rows | No route | Grouped | Categorical |
|---|---|---|---|---|---|---|---|
| RO_A | 15–21 Nov | 22–25 Nov | 2,000,539 | 2,230,614 | **6.354** | 6.444 | 6.524 |
| RO_B | 15–25 Nov | 26–28 Nov | 3,113,009 | 1,621,216 | **6.600** | 6.620 | 6.665 |
| MAIN | 15–28 Nov | 29 Nov–2 Dec | 3,922,005 | 2,208,681 | **6.309** | 6.323 | 6.364 |

The order is the same in all three periods. The categorical route is worst every time, by 0.055 to 0.170 s. Grouping cuts the route feature's share of model gain from 28% to 11–13% and recovers most of the loss, but never beats no route.

**Why the route feature overfits.**

- Route identity is almost entirely captured by the segment-level history features (h_seg_*, h_segh_*). A segment belongs to one pattern, and a pattern belongs to one route.
- Its high-cardinality categorical splits fit route-specific noise in two weeks of data. The route variants stop early, at 418–419 rounds against 521 (chart 04).
- Removing it is the simplest option, and it is also the best.

**Unseen routes.** Validation has 162 rows (0.007%) on routes absent from the 50% fit sample, and 131 rows at 75%. Mean violation there is about 11 s, against 6.3 s on seen routes, for every variant. Unseen routes fall back to the HA init and segment history, which may also be missing (856 validation rows have a segment never seen in training: about 30 s mean violation). With no route feature, an unseen route needs no special code path. It is handled exactly like a seen one.

### 5.3 Training-data use

- **Memory profile, peak RSS.**

  | Run | Peak RSS |
  |---|---|
  | 50% | 4.4 GB |
  | 75% | 4.7 GB |
  | 100% | 5.8 GB |
  | Final 75% refit (7.5 M rows) | 5.4–5.5 GB |

  The machine has 8 GB. The leaner date-by-date float32 loader makes 100% feasible, unlike Phase 2A's loader.
- **Validation result.** More data helps a little: 6.309 → 6.293 → 6.284 s, and coverage rises from 80.77% to 80.81%. The 50% → 75% gain (0.016 s) is inside the tie band; the 50% → 100% gain (0.024 s) is just outside it.
- **Choice.** By the pre-declared rule, 75% and 100% are tied, so 75% is chosen as the smaller fraction. 50% is not chosen because 100% beats it by more than the tie band. The 75% fit also takes 19 min against 25 min and leaves 0.9 GB more memory headroom.

### 5.4 Breakdowns

The table compares E1 with the selected configuration on validation. The full long-form table, for every experiment, is `phase_2b_validation_results.csv`. Chart: `03_validation_by_hour.png`.

| Stratum | Group | Rows | E1 violation / coverage | Selected violation / coverage |
|---|---|---|---|---|
| Segment frequency | 0 (segment unseen) | 856 | 30.63 s / 63.6% | 31.20 s / 62.5% |
| Segment frequency | 1–19 | 63,108 | 12.74 / 74.8% | 12.50 / 75.2% |
| Segment frequency | 20–99 | 531,278 | 7.80 / 79.1% | 7.69 / 79.3% |
| Segment frequency | 100–499 | 1,385,340 | 5.85 / 81.0% | 5.80 / 81.1% |
| Segment frequency | ≥ 500 | 228,099 | 4.27 / 83.9% | 4.24 / 83.9% |
| Route confidence | high / medium / low | 1.84 M / 293 k / 77 k | 6.30 / 6.65 / 6.65 s | 6.23 / 6.57 / 6.59 s |
| Route seen in fit | seen / unseen | 2,208,550 / 131 | 6.36 / 11.03 s | 6.29 / 11.19 s |
| Run class | full / partial trip | 1.62 M / 593 k | 6.09 / 7.11 s | 6.02 / 7.04 s |
| Interval width | < 60 s / 60–90 / 90–120 / 120–180 / ≥ 180 | — | 7.14 / 6.22 / 6.78 / 5.03 / 4.97 s | 7.07 / 6.15 / 6.70 / 4.96 / 4.95 s |
| Quality tier | passage interval / overlapping or non-positive | 1.62 M / 589 k | 8.20 / 1.33 s | 8.10 / 1.33 s |
| Hour of day | 22 of 24 hours lower | — | — | the two higher hours (00, 04) hold 5.3 k and 6.0 k rows |

The selected configuration improves almost every group. The exceptions are tiny groups: unseen segments (856 rows), unseen routes (131 rows) and two night hours. Coverage and violation are reported separately. No combined score was used.

## 6. Freeze

**Freeze record.** Written before the benchmark was scored (`final/phase_2b_freeze_record.json`, SHA-256 `4cacc43e…ce4e`). It contains:

- model and objective;
- all LightGBM parameters and 790 rounds (E3_075's best iteration);
- the 27 features, availability evidence (`phase_2b_feature_availability_register.csv`) and the route policy (none);
- the training-data definition and the exclusion policy;
- the environment, the selection result, and the model fingerprint.

**Determinism.** Refit A (hash seed 1) and refit B (hash seed 4242) produced identical model files. Their benchmark predictions (hash seeds 7 and 99) were also identical.

**Historical benchmark.** Scored once after the freeze; chart `05_historical_benchmark.png`.

- Mean violation is lower than Phase 2A LightGBM by 0.058 s (in-period) and 0.056 s (post-gap), on every one of the 6 dates.
- 6 Dec holds only 3,033 rows. Its −1.08 s mean difference comes almost entirely from about 100 rows where Phase 2A predicted up to 3,698 s; without them the difference is −0.048 s.
- On routes unseen in the refit (210 + 373 rows) Phase 2B is not better: 12.46 / 22.06 s, against 11.63 / 22.24 s for 2A (`phase_2b_historical_benchmark_by_route_seen.csv`).

**Weight of this comparison.** These numbers were not used for any decision, and they are not evidence of generalisation.

## 7. Tests

The suite was run from a clean worktree at commit `9d12ee8`; the log is `phase_2b_test_execution.log`.

**Phase 2B tests: 17.**

- *Synthetic (8):* LightGBM parameter pinning and the version assert; training-only dictionary and unseen code; rare pooling; leak detection; finite gradients under exclusion; cross-process determinism; pre-declared config and holdout.
- *Outputs (9):* every experiment pre-declared and split-respecting; LightGBM configuration recorded; dictionaries equal to the exact fit-row routes; exclusion counts reconciled with the audit; predictions valid and metrics recomputed; history features causal and reproducible; selection reproduced; freeze identity and fingerprints; Phase 2A / 1.3C artefacts unchanged.

The earlier phases' suites were re-run in the same worktree, against the real outputs:

| Suite | Result |
|---|---|
| Phase 2A | 29 passed |
| Phase 1.3C | 14 passed (21 min) |
| Phase 1.3B | 23 passed |
| Phase 1.3A | 24 passed, 1 skipped (the optional slow re-run, `BUSWISE_SLOW`) |
| Phase 1.2F | 17 passed |

**Total: 124 passed, 1 skipped, 0 failed.**

The first Phase 1.2F run failed 2 tests. The cause was the path given for Phase 1.2A: `results/stops_phase1_2a` is a later copy of those outputs, not the files the Phase 1.2F fingerprints record. Re-pointed at the recorded copy (the work folder's `stops_full`, hash `988761a1…`), all 17 pass. Both runs are in the log.

**Mutation tests** (`phase_2b_mutation_results.json`): 27 corruptions, all caught, and 13 unmutated controls, all passing. The corruptions cover:

- a validation route in the dictionary, an unseen-code collision, an unseen route mapped to code 0, and a large route pooled as rare;
- fit/validation overlap, a history cap after validation start, validation reaching a test date, and a history table that includes the row's own date;
- each pinned LightGBM parameter, and version drift;
- a dropped audit row, string-hashed sample membership, the exclusion flag, and the exclusion count;
- predictions below 1 s, NaN, duplicate rid, and dropped rows;
- metric tampering, a single bit flipped in the model file, an edited or deleted Phase 2A artefact, and an altered stored selection.

## 8. What improved, what did not, and why

**Improved:**

- Reproducibility is now exact. Phase 2A rerun B differed by up to 673 s per row; Phase 2B refits are bit-identical.
- The likelihood no longer uses a fabricated bound.
- Route mapping is training-only, which is defensible even though it turned out to be harmless.
- Validation mean violation fell 0.071 s from E1 (6.364 → 6.293 s): 0.055 s from dropping the route feature and 0.016 s from more data. Coverage rose 0.13 points.

**Did not improve:**

- Unseen routes and unseen segments. Their error is driven by missing history, which no Phase 2B change addresses.
- The exclusion itself has no measurable accuracy effect.
- The gain from more data is small, within roughly two tie bands.

## 9. Limitations

**Supported claims:**

- On validation, no route feature beats both route encodings in three chronological periods.
- 75% of runs is tied with 100% and better than 50% by the declared rule.
- Training is byte-reproducible on this environment.
- The exclusion removes 45 rows from likelihood use without changing any evaluation record.

**Not supported:**

- Any claim of improvement on unseen data. The validation numbers carry early-stopping optimism, and the benchmark dates were examined before.
- Weekday generality beyond the validated periods.
- Determinism on other CPUs, thread counts or LightGBM builds.

**Other limitations:**

- The tie band (0.02 s) is a judgement taken from the Phase 2A cross-run tolerance, not a statistical interval.
- The two negative-length segments are a Phase 1.3A defect that remains.
- Rolling origins A and B validate on dates inside the MAIN training period. Their history tables reuse the same past days, so they are not independent evidence. They show only that the route ranking is stable over time.
- The holdout is pre-registered but unscored. Its labels need reviewed adaptation of Phase 1.3A/B.

## 10. Connection to Phase 3 (MLOps)

Phase 2B provides the pieces Phase 3 needs:

- **Pinned training environment.** It can be captured in a container image.
- **One deterministic training entry point.** `phase_2b_train.py --stage refit` takes dates, fraction and policy, which a scheduled retraining job can call.
- **Determinism check.** Fit twice and compare SHA-256 hashes, as a CI gate.
- **Artefact fingerprints and a freeze record.** These support model registry entries.
- **Predict stage.** For batch scoring.
- **Checks library.** It can serve as data-validation and leakage gates: split, causality, dictionary, prediction validity, metric recomputation and manifest checks.
- **Pre-registered holdout.** It defines the first gated evaluation: build its labels with reviewed code, score once, and compare with the freeze record.

Retraining on new days also needs the reviewed Phase 1.3 adaptation for attaching new runs to frozen patterns. That is the main dependency for Phase 3.

## 11. Panel-question preparation

**Why did you drop the route feature, when route obviously matters for travel time?**
Route matters, but the model already knows each segment's own history. A segment belongs to exactly one route, so a route ID adds little except a way to memorise route-level noise. We compared three versions on the same validation rows across three chronological periods. No route was best each time, and the route versions stopped earlier, which is a sign of overfitting.

**Did the Phase 2A route mapping leak test information?**
No. It used route IDs (not labels) from all dates. Replacing it with a training-only dictionary gave bit-identical predictions, because LightGBM's categorical splits ignore the code values and a non-training code behaves like "unseen". We still switched to training-only mapping because it is the correct practice.

**How did you choose features without using the test set?**
Fitting used training dates only. Every choice used the validation period alone, by a rule written and committed before the first experiment, with a 0.02 s tie band and a preference for the simpler option. The Phase 2A test dates were scored once, after the freeze record was written and hashed, and are labelled as a historical benchmark.

**What are interval-censored labels, and why exclude 45 of them?**
We never observe the exact travel time between stops, only a lower and upper bound from GPS pings. The model maximises the probability that the true time lies in that interval. For 45 rows the upper bound is 0 s, which comes from two segments with negative geometric length. log(0) is undefined, and Phase 2A had to invent a 1 s bound. We removed those rows from the training likelihood only, kept every record, and showed that the change is below resampling noise and biases no route or hour.

**Is your training deterministic? How do you know?**
Yes, for a pinned version, thread count and row-wise histogram mode. Phase 2A showed that LightGBM's automatic mode choice depends on CPU timing and changes the model. With the settings pinned, we trained the final model twice in separate processes with different hash seeds: the model files have the same SHA-256, and the 2.37 M predictions are identical.

**Why chronological validation, and what does the rolling-origin check add?**
A bus model is used on future days, so it must be validated on days after its training data, with history features computed only from earlier days. Rolling origins repeat the comparison at two earlier cut-off points. They confirm that the route decision is stable over time, but they reuse training-period days, so they are not independent evidence.

**Is 6.29 s your expected error on new data?**
No. It is a validation number, and validation was used for early stopping, so it is optimistic. The Phase 2A test dates are already examined. The honest estimate will come from the pre-registered 18–23 Dec holdout, once its labels are built with reviewed code and it is scored once.

**Why 75% and not 100% of the data?**
The rule declared before the experiments treats results within 0.02 s as tied and then prefers the cheaper option. 100% was only 0.009 s better than 75% but used 1.0 GB more memory and 30% more time.

## 12. Deliverables

All files are in `reports/phase_2b/`; the large artefacts are in `results/modelling_phase2b/`.

**Documents**

- `phase_2b_report.md` (this file)
- `phase_2b_evaluation_boundary.md`
- `phase_2b_reproducibility_report.md`

**Configuration and records**

- `phase_2b_config.json` (`scripts/modelling_2b/`)
- `phase_2b_preflight.json`
- `holdout_raw_sha256.txt`

**Tables**

- `phase_2b_feature_availability_register.csv`
- `phase_2b_model_comparison.csv`
- `phase_2b_validation_results.csv`
- `phase_2b_route_feature_analysis.csv`
- `phase_2b_rolling_origin.csv`
- `phase_2b_training_data_analysis.csv`
- `phase_2b_excluded_label_audit.csv`
- `excluded_label_sampling_bias.csv`
- `phase_2b_selection.json`
- `phase_2b_historical_benchmark*.csv`

**Freeze and tests**

- `phase_2b_freeze_record.json`
- `phase_2b_fingerprints.json`
- `phase_2b_test_execution.log`
- `phase_2b_mutation_results.json`
- `phase_2b_manifest_sha256.csv`

**Model artefacts and charts**

- Frozen model `final/refit_A/model.txt`
- Benchmark predictions
- Charts 01–06
