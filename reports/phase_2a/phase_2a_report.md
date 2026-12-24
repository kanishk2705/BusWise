# Phase 2A — Leakage-safe travel-time modelling and baseline benchmark

BusWise, Delhi bus GTFS-RT. This phase is the first reproducible benchmark for predicting **passage-to-passage segment travel time** from the Phase 1.3C interval labels. Four methods are compared:

1. Historical average
2. Kalman filter
3. Achar et al. (2022) NNKF, the base paper
4. LightGBM

**Scope of the claims** (wording tightened in the final audit, 24 Dec; numbers unchanged):

- **Target.** The model predicts passage-to-passage *segment* travel time: one bus between two consecutive stops. It does not predict complete journey time, multi-stop arrival time or passenger-facing arrival time. No multi-stop accuracy claim is supported.
- **Labels are intervals.** Each label is a GPS-derived interval [lower, upper] that brackets the true time, not an exactly observed travel time.
- **Coverage** is the share of test intervals that contain the prediction.
- **Mean violation** is the average distance from the prediction to its interval, with zero inside the interval.
- **No single winner.** The historical average has the highest coverage; LightGBM has the lowest mean violation. LightGBM's gain is statistically clear but modest in absolute terms: about 0.4–0.5 s on intervals with a median width of 66 s.
- **Post-gap test.** This is a separate temporal robustness check on two days. It does not show long-term drift behaviour.
- **Achar NNKF.** Its results apply only to the 10 selected high-volume patterns and to the rows where it could be applied. The constrained NNKF is a documented adaptation, not the faithful paper method.

Every number below comes from files in `results/modelling_phase2a/` (deliverables) or `results/modelling_phase2a_validation/` (tests, mutations, rerun, manifest).

**Commits**

| Commit | Content |
|---|---|
| `dfb827e` | Config, split, availability rules, grids and metrics, committed before any scoring |
| `98a4ff1` | Validation-only selection frozen, committed before any test prediction was written |
| `d08698e`, `5b3a475` | Charts; mutation-script path fix (the validation runs used `5b3a475`) |
| final commit (see the journal) | Report, deliverables copied to `reports/phase_2a/`, manifest |

## 1. Headline

On **1.64 M** in-period test targets (3–6 Dec) and **0.73 M** post-gap targets (16–17 Dec):

| Model (selected on validation only) | In-period mean violation (s), 95% CI | In-period coverage | Post-gap mean violation (s) | Post-gap coverage |
|---|---|---|---|---|
| Historical average (segment × hour) | 6.99 [6.80, 7.23] | **82.1%** | 7.70 | **80.5%** |
| Kalman filter (per-segment OU state) | 6.96 [6.77, 7.21] | 79.6% | 7.66 | 78.1% |
| LightGBM, interval-censored objective | **6.55** [6.35, 6.79] | 80.7% | **7.18** | 79.0% |
| LightGBM, midpoint L1 (*secondary approximation*) | 6.55 [6.35, 6.78] | 80.6% | 7.16 | 78.9% |

**Metric definitions**

- **Violation** is the distance from the prediction to the label interval [lower, upper]; it is 0 inside.
- **Coverage** is the share of test intervals that contain the prediction.
- CIs come from a paired bootstrap over routes (B = 200).

**There is no single winner:**

- **LightGBM** has the lowest mean violation. Paired difference vs HA: −0.44 s in-period (CI −0.47 to −0.41) and −0.52 s post-gap (CI −0.56 to −0.49), about 6–7%.
- **The historical average** contains more intervals (+1.4 points). Its misses are larger: 39.1 s on average when outside, against 33.9 s for LightGBM.
- **The Kalman filter** is statistically better than HA in mean violation, but only by 0.02–0.04 s. It loses 2.5 points of coverage, so it adds essentially nothing.
- **The interval-censored LightGBM objective did not beat the midpoint-trained L1 model.** They are tied within 0.01 s. That is an honest negative result for the "interval-aware training" hypothesis.
- **The Achar NNKF** could be applied to 37% of test rows on its 10 patterns. On those rows (the common subset, §6):
  - The faithful version diverged on a few predictions (11 of 30,117 above one hour), giving a mean violation of 150.7 s in-period.
  - The constrained adaptation reached 7.13 s, against 4.67 s for HA and 4.50 s for LightGBM on the same rows.
  - On these data the base-paper method is **worse than the simple baselines**.

## 2. What was inspected and kept immutable

**Inputs:**
- Phase 1.3C passage targets: 12,772,216 rows.
- Phase 1.3A pattern stop sequences (static pattern length).
- The Achar 2022 paper text: Algorithms 1–4, Appendix C on the log transform, Appendix D on checking implementation correctness, and the benchmarking section.

**Kept immutable:**
- Labels are read row for row from Phase 1.3C. The test `test_target_bounds_identical_to_phase_1_3c` checks this.
- The Phase 1.3C outputs keep their manifest hashes (`test_phase_1_3c_outputs_unchanged`).
- No threshold, route identity or stop coordinate was redefined.

## 3. Target and interval-aware evaluation

**Target.** The Phase 1.3C interval [`travel_time_lower_s`, `travel_time_upper_s`] is used unchanged.
- Rows with lower ≤ 0 (tier `overlapping_or_non_positive_bounds`, 26% of rows) stay in every set. They are scored as "prediction ≤ upper".
- 45 rows have upper ≤ 0: 31 train, 5 validation, 6 in-period test, 3 post-gap test. All have upper = 0 exactly. All are Phase 1.3B midpoint-inverted pairs on the same two stops (5001 and 4742), which two patterns list in opposite orders with a negative reference-line separation of 5–10 m. Every prediction misses them, and they stay in. The final audit shows that excluding them changes no headline metric beyond the fourth decimal (`audit/phase_2a_nonpositive_target_sensitivity.csv`).

**Primary metrics:**
- coverage;
- mean, median and p90 violation;
- mean violation among the rows outside;
- the shares of predictions below the lower bound and above the upper bound.

**Secondary metrics.** MAE and RMSE against the raw midpoint (lower + upper)/2, labelled as secondary everywhere.

**Point approximation.** `mid_c = (max(lower, 0) + upper)/2` is used only:
- as an input feature;
- as the Kalman measurement centre (with interval-derived variance);
- as the training target of the two point-trained models: LightGBM-L1 (secondary) and the NNKF (the paper requires point travel times);
- in the secondary metrics.

It is never presented as a label.

**Interval-censored objective.** LightGBM's primary objective is a log-normal AFT negative log-likelihood:
- −log[Φ((log u − η)/σ) − Φ((log l − η)/σ)];
- l ≤ 0 is treated as left-unbounded;
- custom gradient and Hessian are checked against finite differences (`test_aft_gradient_and_hessian_match_finite_differences`);
- the Hessian is floored at 1e-6, as XGBoost's AFT does;
- the likelihood floors u at 1 s for the 45 rows with u ≤ 0.

## 4. Split and leakage prevention

**Split.** Chronological by whole service date (runs never cross dates). Run and trip IDs are disjoint across partitions; this is tested, and a mutation that shares one run is rejected.

| Partition | Dates | Service dates | Rows | Positive / overlapping | Runs | Segments | Segments seen in history | Rows on unseen segments |
|---|---|---|---|---|---|---|---|---|
| train | 14–28 Nov | 15 | 8,190,459 | 6,008,963 / 2,181,496 | 744,494 | 88,778 | — | — |
| validation | 29 Nov–2 Dec | 4 | 2,208,681 | 1,619,580 / 589,101 | 200,840 | 83,223 | 82,640 (train) | 807 |
| test, in-period | 3–6 Dec* | 4 | 1,639,333 | 1,206,764 / 432,569 | 149,466 | 82,023 | 81,532 (train+val) | 1,034 |
| test, post-gap | 16–17 Dec** | 2 | 733,743 | 555,717 / 178,026 | 69,328 | 74,721 | 74,360 | 1,043 |

\* 6 Dec has only 3,033 rows (collection stopped). \** 16 Dec is partial (collection restarted).

**The 7–15 Dec gap** is handled explicitly. The post-gap days form a separate out-of-time test, scored with models and history frozen at 2 Dec. All models are about 10% worse there (HA 6.99 → 7.70 s). This is consistent with conditions changing across the gap, but two days are a robustness check, not evidence about long-term drift.

**Why this split:**
- Two full weeks of training means every weekday is seen twice.
- Validation is the next four days, so selection never sees the future.
- The test immediately follows, then a second test after the gap.

**Accepted consequences:**
- Only 2 Saturdays and 2 Sundays are in training.
- 1,034 test rows (0.06%) fall on segments never seen before.
- 99.9% of test vehicles also appear in training. Vehicles and stop pairs are the network being forecast, so they recur by design; this is not row leakage.

**Leakage rules** (`feature_availability_register.csv` lists every feature with its availability reason and the test that guards it):
- **Historical statistics:** a row on date *d* uses only labels from dates < min(*d*, cap). The cap is the first validation date for validation scoring and the first test date for test scoring. No validation or test label enters a table used for that period. A brute-force check recomputes these features for 450 sampled rows, and a mutation that includes validation-period labels is rejected.
- **Real-time features** use another row only if its `label_available_ts` ≤ this row's `cutoff_ts`. The median label lag is 143 s, so the immediately upstream segment is never available. Examples:
  - the previous bus on the same segment (brute-force checked on 3,000 rows);
  - the nearest available upstream segment of the same run;
  - run elapsed time.
- **Excluded:** the row's own bounds, its width, quality tier, flags, destination evidence and `label_available_ts`.
- **Report only:** `route_confidence` (Phase 1.3A uses all days) and `run_class` (needs the whole run) appear only in stratified reports.

## 5. The four benchmarks

### A. Historical average (past-only)

The statistic is the **interval median**: the median of the pooled lower and upper bounds. It is the constant that minimises total interval violation (tested against a brute-force grid).

On validation:
- 12 candidates were tried: 3 levels × min count {3, 10} × window {all past days, last 7 days}.
- **Selected: segment × hour → segment → hour-of-day pace × length, min count 3, all past days** (6.96 s, coverage 81.3%).
- Day-type × hour (7.10 s) and 7-day windows (7.52–7.87 s) were worse.

Test fallback levels: 94.8% segment × hour, 5.0% segment, 0.15% pace.

The paper's HA (same weekday, ±30 min) was also computed on the NNKF patterns. It is worse than the selected HA: +1.37 to +2.08 s in-period, CI excludes 0.

### B. Kalman filter

- **State:** a per-segment multiplicative deviation s from the selected HA baseline b. It follows an Ornstein–Uhlenbeck process between events: s ← φs, P ← φ²P + q(1−φ²), with φ = e^(−Δt/τ).
- **Measurements:** every other bus on the segment, entered at its `label_available_ts`, with y = mid_c/b − 1 and R = r0 + (width/b)²/12 (uniform-within-interval variance).
- **Prediction:** b(1 + s) at the cutoff. Sparse segments with no measurement return b.
- **Grid** (16 points, validation): τ {15, 30, 60, 120} min × q {0.05, 0.15} × r0 {0.02, 0.1}. Selected **τ = 15 min, q = 0.05, r0 = 0.1** (6.91 s).

A test confirms that a measurement not yet available cannot move a prediction, and a mutation that ingests measurements at their cutoff is rejected.

**Finding:** information from the previous bus barely helps at segment level. The best filter decays within minutes and stays near the HA.

### C. Achar et al. (2022) NNKF

**Reproduced as in the paper:**
- per-section feed-forward ANN spatial map f_n(Z_{n−1..n−Q}, T_en);
- temporal maps g_pv (previous bus) and g_pw (closest-start trip, same weekday, previous week);
- log travel times (Appendix C);
- NLDS state [Z…, T_ex, T_en] and EKF K-step prediction with exact Jacobians by forward recursion (§6.2.1, verified against finite differences);
- Q from partial autocorrelation;
- architecture search over 1–2 hidden layers up to 9 nodes on a validation set.

**Adaptations (all documented):**
- Sections are Phase 1.3A stop-to-stop segments, not uniform 400 m sections. The paper states the method supports this.
- Z = mid_c, because the method needs point travel times.
- T_en is the row's cutoff time.
- Q is chosen from pooled within-trip PACF, because trips with gaps cannot be concatenated as in Alg. 1.
- Sections without enough training rows (< 30) use the HA as the spatial map.
- Per-section ANNs for 2,300+ routes are infeasible here, so the method runs on the **10 patterns with the most training targets** (one per route). This favours high-volume patterns.
- The current bus's last Q sections must have labels available at the cutoff. Upstream labels arrive about 143 s late, so **K ≥ 2 always**. The NNKF therefore makes 2- to 6-step-ahead predictions, which matches the paper's main 2-step evaluation.
- Sundays are kept (the paper drops them), because deployment needs them.

**Applicability on the 81,260 test rows of these patterns:**

| Outcome | Rows |
|---|---|
| applicable | 30,117 (37%) |
| upstream history shorter than Q | 38,729 |
| no available upstream | 8,200 |
| K > 6 | 3,955 |
| section without map or history | 259 |

**Faithful EKF behaviour.** The observation update sometimes drives the log-time state outside the ANNs' training range, and the networks then extrapolate.
- Validation: some architectures reached mean violations of 10⁵ to 10²⁴ s.
- Test: 11 of 30,117 predictions exceed one hour (maximum 2.08 M s).

**Constrained variant (config v2a.2).** Added after validation diagnostics and before any test scoring, without changing the faithful version. It projects the log-time state onto the section's training [min, max] after every EKF step: a standard state-constrained Kalman step with no tuned threshold. Both variants are selected per pattern on validation. Architecture [3] was chosen in 18 of 20 cases.

### D. LightGBM

**Features.** 28 features from the register:
- static: segment length, stop order, pattern length, route;
- time of day and weekday;
- past-only segment, segment × hour and segment × day-type × hour interval medians and counts;
- hour-of-day pace; the weekly lag;
- previous-bus and last-3-bus values and their ages;
- upstream same-run ratios.

**Training data.** A deterministic 50% of runs (hash of run ID), because of a memory and timing probe made on training data only. That is 3.92 M rows for selection and 5.03 M for the refit.

**Settings:**
- init score = the row's own past-only HA;
- learning rate 0.1, feature and bagging fraction 0.8, min_data_in_leaf 200;
- seed 2026, deterministic, 2 threads.

**Validation grid:**
- interval objective: num_leaves {63, 255} × σ {0.25, 0.4};
- L1: num_leaves {63, 255};
- early stopping on validation mean violation.

**Selected:**
- interval: 63 leaves, σ 0.25, 458 rounds (6.37 s on validation);
- L1: 63 leaves, 666 rounds (6.33 s).

Both were refitted on train + validation for exactly those rounds. The test was scored once.

**Feature gain** (`feature_importance.csv`): route 27%, segment × hour median 16%, segment × hour count 9%, segment median 8%, minute of day 7%. Real-time previous-bus features account for about 7%.

## 6. Results in detail

**Common subset.** All six methods on identical rows (NNKF-applicable), in-period, n = 20,111:

| Model | Mean violation (s) | Coverage | Difference vs HA, 95% CI |
|---|---|---|---|
| Historical average | 4.67 | 85.9% | — |
| HA, paper definition | 6.38 | 80.0% | +1.37 to +2.08 |
| Kalman | 4.64 | 82.5% | −0.09 to +0.05 (no difference) |
| **LightGBM interval** | **4.50** | 83.5% | −0.25 to −0.08 |
| LightGBM L1 (secondary) | 4.48 | 83.2% | −0.26 to −0.10 |
| Achar NNKF, faithful | 150.74 | 76.4% | +6.1 to +374.7 |
| Achar NNKF, constrained | 7.13 | 77.6% | +1.61 to +3.62 |

The post-gap common subset (n = 10,006) shows the same order. HA 5.47, Kalman 5.29, LightGBM 5.01, NNKF constrained 7.75, NNKF faithful 10.50.

**Strata** (in-period, full test set):

- **Segment frequency** (chart 04). Error falls steeply with history size, and every model fails similarly on rare segments.

  | History rows of the segment | Test rows | HA | LightGBM |
  |---|---|---|---|
  | 0 (unseen) | 1,034 | 19.8 s | 19.6 s |
  | 1–19 | 33,354 | 16.2 s | 15.0 s |
  | 20–99 | 296,952 | 9.3 s | 8.5 s |
  | 100–499 | 980,774 | 6.6 s | 6.2 s |
  | ≥ 500 | 327,219 | 5.3 s | 5.1 s |

- **Time of day** (chart 03). Worst at the 18–19 IST evening peak: HA 11.9 s, LightGBM 11.0 s. Best at 05 IST (3–4 s). LightGBM's advantage is largest in the evening.
- **Route confidence.** LightGBM improves in every class. High 6.88 → 6.45 s; medium 7.62 → 7.07; low 7.09 → 6.98; insufficient-evidence 8.15 → 7.63 (n = 3,120).
- **Run class.** Full trips 6.70 → 6.31 s; partial trips 7.78 → 7.22 s.
- **Interval width.** Narrow intervals (< 60 s) are hardest: coverage 76% HA, 74% LightGBM. Coverage rises above 89% for intervals ≥ 180 s. Wider intervals are easier to hit, so coverage is not comparable across strata.
- **Quality tier.** On overlapping intervals almost any short prediction covers (89%, 1.6 s). Positive-tier intervals: HA 8.92 s, 79.6%; LightGBM 8.42 s, 78.1%.

**Dominance** (`dominance_analysis.csv`):
- The top 10% of routes hold 44% of test rows; the top 10% of segments hold 40%.
- Without the top-decile routes, LightGBM's gain persists: HA 7.64 s vs LightGBM 7.13 s.
- Per-segment (macro) averages are higher for every model (HA 9.98 s, LightGBM 9.30 s), because rare segments are worse. The ordering is unchanged.

## 7. What the results support and do not support

**Supported:**
- A past-only segment × hour interval median is a strong baseline, landing inside the label interval 82% of the time.
- LightGBM with past-only and real-time features reduces the mean distance outside the interval by about 6–7%. This holds after the gap, without the busiest routes, and on every route-confidence and run-class stratum.
- Real-time information from earlier buses (Kalman, LightGBM previous-bus features) contributes little at single-segment level.
- The base paper's NNKF is unstable on these data, and even with a state constraint it is worse than HA on the rows where it applies.

**Not supported:**
- A claim that the interval-censored objective beats midpoint training (it does not, here).
- A single "best" model: HA has the best coverage, LightGBM the best violation.
- Any claim about multi-stop or arrival-time accuracy. Only single passage segments were modelled.
- Any claim about routes, seasons or months beyond the 24 collected days.
- Any claim about the NNKF outside its 10 high-volume patterns.

## 8. Limitations

- The labels are intervals about 66 s wide (median). Most predictions fall inside them, so mean violations are small. Differences of tenths of a second are statistically clear but practically modest.
- LightGBM used 50% of training runs (memory). A full-data fit was not tested.
- Model selection used one validation block (4 days), not rolling-origin cross-validation.
- The NNKF ran on 10 high-volume patterns only and is applicable to 37% of their rows. Its spatial chains break wherever Phase 1.3C has no passage target.
- Sundays and Saturdays are represented by only 2 days each in training.
- Historical tables are frozen at the cap. A deployed system would update them daily; the MLOps phases will study that.
- `route_confidence` comes from all collection days, so it is used for reporting only.
- **Route feature (final audit).** `route_code` is correctly categorical and consistently mapped. In a validation-only diagnostic, however, it made validation error *worse* than dropping it (6.428 vs 6.332 s): likely overfitting on about 2,300 route levels. The frozen result is unchanged. Its 27% gain share must not be read as evidence that route identity drives travel time, and route generalisation has not been demonstrated (`audit/phase_2a_route_feature_audit.md`).
- **Date-level uncertainty.** The confidence intervals resample routes, not dates. With 4 in-period and 2 post-gap dates, date-to-date uncertainty cannot be estimated. The LightGBM gain has the same sign on all 6 dates (`audit/phase_2a_service_date_sensitivity.csv`).

## 9. Validation and reproducibility

All runs used a clean worktree at `5b3a475`. Logs are in `results/modelling_phase2a_validation/`.

- **21 pytest tests pass** (`phase_2a_test_execution.log`).
  - Synthetic: interval-median optimality; metrics; the AFT gradient and Hessian vs finite differences; Kalman causality and no-measurement fallback; the HA fallback chain; the feature register and exclusions; the NNKF Jacobian vs finite differences; EKF propagation, correction and fallback (paper Appendix D style); the constrained EKF; the split checker.
  - On the real outputs: chronological split and group disjointness; target bounds identical to Phase 1.3C; real-time sources before the cutoff; brute-force previous-bus recomputation; past-only historical features (450 rows across folds); complete, valid predictions; comparison table recomputed; NNKF inputs available at the cutoff; model fingerprints; Phase 1.3C outputs unchanged.
- **29/29 mutation cases behave as expected** (`phase_2a_mutation_results.json`). Controls pass, and these corruptions are rejected:
  - leakage: test date as training, a shared run, future previous-bus and upstream labels, a future-label feature, own bound, `label_available_ts` and `route_confidence` as features, an unregistered feature, history containing validation labels;
  - labels and predictions: shifted bounds, midpoint labels, dropped overlapping rows, duplicate or invalid predictions;
  - metrics: misreported coverage, violation computed against the midpoint;
  - model inputs: a Kalman filter ingesting at cutoff, an NNKF input after the cutoff.
- **Reproducibility: a *partial* independent rerun, not a complete pipeline reproduction.** Rerun B is in `phase_2a_rerun.log` and `phase_2a_rerun_comparison.csv`.

  **Setup.** Clean worktree, `PYTHONHASHSEED` 202 against 101, separate folders. Re-run: features and all history tables, the HA/Kalman selection, LightGBM grid point 0 (as a sample), the NNKF selection for both variants, the final refits, the evaluation and the charts. To fit the time budget, LightGBM grid points 1–5 were copied from run A, not re-run.

  **Result:** 139 files compared, **121 byte-identical**:
  - all 104 feature, history and lag files;
  - both selection files for HA and Kalman;
  - the NNKF selection, results and both prediction sets;
  - the LightGBM-L1 model;
  - the split summary.

  lgb_1–5 are identical only because they were copied.

  Column by column, the test predictions of HA, Kalman, the paper's HA, both NNKF variants and LightGBM-L1 are value-identical between the two runs. Only `lightgbm_interval` differs.

  **The 18 differing files all trace back to the interval-objective LightGBM.** Its re-run grid point 0 stopped early at iteration 427 instead of 458, with validation mean violation 6.3663 s against 6.3659 s. The final interval model and everything computed from it therefore differ.

  **Size of the effect on test metrics:** at most 0.016 s of mean violation and 0.06 points of coverage, for example in-period full set 6.5532 → 6.5519 s. That is negligible against LightGBM's 0.44 s gain over HA, and no conclusion changes.

  **Single predictions.** The aggregate tolerance above does not extend to single predictions. Run A and run B `lightgbm_interval` predictions differ on 2,372,960 of 2,373,076 rows: mean absolute difference 1.23 s, 99th percentile 9.1 s, maximum 673 s. The two runs produced genuinely different interval models.

  **Diagnosis** (final audit, `audit/phase_2a_determinism_probe.md`). This was a controlled experiment on training and validation data only, with each fit in its own process. It found:
  - `PYTHONHASHSEED` has no effect.
  - LightGBM's automatic row-wise/col-wise histogram choice flips with CPU timing.
  - For the interval objective, row-wise and col-wise histograms produce different model bytes.
  - With the histogram mode, thread count and `deterministic=true` all pinned, fits are byte-identical across processes, hash seeds and CPU load.

  The mechanism is demonstrated. That run A and run B actually used different modes cannot be proven, because their LightGBM logging was silenced. Phase 2B should pin `force_row_wise=true`, `deterministic=true`, a fixed `num_threads` and the LightGBM version, and log the chosen mode. With that, same-machine reruns are byte-identical. The documented tolerance across machines is aggregate metrics within 0.02 s and 0.1 percentage points.

  `phase_2a_manifest_sha256.csv` lists every deliverable and code file of run A.
- Model artifacts carry SHA-256 hashes (`artifacts/model_fingerprints.json`). The full deliverable manifest is `phase_2a_manifest_sha256.csv`.

## 10. How to explain this to the review panel

"We built four predictors for the time a bus takes between two consecutive stops:
- a historical average;
- a Kalman filter;
- the base paper's neural-network Kalman filter;
- LightGBM.

We scored them on days they never saw, including two days after a 10-day data gap. Because GPS only brackets when a bus passed a stop, each true travel time is a range. A prediction counts as correct when it falls inside that range, and otherwise we measure how far outside it is.

The historical average already lands inside the range 82% of the time. LightGBM makes the misses about 7% smaller, roughly half a second, and keeps that gain on the two days after the gap. The Kalman filter adds almost nothing, and the base paper's method was unstable on our data and lost to the simple average.

This is one segment at a time, not full-journey arrival time.

Every feature is checked to be available at prediction time. Our tests caught all 19 deliberate leaks and corruptions, and the 10 unmodified controls passed."

## Final audit (24 Dec 2026)

See `audit/phase_2a_final_audit_report.md`, which covers:
- the 45 non-positive targets;
- 2,000-resample paired route bootstrap, route dominance and service dates;
- the actual scope of the rerun and the LightGBM determinism probe;
- the route feature.

No frozen model, selection, prediction or label was changed.

## Deliverables

All under `results/modelling_phase2a/`. Copies of the reports and CSVs are in the repo at `reports/phase_2a/`.

- `phase_2a_report.md` (this file)
- `phase_2a_config.json` (repo: `scripts/modelling/`)
- `feature_availability_register.csv`
- `dataset_split_summary.csv`
- `model_comparison.csv`
- `performance_by_route_confidence.csv`
- `performance_by_time_of_day.csv`
- `performance_by_segment_frequency.csv`
- `performance_by_run_class_width_tier.csv`
- `dominance_analysis.csv`
- `feature_importance.csv`
- `validation_results.csv`, `model_selection.json`, `achar_selection.json`, `achar_validation_results.csv`, `achar_test_results.csv`
- `artifacts/`: `lightgbm_interval.txt`, `lightgbm_midpoint_l1.txt`, `model_fingerprints.json`, and test and validation predictions (parquet)
- `charts/01–06`
- validation folder: test log, mutation log and results, rerun log and comparison, manifest
