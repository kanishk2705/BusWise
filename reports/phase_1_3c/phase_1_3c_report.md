# Phase 1.3C — Stop-to-stop travel times, dwell intervals and label readiness

BusWise, Delhi bus GTFS-RT, 24 service days. Phase 1.3C turns the Phase 1.3B stop visit evidence into three interval-valued label datasets. It also measures how far those labels can be trusted. Nothing here is a model, a feature table, an API or a dashboard.

- Config committed before any computation: `scripts/traveltimes/phase_1_3c_config.json` (ea8608e)
- Extraction: `scripts/traveltimes/phase_1_3c.py` (code unchanged since cbad46d)
- Diagnostics and charts: `scripts/traveltimes/phase_1_3c_analysis.py`
- Inputs: Phase 1.3B outputs (commit 325237a), Phase 1.3A patterns (ddd6a5c) and the Phase 1.2F approved stop inventory. All were fingerprinted before and after the run, and none changed (section 9).

## 1. What was built

Every Phase 1.3B *visit row* is one expected stop visit of a scanned run: an event, or a visit-level exception. Phase 1.3C walks each run in scheduled order and looks at every adjacent pair of visit rows. Three datasets come out of that walk, kept strictly apart:

| Dataset | What one row is | Rows | Positive / informative |
|---|---|---|---|
| `stop_to_stop_arrival_travel_times.parquet` | Arrival at stop A → arrival at the next stop B, same run | 112,512 | 108,209 with lower bound > 0 |
| `stop_to_stop_passage_travel_times.parquet` | Passage of A → passage of the next stop B, same run | 12,772,216 | 9,391,024 with lower bound > 0 |
| `stop_dwell_intervals.parquet` | Arrival → departure at one stop visit | 1,459,401 | 58,383 with lower bound > 0; all have a finite upper bound |

Supporting tables:
- `travel_time_coverage_by_stop_pair.csv`: 99,350 pattern stop pairs.
- `travel_time_coverage_by_route.csv`: 2,351 routes.
- `travel_time_quality_summary.csv`: every tier and status, with its denominator.
- `travel_time_exceptions.csv`: non-target pairs per stop pair and status.
- `evidence/exception_pairs_bXX.parquet`: one row per non-target pair, with its status.
- `evidence/phase_1_3b_midpoint_inverted_pairs.csv`: section 10.
- `phase_1_3c_checks.json`, `phase_1_3c_diagnostics.json`, `fingerprints.json`, and `charts/01–07`.

## 2. Definitions (fixed in the config before the run)

**Pairing.** A pair is two visit rows of the same `run`, which makes them the same vehicle, trip, service date, live route and pattern. Their `scheduled_order` must differ by exactly 1, and the extractor asserts all six identity columns are equal.
- Adjacent rows whose order differs by more than 1 become `skipped_stop_not_bridged`: 644 pairs. Nothing is bridged.
- A loop's repeated stop is a different scheduled order with its own `visit_occurrence`, so repeats stay distinct.
- A run is one direction of one pattern, so opposite directions cannot be combined.
- Live-only routes and no-pattern runs have no visit rows (Phase 1.3B exceptions at run level), so they never enter.
- No timetable time is read anywhere.

**Arrival-to-arrival.** Both endpoints must be `strong_arrival` or `moderate_arrival`. `departure_only` is never used as an arrival.
- lower = B.arrival_lower_ts − A.arrival_upper_ts
- upper = B.arrival_upper_ts − A.arrival_lower_ts

`quality_group` records strong_strong, strong_moderate or moderate_moderate. This target includes the dwell at A by definition.

**Passage-to-passage.** Both endpoints must be `passage_only`, with the same formula on the passage bounds. This target measures movement between the two stops' reference positions. It is not a passenger-service arrival.

**Dwell.** One strong or moderate visit with all four bounds observed (10,412 of 1,469,813 candidates were censored on one side and give no row).
- lower = departure_lower_ts − arrival_upper_ts
- upper = departure_upper_ts − arrival_lower_ts

**Interval semantics.** The true travel or dwell time lies in [lower, upper], given that the 1.3B bounds bracket the true event times. Width = upper − lower is the sum of the two endpoint bracket widths.
- A **lower bound ≤ 0** means the two endpoint intervals overlap, so the data cannot show the time was positive. The row is kept, flagged `non_positive_lower`, and given the tier `overlapping_or_non_positive_bounds`. It is never replaced by a midpoint.
- **No target anywhere is a midpoint difference.** No midpoint column is stored, and the checker asserts this.

**Units and time.** Durations are in seconds. Timestamps are Unix seconds UTC (integers); IST = UTC + 05:30. `service_date` is the raw collection file's date, as in Phase 1.3A.

### Quality tiers and pair statuses (never collapsed)

| Tier / status | Meaning | Count | Denominator |
|---|---|---|---|
| strong_arrival_interval | both endpoints strong arrivals, lower > 0 | 1 | 34,474,990 consecutive pairs |
| moderate_arrival_interval | ≥ 1 moderate endpoint, lower > 0 | 108,208 | same |
| overlapping_or_non_positive_bounds (arrival) | arrival pair, lower ≤ 0 | 4,303 | same |
| passage_interval | passage pair, lower > 0 | 9,391,024 | same |
| overlapping_or_non_positive_bounds (passage) | passage pair, lower ≤ 0 | 3,381,192 | same |
| insufficient_gps_evidence | worst endpoint insufficient or no observed passage | 16,148,658 | same |
| ambiguous_endpoint_association | worst endpoint ambiguous (traffic or stop association, or pattern) | 3,740,861 | same |
| endpoint_type_mismatch | one arrival endpoint, one passage endpoint | 1,594,738 | same |
| invalid_route_or_order_association | an endpoint is invalid or excluded in 1.3B | 100,903 | same |
| missing_endpoint_evidence | an endpoint is departure_only | 5,102 | same |
| skipped_stop_not_bridged | adjacent rows not consecutive in the pattern | 644 | 34,475,634 adjacent rows |
| dwell_interval_strong / dwell_interval_moderate | dwell at a strong or moderate visit | 30,896 / 1,428,505 | 1,469,813 arrival visits |

A non-target pair gets exactly one status: the first that applies, in the order invalid > ambiguous > insufficient > missing > mismatch (the worst endpoint wins).

### Waterfall (each line reconciles exactly)

1. Visit rows: 35,724,245.
2. Adjacent visit-row pairs: 34,475,634. This is visits minus runs.
3. Skipped-stop pairs (not bridged): −644.
4. Consecutive stop pairs: **34,474,990**, which split into:
   - arrival targets: 112,512 (0.33 %);
   - passage targets: 12,772,216 (37.0 %);
   - no target: 21,590,262 (62.6 %; statuses above).
5. Positive-bounded travel times: 108,209 arrival + 9,391,024 passage.

## 3. Prediction cutoff and leakage

The three datasets are **label evidence**. Phase 1.3B classified events using observations up to `evidence_last_ts`, which can lie after the event, so anything 1.3B computed is label-only.

The cutoff is the last observation *before* the bus reached the from-stop:
- `A.arrival_lower_ts` for arrival targets;
- `A.passage_lower_ts` for passage targets;
- `arrival_lower_ts` for dwell.

Every row stores four times:
- `cutoff_ts`;
- `label_available_ts`, the latest of both endpoints' `evidence_last_ts` and all four bounds: the earliest time the label could be known;
- `source_first_ts` and `source_last_ts`, the earliest and latest bound used.

`cutoff_hour_ist` and `cutoff_weekday` are computed from `cutoff_ts` only. On every row, `source_last_ts > cutoff_ts` and `label_available_ts ≥ source_last_ts`.

| Column group | At the cutoff? | Use |
|---|---|---|
| route_id, route_short_name, pattern_id, stop IDs, stop_sequence, scheduled_order, visit_occurrence, segment_length_m | yes (static) | candidate context |
| service_date, cutoff_ts, cutoff_hour_ist, cutoff_weekday, vehicle_id, trip_id, run | yes | candidate context (`run` and `vehicle_id` for grouping and splits) |
| travel_time_lower_s / upper_s, interval_width_s, quality tier and group, flags | no | **label** |
| from/to bounds, from/to category, event IDs, label_available_ts, source_first/last_ts | no | **label provenance** |
| pattern_association, run_class, run_observed_m_lo/hi, route_confidence, is_terminal | no (they use the whole run) | **diagnostic only** |

The checker requires every column outside the label and provenance groups to be in the config's declared context list. A mutation that adds a to-stop-derived column fails the schema check.

**One exception, explained.** On 46 rows, the to-stop's *lower* bound comes before the cutoff. These are exactly the 1.3B midpoint-inverted pairs (section 10): the bus was already near B before the last pre-A observation. That observation is label evidence, not a feature, and every such row has a non-positive lower bound and the inversion flag. The checker allows early to-stop evidence only on such rows, and a mutation confirms a positive row with early evidence is rejected.

## 4. What the labels look like

All figures come from `phase_1_3c_diagnostics.json`.

**Interval widths (chart 01).**

| Target | n | Median width (s) | p90 (s) |
|---|---|---|---|
| Passage | 12,772,216 | 66 | 120 |
| Arrival, moderate–moderate | 110,937 | 77 | 131 |
| Arrival, strong–moderate | 1,574 | 98 | 143 |
| Dwell, moderate | 1,428,505 | 86 | 132 |
| Dwell, strong | 30,896 | 256 | 396 |

Strong dwell intervals are wide because a strong arrival is a long stop, often at a terminal. No label is more precise than about one GPS step on each side.

**Non-positive lower bounds.**

| Target | Non-positive | Total | Share |
|---|---|---|---|
| Passage | 3,381,192 | 12,772,216 | 26.5 % |
| Arrival, strong–strong | 0 | 1 | — |
| Arrival, strong–moderate | 35 | 1,574 | — |
| Arrival, moderate–moderate | 4,268 | 110,937 | — |

For passage, these are short stop pairs where both brackets span the gap. Dwell: 1,401,018 of 1,459,401 (96.0 %) have lower bound 0, because one slow GPS point near the stop cannot prove the bus stopped at all. Dwell labels are informative mainly as **upper** bounds (chart 05: intermediate stops, n = 597 strong and 1,215,985 moderate).

**Speed consistency (positive passages).** The slowest speed consistent with each interval (length / upper bound) has median 14.4 km/h. The fastest (length / lower bound) has median 33.5 km/h. By hour (chart 03), the slowest-consistent median falls from about 20 km/h at 02–03 IST to 13.3 km/h at 18 IST, a plausible daily traffic profile.

**Arrival vs passage on the same pairs (chart 04).** 5,261 stop pairs have ≥ 5 arrival and ≥ 20 passage observations. On these, the median arrival lower bound exceeds the passage one by a median of 60.5 s, and in 99.3 % of pairs it is at least as large. This is what the definitions predict, since arrival-to-arrival includes the dwell at A. It is a useful internal consistency check between two independently classified event types.

**Repeatability (chart 07).**
- Passage: 88,474 stop pairs have at least one positive interval. The median pair has 50 observations from 25 vehicles over 21 service days. **63,191 pairs have ≥ 20 positive observations over ≥ 5 days.**
- Arrival: 24,879 pairs, median 2 observations; only 860 reach that bar.

**Run class and route confidence.**

| Run class | Passage rows | Non-positive share | Slowest-consistent median |
|---|---|---|---|
| Full trips | 9,299,505 | 26.7 % | 14.5 km/h |
| Partial trips | 3,472,711 | 25.8 % | 14.2 km/h |

Partial trips behave like full ones, so they are kept and marked. Route-confidence classes (high 10.6 M / medium 1.7 M / low 0.45 M / insufficient 19.6 k passage rows) show similar speeds (14.3–16.3 km/h medians). `route_confidence` is still carried so a later phase can stratify.

**Representative pattern (chart 06).** 2232|shp_3_1299: 78 stop pairs, 40,707 positive passage and 152 positive arrival intervals. Arrival intervals sit above passage intervals pair by pair, as expected.

**Coverage.**
- 2,305 of 2,351 routes have positive passage intervals; 1,935 have positive arrival intervals.
- The median route has 1,853 positive passage intervals.
- Chart 02 shows where all 34.5 M consecutive pairs end up.

### Flags (none deletes a row)

| Flag | Arrival | Passage | Dwell |
|---|---|---|---|
| implausibly_fast (> 80 km/h even at the upper bound) | 2 | 337 | — |
| very_slow (< 2 km/h even at the lower bound) | 2,751 | 4,223 | — |
| outlier (pair has ≥ 20 obs and the interval cannot overlap the bulk, 3 × IQR) | 467 | 28,711 | 7,698 |

All thresholds were declared in the config before the run. The 80 km/h value is Phase 1.3A's segmentation jump limit; 2 km/h and 3 × IQR were declared choices. No sensitivity analysis was run, because no threshold filters anything: each only sets a flag. The very_slow count on arrivals (2.4 % of rows) is expected, since arrival-to-arrival contains a dwell.

## 5. What the data supports

- **Segment-level travel time as an interval-censored target**, from passage-to-passage intervals: 9.39 M positive intervals on 88,474 stop pairs, 63,191 of them well-repeated over ≥ 5 days. This is enough for a segment model with time-of-day and route/pattern context, provided the loss or evaluation respects the interval (for example interval-censored likelihood, or coverage of [lower, upper]).
- **Arrival-to-arrival as a smaller evaluation set** closer to what a rider experiences: 108,209 positive intervals, but sparse per pair (median 2). It suits checking, not training per stop pair.
- **Upper bounds on dwell** at 1.46 M visits. Where a lower bound exists, 58,383 visits.
- **Honest uncertainty.** Every row carries its width, tier, flags and provenance back to 1.3B event IDs.

## 6. What it does not support

- **Point travel times below about one GPS step.** Widths are mostly 55–120 s. A midpoint would invent precision the data do not have.
- **Strong-only arrival targets.** There is 1 strong–strong pair, because strong arrivals cluster at terminals and are rarely adjacent.
- **Dwell durations as point values**, or proof that the bus stopped at all at 96 % of visits.
- **The 21.6 M non-target pairs (62.6 %).** These do not mean the bus never travelled those segments. They mean the GPS evidence could not bracket both endpoints; insufficient GPS alone accounts for 46.8 % of consecutive pairs. Coverage is therefore uneven by route and stop pair, and any model needs to be evaluated per pair coverage.
- **Timetable adherence.** No timetable time is used.
- **Generalisation beyond the 24 collected service days**, or to routes absent from the static GTFS.

## 7. Uncertainty and filtering decisions

1. Intervals are kept whole: no midpoints, no clipping of negative lower bounds, no deletion of outliers.
2. Overlapping intervals are kept as their own tier. Dropping them would bias toward long segments: short segments are exactly the ones whose brackets overlap.
3. Departure-only, ambiguous, insufficient and invalid endpoints never become targets, and are counted by status.
4. Mixed arrival/passage pairs are not converted. One endpoint measured at a stop and one at a reference position measure different things, so these pairs are counted as `endpoint_type_mismatch`.
5. Partial trips are kept and marked with `run_class` and the observed measure range.
6. Every threshold was declared in advance, and every one only flags.

## 8. How to explain it to the panel

"The GPS feed never tells us exactly when a bus reached a stop. It tells us the last ping before and the first ping after. So every travel time we derive is an interval: 'between 40 and 106 seconds', not '73 seconds'.

We pair only consecutive stops on the same trip of the same bus. We never skip a stop or mix directions. We keep three kinds of label apart:
- stop-to-stop movement, which we have 9.4 million times;
- rider-style arrival-to-arrival, which we have 108 thousand times;
- time spent at a stop, which we can bound at 1.5 million visits.

When the uncertainty is larger than the trip itself, we say so instead of guessing. Every number traces back to raw GPS rows and is reproduced byte-for-byte by an independent rerun. The consistency checks hold:
- arrival-to-arrival is about a minute longer than passage on the same stops, which is the dwell;
- speeds drop at the evening peak."

## 9. Validation and reproducibility

All validation ran from a **clean git worktree** at the final commit, sequentially, with logs in `/home/claude/results/traveltimes_phase1_3c_validation/`. The independent checker (`tests/traveltimes/checks_1_3c.py`) never imports the extraction code. It reads the Phase 1.3B visit rows itself and recomputes everything.

- **Unit tests (synthetic, 9):** arithmetic and groups; strong–strong tier and overlap; skipped stop; mixed types and departure_only; status priority; runs not cross-paired and loops distinct; midpoint inversion only flagged; cutoff and label time; speed flags.
- **Output tests (5) on every row of every dataset:**
  - event IDs exist; same run, vehicle, trip, date, route and pattern; pattern prefix equals route; order + 1;
  - stop IDs, sequence and occurrence match 1.3B; endpoint categories are allowed; bounds are copied exactly;
  - arithmetic, width, overlap flag, tier and group are right; targets are not midpoint differences;
  - cutoff equals the from-stop lower bound; context hour and weekday come from the cutoff; label times are ordered;
  - per bucket, target counts and statuses equal an independent recount from 1.3B, and pair IDs are complete and unique;
  - coverage and summary tables reconcile; schemas are exact; no timetable or midpoint column exists;
  - all previous-phase fingerprints are unchanged.
- **Mutation tests:** wrong stop order, wrong run (with a consistently re-encoded ID), opposite-route endpoint, duplicate, arithmetic +1 s, lower > upper, midpoint targets, missing overlap flag, cutoff at the to-stop, context from the to-stop, label at the cutoff, to-stop evidence before the cutoff on a positive row, an excluded endpoint promoted, moderate relabelled strong, and an extra leakage column. Each must be rejected, with two unmodified controls that must pass.
- **Raw-GPS audit:** a seeded sample of 300 rows per tier. It checks that bounds are actual raw observations in time order, that evidence lies near both stops, that the straight-line distance fits the segment, and that dwell observations sit at the stop.
- **Rerun B** (PYTHONHASHSEED=202 vs 101, separate output folder): SHA-256 of every output file compared with run A.

Two corrections were made to validation code during this phase, not to the extraction:
- The first clean-worktree test run failed on 46 rows. The checker had assumed every bound of a pair lies after the cutoff. These rows are exactly the midpoint-inverted pairs (section 10), so the check was tightened: source times must equal the recomputed bound extremes, and early to-stop evidence is allowed only on non-positive, inversion-flagged rows. A mutation case for this was added.
- The wrong-run mutation was caught by the pair-ID check instead of the run check. It now re-encodes the ID, so the endpoint-run check itself is exercised.

The audit's summary writer also had a JSON key bug, which was fixed.

### Results (clean worktree at aa51ddc; extraction code identical to the run-A commit)

| Check | Result |
|---|---|
| pytest tests/traveltimes (9 synthetic + 5 full-output) | **14 passed** in 1,139 s (every row of all three datasets, all 16 buckets) |
| Mutation tests (bucket 5) | **17/17 as expected**: 2 controls pass, 15 corruptions rejected |
| Raw-GPS audit (seed 13, 300 per tier; 1,801 rows) | **all checks true**: bounds are raw observations in time order, evidence near both stops, straight line ≤ segment + 60 m, dwell points at the stop |
| Rerun B vs run A (PYTHONHASHSEED 202 vs 101) | **35/35 files byte-identical**, charts and diagnostics included |
| Previous-phase fingerprints (GTFS, raw GPS, 1.1–1.3B outputs and validation) | unchanged before and after the run |
| Run A resources | 1,338 s, peak 4.64 GB RAM |

The mutation "to-stop evidence before the cutoff on a positive row" was rejected by the bound-copy check (its to-stop bound no longer matched 1.3B) rather than by the label-time check; either rejection is correct. Logs, the first (failed) attempt's logs, the rerun comparison and a SHA-256 manifest of all outputs and code are in the validation folder.

## 10. The 56 Phase 1.3B midpoint-inverted pairs

Phase 1.3B found 56 consecutive event pairs within a run where the later stop's representative midpoint is *earlier* than the earlier stop's, while the strict order (1.3B's own check) holds because their intervals overlap. Phase 1.3C traced each one (`evidence/phase_1_3b_midpoint_inverted_pairs.csv`):

- **46 became same-type targets:** 1 arrival-to-arrival and 45 passage-to-passage. Every one has a non-positive lower bound (−44 to −132 s), tier `overlapping_or_non_positive_bounds`, and `midpoint_order_inverted = true`. The upper bounds stay valid and positive.
- **10 joined an arrival and a passage event:** 7 moderate_arrival → passage_only and 3 passage_only → moderate_arrival. These are `endpoint_type_mismatch` and give no target.

So these pairs cannot produce a wrong positive travel time. No order was forced by midpoints. A model that treats lower ≤ 0 as "≥ 0" (interval-censored) uses them correctly, and one that needs positive bounds excludes them by tier.

## 11. Limitations

- The labels inherit Phase 1.3B's classification, so its limits carry over: thresholds, run segmentation and stop working coordinates. Phase 1.3C does not re-judge 1.3B categories.
- Strong arrival evidence is almost absent away from terminals. Arrival-to-arrival is therefore effectively moderate-quality.
- The raw-GPS audit is a sample (seeded, 300 per tier), not exhaustive. The output tests are exhaustive against 1.3B, not against raw GPS.
- Speed flags use the reference-line distance between stop measures. Where Phase 1.3A geometry is approximate, the speeds are too.
- No sensitivity analysis was run on the 2 km/h, 80 km/h or 3 × IQR flag thresholds. They change no counts except the flags themselves.
- 24 service days. Day-of-week effects rest on about 3 to 4 days per weekday.

## Rejected alternatives

| Alternative | Why rejected |
|---|---|
| Midpoint differences as targets | They invent precision and break on the 56 inverted pairs |
| Clipping lower bounds at 0 or dropping overlapping rows | Hides uncertainty and biases toward long segments |
| Bridging a missing stop by summing across it | Forbidden by the brief, and it mixes evidence quality |
| Converting arrival↔passage mixed pairs with an assumed dwell | Would add an unmeasured quantity |
| Deleting outliers | Flagged instead; the decision belongs to the modelling phase |
