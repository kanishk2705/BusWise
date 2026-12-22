# BusWise Phase 1.3B: GPS-observed stop arrival, departure and passage events

**Date:** 22 Dec 2026.

**Code:** `kanishk2705/BusWise`. Outputs were produced by commit `325237a` from a clean checkout. Tests were run at `4fae64e`; the only later change is a test fix, so the extraction code is identical.

**Thresholds:** predeclared in `phase_1_3b_config.json`, committed (`0958639`) before any event output existed, and never changed since. Two description texts were later clarified to say how the loop rule and the progress rule apply the existing Phase 1.3A 30 m back tolerance.

**Inputs:** fixed, from Phase 1.3A approved at `ddd6a5c`. No model was trained, and no arrival label or time was taken from the timetable.

## 1. Summary

- **Scope.** All 1,277,920 full and partial trip runs on GTFS route IDs were scanned against the stops of their reconstructed directional pattern.
- **Expected visits.** A run is expected to visit every pattern stop inside the stretch of route it was actually observed on. That gives **35,724,245 expected stop visits**, and every one is classified exactly once:

  | Class | Visits | Share of expected visits |
  |---|---|---|
  | Arrival evidence (strong 36,728; moderate 1,433,085; departure only 10,303) | 1,480,116 | 4.14% |
  | Passage only | 19,961,326 | 55.88% |
  | Ambiguous | 2,173,066 | 6.08% |
  | Insufficient, unobserved or excluded | 12,109,737 | 33.90% |

- **Times are intervals.** Every event time is a pair of real GPS observation times of the same run. The median arrival interval is 33 s and the 90th percentile 87 s; the median passage interval is 33 s and the 90th percentile 60 s. The representative time is a declared midpoint convention, never presented as an observed instant.
- **Arrival evidence is scarce at ~33 s sampling.** A dwell at a stop usually lasts less than one sampling interval, so it is rarely caught on two consecutive observations (the strong-arrival rule). Most arrival evidence is therefore a single slow observation at the stop (moderate). The thresholds were not loosened to change this.
- **Untouched.** Live-only route IDs (232 IDs, 60,836 runs) have no validated GTFS stop sequence and produced no events. No Phase 1.1–1.3A input or output changed.
- **Status.** These are derived observations with measured uncertainty, **not independently verified ground truth**.

## 2. Prerequisites inspected

| Source | Fields used | Units / identifiers | Limitation noted |
|---|---|---|---|
| Phase 1.3A segmentation (`segments/bXX_<date>.parquet`) | `run, route_id, trip_id, vehicle_id, ts, x, y, hd, day` | `ts`: Unix seconds UTC (int64). `x,y`: local equirectangular metres (lon·KX, lat·KY). `hd`: movement bearing in degrees, set only after ≥15 m of movement | A run never crosses a gap >600 s, an implied jump >80 km/h, or a change of vehicle, route, trip or day (verified exhaustively in the 1.3A corrections). Within-run interval: median 33 s, p75 55 s, p90 99 s, p95 187 s. |
| Phase 1.3A `evidence/route_runs.parquet` | `run, route_id, vehicle_id, trip_id, date, run_class, t0, t1` | `date` = service date of the raw file | Only `full_trip` / `partial_trip` runs are scanned. |
| `reconstructed_stop_sequences.csv` | `pattern_id, scheduled_order, stop_sequence, gtfs_stop_id, visit_occurrence, is_terminal, measure_on_reference_m, route_order_status, heading_check, stop_support_status, working_lat/lon` | Measure in metres along the route reference (longest GTFS shape, densified to 5 m) | Off-route and order-conflict stop rows have no reliable measure, so they are excluded per visit. |
| `route_reconstruction_metrics.csv`, `route_id_reconciliation.csv` | reference length, route confidence; match status | | 232 live-only IDs; route confidence is context only, never evidence of an arrival. |
| Phase 1.2F inventory | `working_lat/lon`, `coordinate_decision`, `official_*`, `proposed_*` | WGS84 degrees | 17 approved corrections; deferred stops keep their official coordinates (checked on every event row). |
| GTFS v32 shapes | pattern shapes, for association | | One shape per pattern. |
| Raw positions | used only by the independent audit | `speed` field never read (known unreliable) | |

The reference line is rebuilt with the Phase 1.3A rule, and its length is asserted equal to `reference_length_m` for every route.

## 3. Event definitions

The five kinds the brief asks to distinguish, and how each is recognised in this data:

1. **GPS passage near a stop.** The run's projected positions cross the stop's measure between two observations at most 120 s apart, with at least one of them within 100 m along the route and within 150 m of the stop, and no unprojected observation between them.
   - Crossing alone (both observations far from the stop, or a wider gap) is *insufficient evidence*.
   - A visit is never inferred because a stop lies between two observations.
2. **Deceleration or stopping evidence.** This is either a *stationary episode* (two or more consecutive observations of the run linked by steps ≤15 m) or a *slow point* (one observation whose two adjacent intervals, each ≤120 s, average ≤10 km/h). Speeds are derived from positions; the feed's `speed` field is not used.
3. **Supported arrival.** Stopping evidence in the stop's inner zone (≤40 m along the route and ≤50 m from the stop's working coordinate), with the stop being the nearest pattern stop by a clear margin, and the evidence not behind the run's progress.
   - **Strong:** a stationary episode, an arrival bound ≤120 s wide, free-flow movement (≥15 km/h) within ±300 m of the stop in the same run (or a terminal stop), and a dwell ≤300 s (or a terminal stop).
   - **Moderate:** a single slow observation, or an episode whose arrival bound is wider than 120 s.
4. **Departure.** The end of the same stationary episode or slow point.
5. **Ambiguous or unobservable.**
   - Stopping 40–80 m from the stop (outer zone).
   - No free-flow movement within ±300 m (a queue or congestion).
   - A dwell longer than 300 s at an intermediate stop.
   - One stopping episode about equally near two pattern stops (within 15 m of each other's distance).
   - A stop not shared by tied patterns.
   - No observation near the stop, a wide gap, or the bus observed off the route between the bracketing observations.

**Time convention:**

| Event | Lower bound | Upper bound |
|---|---|---|
| Arrival | last observation before the dwell | first dwell observation |
| Departure | last dwell observation | next observation |
| Passage | last observation before the crossing | first observation after it |

- `event_ts_repr` is the midpoint of the named event's bounds, labelled by `event_ts_kind`. It is a convention, not an observed instant.
- A bound that the run cannot observe is left empty, with `arrival_censored = left_censored_run_start` or `departure_censored = right_censored_run_end`.
- Every bound is a raw observation timestamp of the same run.
- Scheduled times are never read.

**Evidence window.** Classification uses only the run's observations from the first one reaching 300 m before the stop to the last one before passing 300 m beyond it. `evidence_first_ts` and `evidence_last_ts` record that window. Because these bounds can lie after the arrival, the classification depends on observations after the arrival instant, and every row says so explicitly. No later trip outcome is used.

## 4. Detector

1. **Projection.** Points are projected onto the route reference with the Phase 1.3A heading-aware projection (≤100 m lateral, heading within 90°).
   - A stationary point inherits the heading of the run's nearest earlier (else later) moving point, so it cannot snap to the opposite leg of an out-and-back road.
   - Where the reference passes the same place twice in the same direction (256 of 2,574 GTFS routes), the pass is chosen by the run's own progress (the 1.3A 30 m back tolerance). 199,703 points in 95,104 runs were resolved this way. Unresolvable points stay unprojected.
2. **Pattern association.** A run is associated with the pattern(s) of its own route ID whose own shape lies within 40 m of the largest share of its projected points.
   - Opposite directions are different route IDs and are never candidates.
   - Ties within 0.02 are recorded (`pattern_association = tied`, `pattern_candidates`). Stops common to all tied patterns are scanned under the first pattern ID; others become `ambiguous_pattern`.
   - Runs below a 0.8 share match no pattern and become run-level exceptions.
   - Result: 1,101,827 unique, 146,976 tied, 29,117 with no match.
3. **Expected visits.** Every in-order pattern stop whose measure lies inside the run's observed extent (±40 m).
4. **Evidence items.** Each stationary episode or slow point is assigned to at most one stop: the nearest scanned stop of the same run.
   - An item lying more than 30 m behind the furthest position the run has already reached is a later revisit (typically a wait at the starting terminal after the trip). It is never assigned (`behind_run_progress`: 515,842 items).
   - One physical stop can therefore not produce two arrivals, a stop is never given evidence from after the bus had left it, and a loop's second visit has its own measure and its own row.

### Defect found during validation and fixed

The first full run assigned evidence items by position only. The new order check found 11,016 consecutive event pairs (of 20.2 million) where a later stop's whole time interval lay before an earlier stop's. In every case examined, a slow point or wait from later in the same run (median 1.8 h later, often back at the starting terminal) had been given to a stop the run had already passed.

The progress rule above fixes it, using the existing 30 m tolerance. A synthetic test fails without the rule and passes with it, and a mutation case injects an order violation. After the fix, order violations dropped to **0**. Category changes from the fix:

| Category | Before | After |
|---|---|---|
| strong_arrival | 38,349 | 36,728 |
| moderate_arrival | 1,452,842 | 1,433,085 |
| ambiguous_stop_or_traffic | 2,212,736 | 2,168,494 |

The pre-fix outputs were replaced.

Two smaller field corrections were made at the same time, with no category effect:
- `heading_diff_deg` now measures direction agreement where the observation lies on the route; the angle at the stop is kept as `heading_diff_at_stop_deg`.
- An infinite `lateral_offset_m` on some episodes was replaced by the episode's closest projected point.

## 5. Results

Category counts and shares of the 35,724,245 expected visits. The detailed reasons are in `phase_1_3b_category_reasons.csv`.

| Category | Visits | % | Reasons (count) |
|---|---|---|---|
| strong_arrival | 36,728 | 0.10 | stationary episode at the stop, bounded ≤120 s |
| moderate_arrival | 1,433,085 | 4.01 | single slow observation at the stop (1,401,018); episode with a wider bound (32,067) |
| departure_only | 10,303 | 0.03 | run starts at the stop: arrival censored |
| passage_only | 19,961,326 | 55.88 | observed passing without stopping evidence |
| ambiguous_stop_or_traffic | 2,168,494 | 6.07 | stopped in the outer zone (1,172,250); queue / no free flow (986,545); long intermediate dwell (9,699) |
| ambiguous_stop_association | 4,540 | 0.01 | one episode between two close stops |
| ambiguous_pattern | 32 | 0.00 | stop not common to tied patterns |
| insufficient_gps_evidence | 10,007,932 | 28.01 | no observation near the stop (6,245,195); bracket >120 s (3,215,162); run starts or ends at the stop (547,575) |
| no_observed_passage | 2,029,980 | 5.68 | bus off the reference between the bracketing observations |
| invalid_or_excluded | 71,825 | 0.20 | stop not placed in order in Phase 1.3A (off_route 64,875; order_conflict 6,950) |

**Denominators.** Every share in the coverage files names its denominator: `expected_visits` = associated scanned runs whose observed extent covers the stop.
- `stop_visit_coverage.csv`: one row for each of the 109,660 pattern stops.
- `route_arrival_coverage.csv`: one row for each of the 3,498 patterns plus the 232 live-only IDs.
- `stop_arrival_daily_metrics.csv`: one row for each of the 25 service dates.

**Stopping evidence away from stops.** 9,282,666 stopping items (signals, congestion, layovers) were found away from any stop and were not assigned. They are counted in `evidence/evidence_items_summary.csv`.

**Charts** (`charts/`):
- `01`: visit evidence by route confidence;
- `02`: width of the time bounds;
- `03`: a stop map of arrival-evidence and ambiguity shares;
- `04`: one run's time–distance trace with every classified visit (chosen by a fixed rule);
- `05`: daily expected visits by evidence class, with the missing days shown.

## 6. Limitations, quantified

| Limitation | Measured impact (denominator in brackets) |
|---|---|
| ~33 s sampling | Arrival bound: median 33 s, p75 55 s, p90 87 s; 57.3% ≤33 s, 97.8% ≤120 s (1,469,813 strong + moderate arrivals). 17.5% of expected visits had no observation within 100 m of the stop, and 9.0% were crossed only across a gap >120 s (35,724,245). Short dwells appear as single slow points: 1,401,018 vs 36,728 strong. |
| Missing collection days | 25 of the 34 days from 14 Nov to 17 Dec were collected; 7–15 Dec (9 days) are missing and have no events. 14 Nov and 16 Dec are partial days (chart 05). |
| Partial trips | Partial-trip runs give 9,934,788 of the expected visits (27.8%). Their category shares are close to those of full trips (arrival evidence 4.52% vs 3.99%; insufficient 28.00% vs 28.02%). 547,575 visits are insufficient because the run starts or ends at the stop. |
| Route IDs without GTFS correspondence | 232 live-only route IDs, 60,836 runs (31,753 full/partial), 1,322,570 points: no events (route-level exceptions). 29,117 GTFS-route runs matched no pattern shape (run-level exceptions). |
| Stops with weak or no evidence | Of 6,862 pattern stops: 182 have no expected visit, 160 have expected visits but nothing observed near them, 885 have no arrival evidence, and 5,001 have arrival evidence in <5% of their expected visits (`stop_visit_coverage.csv`). |
| Closely spaced stops | Visits to stops with another pattern stop within 80 m (95,840 visits): 4.74% ambiguous two-stop association vs 0.00% elsewhere; arrival evidence 2.81% vs 4.15%. |
| Opposite-direction stops | Visits to stops with a Phase 1.2B opposite-direction partner within 60 m (21,045,110 visits): category shares match the other stops (14,679,135 visits) within 1.1 percentage points (arrival evidence 3.91% vs 4.48%; ambiguous 5.73% vs 6.60%), so there is no sign of direction confusion. Every event's observation is within 90° of the route bearing where it lies. Against the bearing at the stop, 319,833 of 21,441,442 events (1.49%) differ by >90°: turns and terminal U-turns next to stops. |
| Signals, congestion, terminal dwell | 1,172,250 visits stopped near but not at the stop; 986,545 were in queues with no free flow; 9,699 had a long dwell at an intermediate stop; all are ambiguous, never arrivals. 9,282,666 stopping items lay away from stops. At terminal stops (773,532 visits), arrival evidence is 34.07% and ambiguity 13.85%, against 3.48% and 5.91% at other stops; a layover gives one event per run, never repeated arrivals. |
| Route reconstruction confidence | Arrival evidence is 4.23% / 3.94% / 3.44% / 2.72% of expected visits on high / medium / low / insufficient-evidence routes (28,910,551 / 5,154,595 / 1,598,491 / 60,608 visits). No-observed-passage rises to 26.36% on low-confidence routes. Confidence is never used as evidence of an arrival. |
| Representative time order | Of 20,213,301 consecutive event pairs, 56 have a later stop with an earlier midpoint. All 56 have overlapping intervals; 0 have a later stop observed entirely before an earlier one. |

## 7. Validation

All validation code is independent of the extractor: `tests/arrivals/checks_1_3b.py` restates every rule from the config and imports nothing from `scripts/arrivals`.

**Tests**
- Command: `python3 -m pytest tests/arrivals -v -rA -s -p no:cacheprovider`, run from a clean checkout of `4fae64e` (0 uncommitted lines).
- Result: **23 passed, 0 failed, in 234 s** (log: `phase_1_3b_test_execution.log`).
- 16 synthetic edge cases: dwell vs passage; distant or wide-gap crossings; outer-zone stops; one episode between two close stops; queues; terminal start (censored arrival); long dwell; loop revisits in order; return-leg dwell not given to the outbound stop; no-pattern runs; tied and preferred patterns; one row per run and stop; and the later revisit behind progress.
- 7 output tests over **every row**:
  - all 21,441,442 event rows pass the independent checks, including every time bound found among the same run's raw observations;
  - all 14,312,152 exception rows pass;
  - coverage, route and daily tables equal a recount of events + exceptions;
  - live-only routes have no events;
  - 1,239 repeat-visit arrivals are kept and ordered;
  - the CSV exports match the parquet rows;
  - inputs and previous phases are unchanged.

The first attempt at the fixed commit (`325237a`) failed only the CSV-header test: the test compared a quoted header name unquoted. The test was corrected (`4fae64e`; no extraction change), and that log is kept as `phase_1_3b_test_execution_first_attempt_325237a.log`.

**Checks performed on every event row:**
- unique event IDs, with no run in two buckets;
- valid route, pattern, run, vehicle, trip, date and stop references (GTFS stop ID, `stop_sequence` and visit occurrence equal the Phase 1.3A pattern stop);
- every arrival, departure and passage bound is a raw observation of the same run, inside the run's [t0, t1];
- lower < upper, and arrival ≤ departure;
- `event_ts_repr` equals the stated midpoint;
- no duplicate (run, pattern stop) row, and no stationary episode on two stops;
- the pattern belongs to the event's own route (no direction merge), and direction agreement ≤90°;
- working coordinates equal the approved inventory, and deferred stops sit at their official coordinates;
- the predeclared rules for each category re-checked from the row's own evidence;
- strict chronological order along each run (0 violations).

On every exception row: no representative time, and no arrival or departure time on unobserved, excluded or insufficient visits.

**Mutation tests** (`phase_1_3b_mutation_test.log`, `phase_1_3b_mutation_results.json`). Faults were injected into in-memory copies of bucket 5's real rows. **23 of 23 cases behaved as expected**: both controls pass, and each of these faults is detected with the named rule:
- a duplicate event, and a second event for the same run and stop;
- reversed arrival bounds, and a departure before the arrival;
- a bound shifted 7 s off any observation, and a bound outside its run;
- a midpoint replaced by an exact bound;
- a wrong GTFS stop ID;
- an event moved to another route's pattern, and the heading against the route;
- a passage relabelled as a strong arrival, a single slow point relabelled as strong, a strong arrival 75 m from the stop, and a wide-interval arrival relabelled as strong;
- an arrival time attached to a passage;
- a deferred stop given its proposed coordinate;
- an event on a live-only route;
- one episode copied to a second stop;
- two passages swapped in time (order violation);
- an arrival time filled in for an unobserved visit, and a representative time on an insufficient visit.

**Independent raw-GPS audit** (`phase_1_3b_audit_results.json`, `phase_1_3b_audit_sample.csv`). A seeded stratified sample of 400 events per event category (1,600 in all) was re-derived from the **raw position files**, using haversine distances only (no pipeline code, no projection, no `speed` field). **All checks true:**
- for all 1,600 events, every bound is a raw observation of that vehicle, trip and route;
- for all 1,200 arrival and departure events:
  - the dwell observations are linked by steps ≤15 m;
  - the mean dwell position is within 50 m of the stop;
  - the arrival lower bound is the immediately preceding observation;
  - the departure upper bound is the next observation;
- for all 400 strong arrivals, there are ≥2 dwell observations and an interval ≤120 s;
- for all 400 passages:
  - the bounds are consecutive raw observations ≤120 s apart;
  - one bound is within 150 m of the stop;
  - there is no stationary pair at the stop.

**Inputs unchanged.** SHA-256 of all 604 files of the GTFS feed (8), the raw GPS data (60), Phase 1.1 (18), Phases 1.2A–F (76), the Phase 1.3A outputs (17) and the 1.3A segmentation (425) was taken before and after both runs, and is identical (`fingerprints.json`: `unchanged: true`). The deferred-coordinate, live-only and timetable restrictions are enforced by the checks above.

## 8. Reproducibility

Two complete runs from a clean checkout of `325237a`, each a fresh process with a different `PYTHONHASHSEED` (101 and 202), on 2 CPUs and 8 GB:

| Stage | Run A time |
|---|---|
| Extract | 10 min |
| Assemble | 17 min |
| Charts | 23 s |

Every file was compared by SHA-256 (`phase_1_3b_rerun_comparison.csv`): **97 of 98 identical**. That covers all 34 evidence parquets, both gzip CSV exports (2.2 GB and 1.4 GB), the coverage, daily and checks files, the fingerprints, the 5 charts and the 48 extraction work files. The one difference is this report, which is written by hand and not produced by the pipeline.

**Exact commands** (run A; run B used `workB`, `outB` and seed 202; the full script is `run_all.sh`):

```
PYTHONHASHSEED=101 python3 scripts/arrivals/phase_1_3b.py --p13a <routes_phase1_3a> --p13a-work <p13a work> \
  --gtfs-dir <gtfs_v32> --inventory <stop_inventory_phase_1_2f_approved.csv> --work <workA>
PYTHONHASHSEED=101 python3 scripts/arrivals/phase_1_3b_assemble.py --work <workA> --p13a <routes_phase1_3a> \
  --out <arrivals_phase1_3b> --sources <p13b_sources.json>
PYTHONHASHSEED=101 python3 scripts/arrivals/phase_1_3b_charts.py --out <arrivals_phase1_3b> --p13a <routes_phase1_3a> \
  --p13a-work <p13a work> --gtfs-dir <gtfs_v32> --inventory <inventory>
```

**Size and memory.** The events table is about 21.4 million rows, so the primary machine-readable form is typed parquet by route bucket (`evidence/events_bXX.parquet`, `evidence/exceptions_bXX.parquet`). The requested CSVs are delivered gzip-compressed with the same rows and columns (`stop_arrival_events.csv.gz`, `stop_arrival_event_exceptions.csv.gz`); booleans are written `true`/`false`. Peak memory is about 4.8 GB in extraction, so other heavy jobs must not run alongside it.

**SHA-256 of every delivered file:** `phase_1_3b_manifest.csv`.

## 9. Not done in this phase

- No prediction model and no model-ready travel-time targets.
- No API, PWA or dashboard.
- No use of scheduled arrival times.
- Phase 1.3C has not started.
