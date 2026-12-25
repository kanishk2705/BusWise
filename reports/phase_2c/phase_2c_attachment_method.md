# Phase 2C — Attaching holdout runs to the frozen route patterns

This document was written and committed **after** the preflight hash check and **before** any holdout positions file was parsed. The configuration it describes is `scripts/holdout_2c/phase_2c_config.json`, version 2c.1. Any later change is logged in that config's `change_log`, together with what had been seen when the change was made.

## 1. The problem

Phase 1.3A built its outputs from the GPS data it was given: observed paths, stop support, run classes and route confidence. Running Phase 1.3A unchanged on 18–23 Dec would recompute these from the holdout. That could also shift the stop placement checks and the confidence categories that the labels carry.

Some parts do not depend on the data:

- **Pattern IDs and stop sequences** come from GTFS v32 trip signatures and are placed on GTFS reference shapes. Re-running would rebuild them identically.
- **The segment code used by the model** depends on which segments were observed.

Phase 2C does not re-run any reconstruction. It loads the frozen outputs as immutable reference data and attaches new runs to them.

## 2. Frozen reference data

| Reference | Source | Use |
|---|---|---|
| Patterns and ordered stop sequences | Phase 1.3A `reconstructed_stop_sequences.csv` (3,498 patterns, 2,574 routes, 109,660 stop rows) | The only stops a run can visit. `route_order_status` decides which stops can be scanned (`in_order`). Off-route and order-conflict stops are reported, never scanned. |
| Stop positions along the route | `measure_on_reference_m` in the same file | Stop crossing, visit order and segment length |
| Reference line per route | Longest GTFS v32 shape of the route, as in Phase 1.3A | Projection. Its length must equal the frozen `reference_length_m` (within 0.05 m), or the stage stops. |
| Pattern shapes | GTFS v32 shape of each pattern | Pattern association |
| Stop coordinates | Phase 1.2F approved inventory `working_lat/lon` | Stop zones. The stage stops if they differ from the frozen sequences. |
| Route confidence | Phase 1.3A `route_reconstruction_metrics.csv` | Carried onto every label. Computed from 14 Nov–17 Dec evidence and never recomputed. |
| Live-only route IDs | Phase 1.3A `route_id_reconciliation.csv` | These have no frozen stop sequence, so their runs are unmatched. |
| Model segment code | Frozen Phase 2A rows table: (pattern_id, from_scheduled_order) → seg | Feature compatibility only |

No step writes to these files. The tests and mutation tests check that they are unchanged, and that no holdout output contains a pattern, stop slot or segment absent from them.

## 3. Processing a holdout day

Every rule is the frozen code, imported, with its frozen config. No copy is edited.

1. **Raw quality counts.** Counted for reporting only. Nothing is removed beyond what Phase 1.3A removed.
   - Invalid coordinates: missing, zero, or outside a wide Delhi NCR box.
   - Missing IDs.
   - Timestamps outside the IST day.
   - Duplicate vehicle + timestamp.
2. **Segmentation.** Uses `phase_1_3a.segment_runs`, unchanged.
   - A run is one vehicle, one live `route_id` and one `trip_id` on one raw file's date.
   - A run breaks at any gap over 600 s and at any implied jump over 80 km/h. **Long gaps are never bridged**: they end the run.
   - Exact duplicate vehicle + timestamp rows are dropped, as in Phase 1.3A.
   - Run IDs are `1,000,000,000 + day_index × 10,000,000 + local index`. These are disjoint from every frozen run ID (maximum 240,114,549).
   - Every point keeps its raw-file row number, so each run traces back to the raw observations.
3. **Run class on the frozen reference.** Uses `phase_1_3a.project` (heading-aware, 100 m lateral, 90° heading tolerance) and `classify_runs`, unchanged:

   | Class | Definition |
   |---|---|
   | full trip | ≥ 80% of the reference covered, ≥ 80% of steps forward |
   | partial trip | 20–80% covered, ≥ 80% forward |
   | reverse | forward share ≤ 20% |
   | mixed | moves both ways |
   | off-path | fewer than half the points project |
   | short / stationary | otherwise |

   A route with no frozen reference line and stop sequence is not projected at all.
4. **Pattern association and stop visits.** Uses `phase_1_3b.scan_route`, unchanged, on full and partial trips only. A run is compared only with the frozen patterns of **its own** live `route_id`. Other routes are never candidates.
   - **Unique:** one pattern has ≥ 80% of the projected points within 40 m of its own shape, and no other pattern is within 0.02 of it.
   - **Tied:** two or more patterns are within 0.02 of the best share. Only stops common to all tied patterns are scanned, under the first pattern ID, with the tie recorded. All other stops become `ambiguous_pattern` exceptions.
   - **No pattern match:** the best share is below 0.8.
   - Each expected visit (a frozen stop inside the run's observed extent) is classified with the frozen evidence rules:
     - strong or moderate arrival, departure-only, passage-only;
     - ambiguous, insufficient evidence, no observed passage;
     - invalid or excluded (stops Phase 1.3A did not place in order).

   A passage needs bracketing observations at most 120 s apart, with no unprojected observation between them.
5. **Intervals.** Use Phase 1.3C `build_pairs`, `pair_targets` and `pair_status`, unchanged. A pair is two visits of the same run on the same frozen pattern whose scheduled orders differ by exactly 1. Skipped stops are never bridged.
   - Passage-to-passage: lower = B.passage_lower − A.passage_upper; upper = B.passage_upper − A.passage_lower.
   - Arrival-to-arrival and dwell use the same frozen definitions.
   - The cutoff is A's lower bound. `label_available_ts` is the latest evidence or bound used.
   - Nothing is a midpoint or a timetable value.
   - The Phase 1.3C outlier flag rule (per stop pair, ≥ 20 observations, 3 × IQR) is applied to the holdout pairs themselves. It is a label-only flag, never a filter.
6. **Geometry defects.** Rows with `segment_length_m ≤ 0` come from a frozen pattern whose stop measures are out of order on the reference. They are flagged `flag_nonpositive_segment_length = true` and kept as they are, with no repair. The two such segments known from Phase 2B are expected to appear again.

## 4. Attachment status of a candidate run

Statuses are applied in this order; the first match wins. They are fixed in the config before any holdout read.

| # | Status | Rule | Labels? |
|---|---|---|---|
| 1 | `rejected_data_quality` | route_id missing, or every point an invalid coordinate | no |
| 2 | `unmatched_run` | route has no frozen reference with a stop sequence (live-only or new ID) | no |
| 3 | `unmatched_run` | frozen run class reverse or off-path (contradictory direction or off the reference). Never re-attached to another route. | no |
| 4 | `rejected_data_quality` | frozen run class mixed direction | no |
| 5 | `insufficient_gps_evidence` | frozen run class short or stationary | no |
| 6 | `unmatched_run` | association `no_pattern_match` | no |
| 7 | `ambiguous_attachment` | association tied: common stops only, as in Phase 1.3B, always flagged | yes, flagged |
| 8 | `partial_run` | unique association, partial trip | yes |
| 9 | `strong_attachment` | unique, full trip, best pattern share ≥ 0.95, frozen route confidence high or medium | yes |
| 10 | `acceptable_with_caution` | unique, full trip, otherwise | yes |

The only new threshold is 0.95. It is my pick: the Phase 1.3B minimum of 0.80 plus three quarters of the remaining margin. It splits labelled full trips into strong and caution, and never adds or removes a label.

Statuses 7–10 produce exactly the labels Phase 1.3B/1.3C would have produced for the same run. The label definition is therefore unchanged, and the status column lets a reviewer restrict the evaluation if they want to.

## 5. Feature compatibility (no model loaded)

Every passage label row is mapped to the frozen segment code. Segments absent from the frozen rows get a new code above the frozen maximum. They are flagged and have no history, which follows the frozen fallback.

Features use the frozen 27-feature interface (`phase_2b_train.BASE_FEATURES`) built with the frozen code:

- **History tables.** `pooled_stats` / `hist_tables` from frozen Phase 1.3C labels of dates before the cap only.
  - Primary cap: 2026-12-18, the frozen rule "dates < min(d, cap), cap = first evaluated date".
  - Alternative: 2026-12-03, the history used by the frozen benchmark.
  - Both are built so the reviewer can choose before scoring. No holdout label enters any history table.
- **Weekly lag.** Used only where d−7 is before the cap. 11–15 Dec are in the collection gap, so only 23 Dec rows can have it.
- **Real-time features.** The previous traversal of the segment is taken from frozen past rows and earlier holdout rows whose `label_available_ts` ≤ the row's cutoff. A run never feeds itself. Upstream segments come from the same run under the same rule.
- **Missing history.** Recorded per row and summarised, never imputed beyond the frozen HA fallback.

## 6. Replay check on frozen dates (method validation)

Before the holdout is processed, the same pipeline is run on two frozen dates, 16 and 17 Dec. Those dates were already labelled in Phase 1.3C (and examined as the post-gap test in Phase 2A, so they are not evaluation data here). The resulting passage labels are compared with the frozen Phase 1.3C rows of those dates, matching runs by vehicle, trip and first timestamp.

The adaptation must reproduce every frozen bound exactly. The only allowed differences are run IDs and the population-dependent outlier flag. If the replay does not reproduce the frozen labels, the holdout is not processed until the cause is understood and documented.

## 7. Safeguards

- No model is loaded, refitted or scored.
- No Phase 2A or 2B metric is read.
- No threshold is tuned on any holdout outcome.
- Holdout outputs go only to a new Phase 2C work folder and to `results/holdout_phase2c`.
- The raw holdout files are re-hashed after processing.
