# BusWise Phase 1.3A: GPS-based route reconstruction and stop-sequence validation

**Run date:** 19 Dec 2026.

**Code:** commit `42e63ee`.
- `scripts/routes/phase_1_3a.py`: segmentation and reconstruction.
- `phase_1_3a_assemble.py`: deliverables.
- `phase_1_3a_charts.py`: charts.
- `phase_1_3a_config.json`: all thresholds.

**Tests:** `tests/routes/`, 25 tests, all passing.

**What this phase does and does not do:**
- It builds the mapping `route_id → observed GPS path → ordered official stops`.
- It does not create arrival-time labels, train models, or change the stop inventory or GTFS.

## 1. Summary

| | Result |
|---|---|
| GPS data used | 122,348,266 positions from 25 collected days (14 Nov–6 Dec and 16–17 Dec; nothing exists for the 10.5-day gap) |
| Runs (one bus, one route ID and one trip, with no gaps) | 2,566,327 segmented; 2,564,569 classified. The other 1,758 runs (12,184 points) belong to 18 live-only route IDs with no GPS run long enough to serve as a reference line, so they could not be classified (those routes are kept as `insufficient_evidence`) |
| Reconstructed trips | 1,309,673: 761,720 full-route and 547,953 partial |
| Live route IDs | 2,720: 2,488 identical to GTFS v32 route IDs and 232 live-only (never forced onto a static route) |
| GTFS routes with no GPS | 86 (kept, with status `route_not_observed`) |
| Route confidence (2,806 route IDs) | **1,371 high**, 500 medium, 484 low, 451 insufficient evidence |
| GTFS routes only (2,574) | 1,371 high, 500 medium, 314 low, 389 insufficient |
| Stop sequences | 3,498 GTFS patterns and 109,660 stop rows, all with their original GTFS stop IDs and order |
| Stops placed in timetable order | 109,294 (99.7%); 31 order conflicts and 335 off-route |
| Stop rows with GPS passage | 98,062 (89.4%), of which 57,590 also have GPS stopping evidence |

For the median observed GTFS route:
- 94.5% of the path is covered by GPS;
- 99% of qualifying runs travel in the route's direction;
- the observed path lies 3.9 m from the GTFS shape;
- 100% of stops are in order;
- 24 days of data, 69 buses and 287 trips.

## 2. Data flow

```
raw positions (25 daily parquet files, read only)
  └─ segment: sort by vehicle and time → runs → heading from movement → 16 route buckets
       └─ reconstruct (per route):
            reference line (longest GTFS shape, or a representative GPS run for live-only routes)
            → heading-aware projection of every point
            → 25 m slices → observed GPS path, and reconciled working path
            → run classification (full / partial / reverse / off-path / short)
            → stop placement for every GTFS pattern (global alignment)
            → metrics → confidence
       └─ assemble: reconciliation, GeoJSON, stop sequences, metrics, exceptions, evidence, charts, checks
inputs also used: GTFS v32 (routes, trips, stop_times, shapes);
                  Phase 1.2F approved inventory (working coordinates);
                  Phase 1.2A/1.2B stopping events
```

All source folders were fingerprinted (SHA-256) before and after the run; they are unchanged. The sources are:
- GTFS v32;
- the raw GPS files;
- the Phase 1.1 audit;
- Phases 1.2A–1.2F.

## 3. Method and decisions

**Thresholds.** All thresholds were fixed in `phase_1_3a_config.json` before any route-level outcome was computed, and none was changed afterwards. Section 7 lists the method corrections made after the first results.

**Route identity.**
- A live route ID is matched to a static route only when the IDs are identical.
- The grade of the match comes from the share of GPS points within 50 m of the route's own GTFS shapes:
  - high: 1,548 routes (80% of points or more, and direction consistent);
  - medium: 711 (50–80%);
  - low: 229 (under 50%).
- Live trip IDs encode the actual dispatch time, not the scheduled one. For the median route only 2.7% of live trips start at exactly a scheduled minute, and the median offset to the nearest scheduled start is 8 minutes. Live trips are therefore not mapped to GTFS trip IDs; that would be guesswork. Trip boundaries come from the live `trip_id` instead.

**Live-only route IDs (232).**
- All of them first appear on or after 23 Nov 2026.
- For each one, the share of its observed path lying within 50 m of each static route is reported as a *suggestion only*:
  - 160 have a static route covering at least 80% of their path;
  - 47 have one covering 50–80%;
  - 25 have less, or none.
- They keep their own IDs, path and metrics, and their confidence is capped at "low" because there is no GTFS stop sequence to check them against.

**Segmentation.** A run ends at any of these, using the Phase 1.1 findings:
- a vehicle change;
- a route-ID change: 2,171,685 runs started this way (buses switch route ID at every terminal);
- a trip-ID change: 67,458;
- a reporting gap over 600 s: 109,990;
- an implied speed over 80 km/h: 61,546;
- a day boundary.

So no path is joined across a gap. Movement direction is computed from consecutive coordinates, because the feed's speed field is unusable.

**Projection.**
- Each GPS point is matched to the nearest segment of the reference line within 100 m that points the same way as the bus (within 90°).
- This keeps a road used in both directions, or a loop, from being mixed up.
- Points that only match a segment in the opposite direction identify *reverse-direction runs*: 20,514 runs, in 1,497 routes. Runs of at least 10 points with fewer than half of them projected onto the reference line in the bus's direction, and not identified as reverse, are *off-path runs*: 171,220 runs, in 2,543 routes. The exception file lists them per route: one `unmatched_gps_segments` row for each of the 2,700 routes with off-path runs or off-reference points (2,543 + 157).

**Observed vs static vs working path.** The GeoJSON keeps three things apart:
1. **Observed GPS path:** the median GPS position in each 25 m slice of the route that has at least 3 points from at least 2 buses. GTFS geometry is used only to put the slices in order.
2. **Static GTFS shape:** not copied into the outputs; it stays in `shapes.txt`. The deviation from it is reported (median 3.9 m).
3. **Reconciled working path:** the observed path, with slices that lack GPS filled from the reference line. Each route records its `share_of_bins_from_gps`.

**Stop sequences.**
- Every GTFS pattern (one route and one shape) keeps its exact stop IDs and timetable order.
- Stops are placed on the route at their Phase 1.2F working coordinates, including the 17 approved corrections, by global alignment:
  - each stop gets one candidate position per pass of the route near it, which handles loops and repeat visits;
  - a dynamic program then chooses the in-order chain that places the most stops, preferring candidates whose direction matches the stop's timetable direction, then shorter distances.
- Each stop row records:
  - its position along the route and its distance from the path;
  - nearby GPS points and buses;
  - stopping events;
  - its support status and order status;
  - its direction check;
  - the 1.2F coordinate decision, physical group and review flags.

**Support status.**

| Status | Stop rows | Meaning |
|---|---|---|
| `gps_passage_and_stopping` | 52.5% | buses pass within 60 m on this route, and Phase 1.2A recorded stops there for this route |
| `gps_passage_only` | 36.9% | buses pass but no stop was recorded (short stops are invisible at 33 s reporting) |
| `no_gps_passage` | 7.3% | the route's path has no GPS support at that point |
| `route_not_observed` | 2.8% | the route has no GPS at all |
| `off_observed_path` | 0.5% (552) | buses on this route pass the area but more than 60 m from the stop: a possible skip, diversion or misplaced stop |

A bus passing or stopping near a stop is not treated as proof that it served passengers there.

## 4. Confidence categories (fixed in the config)

- **High:** all of these hold:
  - at least 10 days, 10 buses and 30 trips;
  - path coverage of at least 90%;
  - direction consistency of at least 90%;
  - stop order of at least 95%;
  - at least 90% of stops on the path;
  - a median deviation from the GTFS shape of 25 m or less.
- **Medium:** at least 5 days, 3 buses and 10 trips, with thresholds of 70%, 80%, 85% and 75% for coverage, direction, stop order and stops on path.
- **Low:** at least 1 trip and at least 30% coverage.
- **Insufficient evidence:** anything else.
- **Live-only routes:** capped at low.

`confidence_limiting_factors` names the thresholds each route misses for the next level up. Low-confidence and insufficient routes stay in every output.

## 5. Edge cases investigated

- **Partial trips:** 547,953 runs cover 20–80% of the path and are counted as partial, never as full. A test checks this.
- **Route-ID changes:** this is the most common reason a run starts. Runs never span two route IDs or two trip IDs.
- **Terminals, layovers and loops:**
  - 67 route IDs have a loop or a repeated-stop pattern;
  - 91 of 92 repeat-visit stop rows were placed in order;
  - stationary periods fall into `short_or_stationary` runs (1.06 M) and do not count as trips.
- **Shared roads and opposite directions:**
  - every pattern belongs to exactly one route ID, and opposite-direction pairs (for example 78UP and 78DOWN) never share a pattern;
  - projection uses direction, so overlapping roads are not mixed;
  - 2,188 stop rows were placed where the stop's timetable direction disagrees with the path. They are flagged `heading_mismatch`, not hidden.
- **Approved corrections:**
  - the 17 corrected stops appear in 210 stop rows, all using the corrected coordinates;
  - their median sideways distance to the observed path is 5.9 m with the correction and 7.4 m with the official coordinate;
  - this measures sideways distance only, so it is not an independent check of the along-route position.
- **Deferred corrections (62 stops, 340 rows):** these use the official coordinates. 13 rows are `off_observed_path` and 64 have no GPS passage.
- **Physical groups:** the 40 member stops appear in 417 rows, each under its own GTFS ID. The group ID never replaces a stop ID.
- **Stops without GPS:** kept, with an explicit status. Nothing was removed.

## 6. Examples (chosen by fixed rules)

**Successful reconstructions**
- **78DOWN (2250) and 78UP (2251):** the high-confidence routes with the most trips.
  - Both have 100% coverage.
  - They have 4,063 and 3,912 trips, from 426 and 446 buses.
  - All their stops are in order and have GPS passage.
  - The two directions are reconstructed separately (charts 03 and 04).
- **926DOWN (2432):** the route with the most order or off-route flags, and still only 5 stop rows (chart 05). This shows the alignment holds even in the worst case.
- **Live-only 4119:** 63% coverage and 1,705 trips. A static route covers its path (suggestion only, chart 03).

**Unsuccessful or problematic cases**
- **107STLUP (31):**
  - only 8% of its GPS points lie within 50 m of its own GTFS shape;
  - its buses run on a different road from the GTFS shape;
  - result: insufficient evidence and 4% coverage (chart 03).
  - Either the live route ID is used for another path or the GTFS shape is outdated; this route needs investigation.
- **AIRPORT-STLDOWN (2582):**
  - 2,235 off-path runs, the most of any route (chart 06);
  - a long trajectory away from the GTFS shape, so the confidence is low;
  - only 42% of its points lie near its shape.
- **Overall:** 229 matched route IDs have low spatial agreement, and 451 route IDs have insufficient evidence. All are listed in `route_reconstruction_exceptions.csv` (8,301 rows).

## 7. Method corrections made after the first results (thresholds unchanged)

1. **Reverse-direction runs were hidden.**
   - Direction-aware projection meant runs driving against the route never projected, so they were counted as off-path.
   - Added a direction-free projection to label them `reverse_direction`, with a test.
2. **Cascading order conflicts on closed loops.**
   - The first version placed stops greedily. On loop routes (for example 2742) it put the first stop at the end of the shape and flagged 117 of the route's 120 stop rows as conflicts.
   - Replaced with global alignment. Conflicts dropped from 319 to 31 rows, with a regression test.
3. **Live-only reference line.**
   - Using the *longest* run picked one-off 30 km detours (route 4119 had 3% coverage).
   - Now the most representative of the 30 longest runs is used. The new parameters in `unmatched_reference` are documented in the config, with a test.
4. **Stored values disagreeing with labels.**
   - The stored span value was rounded to 0.8 for 68 partial trips.
   - Classification now uses the stored value. A test found this.
5. **Non-deterministic suggestions.**
   - Ties in the live-only suggestions depended on Python's set order.
   - They now break on route ID. The reproducibility test found this.

## 8. Validation

**Automated tests: 25 of 25 pass.**
- **Edge-case unit tests (13), on synthetic data:**
  - gap, jump, route and trip breaks;
  - direction from movement;
  - shared road used both ways;
  - points far from the route;
  - full vs partial vs reverse vs off-path runs;
  - two-bus rule for path slices;
  - order conflicts and off-route stops;
  - closed-loop first stop;
  - repeat visits;
  - opposite-direction stops;
  - confidence levels and the live-only cap;
  - representative reference.
- **Output tests (12):**
  - no duplicate pattern–stop entries;
  - consistent ordering;
  - every stop in the 1.2F inventory with identical working coordinates;
  - GTFS stop IDs and order preserved for every pattern;
  - opposite directions not merged;
  - partial trips not counted as full;
  - runs never crossing a gap or a change of route, trip, vehicle or day;
  - unmatched IDs kept separate;
  - low-confidence routes kept;
  - source fingerprints unchanged;
  - byte-identical re-assembly;
  - identical re-run of a reconstruction bucket in a new process.
- **Built-in checks:** all pass (`phase_1_3a_checks.json`).

## 9. Limitations

- **Reference line:** GTFS routes use their longest shape as the ordering line. A short pattern that takes a different road shows up as off-route stops, not as a second path.
- **GPS sampling (about 33 s):** short dwells are invisible, which is why 36.9% of stop rows show passage without stopping evidence.
- **The 10.5-day gap (6–16 Dec):** no data. The 6 Dec and 16 Dec partial days are included, but runs never cross day boundaries.
- **Live-only routes:** no stop sequences can be validated until a static source covers them.
- **Ground truth:** none is available for paths or stops. Confidence describes the evidence, not verified truth.
- **Evidence files** for tracing any stop sequence back to the GPS are kept in `evidence/`:
  - `route_path_bins.parquet`: 2.06 M path slices;
  - `route_runs.parquet`: 2.56 M runs, with vehicle, trip ID, date and class;
  - `segmentation_breaks.csv`.

## Files

| File | Contents |
|---|---|
| `route_id_reconciliation.csv` | 2,806 rows |
| `reconstructed_route_paths.geojson` | observed and working layers for every route with a reconstructed path |
| `reconstructed_stop_sequences.csv` | 109,660 rows |
| `route_reconstruction_metrics.csv` | 2,806 routes |
| `route_reconstruction_exceptions.csv` | 8,301 rows |
| `charts/01`–`06` | diagnostic charts |
| `phase_1_3a_checks.json`, `fingerprints.json` | check results and source hashes |
| `evidence/` | path slices, runs and segmentation breaks |


---
*Corrected 22 Dec 2026, after the Phase 1.3A audit (approved by the project reviewer). Only two wording changes: the runs row of the summary table now separates 2,566,327 segmented from 2,564,569 classified runs and accounts for the 1,758 unclassified runs on 18 live-only routes; the Projection section now states the off-path rule exactly and separates the 171,220 off-path runs from the 2,700 route-level `unmatched_gps_segments` exception rows. No data, metric, threshold, assignment or output changed. The report as delivered on 19 Dec is preserved in Git history.*
