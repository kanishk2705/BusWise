# Phase 1.1 GPS data audit

`gps_audit.py` checks every collected day for completeness, consistency and plausibility
before any stop-arrival labels are built. It only reads the input files and never changes them.

## Inputs

| Input | Where it comes from |
| --- | --- |
| `positions_<date>.parquet` | GitHub release `raw-<date>`, merged nightly by `processing/daily_process.py` |
| `health_<date>.parquet` | Same release; one row per 30-second poll (status, counts removed by each collector filter) |
| Static GTFS (optional) | `routes.txt`, `trips.txt`, `stops.txt`, `shapes.txt` from the official Delhi bus GTFS (v32 used in December 2026) |

Dates are IST calendar dates. Timestamps in the files are Unix seconds (UTC); the audit reports in IST.

## Running it

```bash
# 1. download the daily files for the dates to audit (one folder, any location outside the repo)
mkdir -p ../buswise_raw && cd ../buswise_raw
for tag in $(gh release list --limit 200 --json tagName -q '.[].tagName' | grep '^raw-'); do
  gh release download "$tag" -p 'positions_*.parquet' -p 'health_*.parquet' --skip-existing
done
cd -
# 2. run the audit
python scripts/audit/gps_audit.py --raw-dir ../buswise_raw --gtfs-dir ../gtfs_v32 \
    --out ../audit_out --start 2026-11-14 --end 2026-12-17
```

Each day is read on its own, so memory use is about one day of data (roughly 1-2 GB for a full day).
A full run over 34 dates takes a few minutes.

## Outputs

| File | Contents |
| --- | --- |
| `daily_coverage_and_quality.csv` | One row per date: coverage, day status, field checks, duplicates, staleness, jumps, stationary episodes, speed field, route-ID checks |
| `hourly_coverage.csv` | Polls completed (against 120 expected), records and buses per IST hour |
| `route_id_daily.csv.gz` | Records, buses and extent per route ID per day |
| `route_id_summary.csv` | Per route ID over the complete days, joined to `routes.txt` |
| `route_geometry_check.csv` | Distance of sampled positions to the route's own static shape |
| `findings.json` | Day lists by status, route-ID stability, route investigation, histograms |
| `run_info.json` | Start time, duration, input dates, config hash, versions, command |
| `charts/*.png` | The eleven audit charts |

## Thresholds (`audit_config.json`) and why

| Setting | Value | Reason |
| --- | --- | --- |
| `complete_day.min_poll_coverage_pct` | 95 | Same rule as the nightly alert: more than 5% of polls missing is a real collection problem |
| `complete_day.min_hours_with_records` | 24 | A day is complete only if every IST hour has records; a day with good coverage over fewer hours is partial |
| `complete_day.max_empty_stretch_min` | 60 | An hour without buses breaks arrival labels for that hour |
| `hour_min_polls` | 100 of 120 | Flags an hour where more than about 1 poll in 6 failed |
| `anomaly_mad_multiplier` | 4 | A complete day whose records, buses or route IDs are more than 4 robust standard deviations from the median is flagged (Sundays are noted, not flagged, because service is lower) |
| `position_age_flag_s` | 120 | Four poll intervals; older positions are still kept by the collector (its own cut-off is 600 s) but are counted |
| `implied_speed.suspicious_kmh` | 80 | Above the speed a city bus reaches on Delhi roads; the collector already removes anything above 120 km/h |
| `implied_speed.max_pair_gap_s` | 120 | Over longer gaps a straight-line speed says little about the real path |
| `stationary.radius_m` | 25 | Same as the collector's parked-bus rule, so the two are comparable |
| `stationary.episode_classes_s` | 2 min, 15 min, 2 h, 6 h | Stop dwell, terminal wait, layover, parked for the day |
| `stationary.stop_match_radius_m` | 50 | A stopped bus within 50 m of a static stop is counted as at a stop |
| `speed_field.compare_max_pair_gap_s` | 40 | Compare the reported speed only with movement measured over one or two polls |
| `trips.fragment_*` | 5 min, 0.5 km | Trip IDs shorter than this hold almost no movement |
| `trips.full_*` | 20 min, 2 km | Trips used to find each route ID's usual start and end |
| `trips.terminal_radius_m` | 1,500 | Tolerance for "starts at the usual terminal" |
| `route_geometry.*` | 300 points per route, 25 m spacing, 100/200 m, 1 km | Sampled check that positions lie on the route's own static shape |

## What the audit cannot see

The collector filters each poll before saving it (out-of-area points, positions older than 10 minutes,
repeats, jumps above 120 km/h, and all but one position every 5 minutes from a bus that has not moved 25 m).
The removed reports are not stored; only their counts per poll are (in `health_<date>.parquet`).
So duplicates, staleness and parking are measured on the kept data plus those counts, and stops shorter
than about 5 minutes appear as gaps rather than as stationary records.
