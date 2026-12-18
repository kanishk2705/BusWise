# Phase 1.2A: GPS-based bus stop discovery

`discover_stops.py` finds places where buses repeatedly stop, using only the collected GPS
positions. It builds a **candidate inventory** for later comparison with the official stop list.
It does not name stops, does not assign official IDs, keeps opposite directions apart, and
never changes the raw files.

## Run

```bash
python scripts/stops/discover_stops.py --raw-dir ../buswise_raw --out ../stops_out \
    --audit-csv ../audit_out/daily_coverage_and_quality.csv
```

`--audit-csv` restricts the run to the complete days found by the Phase 1.1 audit.
`--stage events|candidates|charts` reruns one stage; events already extracted are reused.

## Method

1. **Stop events (per bus, per day).** Consecutive positions of one bus form a "slow pair" if the bus
   moved less than 25 m, or if at least 45 s passed and the average speed was under 6 km/h.
   A run of slow pairs is one stop event. Its location is the median of the positions before the
   bus moved off; its duration runs from the first of those positions to the first moving one
   (an upper bound). A pair that spans a poll in which the feed returned no buses is not counted
   as slow, because that gap is the feed's, not the bus's.
2. **Sites.** Events are counted on a 10 m grid. Starting from the densest cell, each cell with at
   least 3 events seeds a site at the weighted centre of cells within 25 m, and suppresses cells
   within 35 m. Every event is then assigned to the nearest site within 35 m.
3. **Directions.** Each site's events are split by the heading of approach (from the position before
   the stop) into up to four groups: the dominant direction, its opposite, and if present a
   crossing road's two directions (each within 60 degrees). Each group with at least 5 events is a
   **directional candidate**. The number of road axes at the site is kept, because buses arriving
   on crossing roads suggest an intersection.
4. **Stop rate.** On four sample days (two weekdays, one Sunday, one new-feed day) every bus
   movement is sampled every 15 m; a trip "passes" a candidate if it comes within 35 m heading the
   same way (within 60 degrees). Stop rate = trips that stopped there / trips that passed.
5. **Classification** (in this order; the first rule that applies wins):

| Class | Rule | Why |
| --- | --- | --- |
| uncertain: insufficient evidence | under 10 events, 3 buses or 5 days | One-off stops and GPS noise |
| uncertain: diffuse location | median distance of events from the centre over 20 m | A stretch of slow traffic, not a point |
| likely depot or overnight parking | 30% or more of events start 00:00 to 05:00 and last 2 h or more, or median stop of 1 h or more | Buses parked overnight or between shifts |
| likely terminal or layover point | 30% or more of events change trip or route, or 40% or more last 10 min or more | Trips end and start at terminals |
| possible temporary disruption | seen on 4 days or fewer with half of events on one day | Diversions, breakdowns, events |
| likely junction or traffic signal | buses stop here arriving on two crossing road axes | Queues on every arm of a junction |
| likely congestion point | 70% or more of events in peak hours (08-11, 17-21 IST) | Stops that happen only when traffic is heavy |
| possible passenger stop | any other point location on one road axis | Regular stops through the day; cannot be told from a mid-block signal by GPS alone |

Confidence for a possible passenger stop is **medium** with 15 or more days, 20 or more buses and
stops in 12 or more hours of the day, otherwise **low**. No GPS-only class is rated high: a traffic
signal on a straight road behaves like a stop in this data. The detected stop rate (trips that
stopped / trips that passed, on the four sample days) is reported for every candidate but not used
as a rule, because stops shorter than about 45 s cannot be detected at a 33 s update interval, so
the rate undercounts passenger stops far more than signal waits. All values are in
`stop_discovery_config.json`.

## Outputs

`candidate_stops.csv` and `candidate_stops.geojson` (one row per directional candidate),
`events/events_<date>.parquet` (all stop events), `events_assigned.parquet` (events with site
and candidate), `summary.json`, and five charts in `charts/`.

## Known limits

- The collector stores a non-moving bus only once every 5 minutes and the feed updates about every
  33 s, so stops shorter than about 30 s are invisible and durations are upper bounds.
- Without a road map, a passenger stop next to a traffic signal cannot be separated from the signal.
- Stop rates come from four sample days only.
- Classes are inferences from movement patterns, not facts; check them against the official stops.
