# Phase 1.2B: Official stop reconciliation

`reconcile_stops.py` compares the official GTFS stop list (v32, DTC/DIMTS) with the GPS stopping places found in
Phase 1.2A. It produces a cleaned stop inventory that **keeps every official stop unchanged** and adds evidence,
flags and proposals next to it. Nothing is deleted, merged, moved or overwritten. Every proposed change goes to a
person for review first.

## Run

```bash
python scripts/stops/reconcile_stops.py \
  --gtfs-dir   <folder with stops.txt, stop_times.txt, trips.txt, routes.txt, shapes.txt, feed_info.txt> \
  --candidates <Phase 1.2A output folder: candidate_stops.csv, events_assigned.parquet, summary.json> \
  --out        <new output folder, not inside either input>
```

Settings are in `reconcile_config.json`. The script reads its inputs only. It records their SHA-256
fingerprints and checks after the run that the GTFS files are unchanged. Charts are drawn by `reconcile_charts.py`.
A full run takes a few minutes on 2 CPUs.

## Method

1. **Audit of the official list.** The script checks for:
   - duplicate IDs, codes and coordinates;
   - missing names and invalid coordinates;
   - stops outside the Delhi NCR box (interstate routes are expected there);
   - coordinates given to 3 or fewer decimal places;
   - stops within 10 m of each other that serve the same direction;
   - the same name spelled differently within 300 m;
   - the distance from each stop to the official paths (`shapes.txt`) of the routes that serve it, flagged when over 100 m.

   The source has no `parent_station` or `location_type`. These fields stay empty and are marked as not provided.
2. **Direction served.** For each trip in `stop_times.txt`, the direction at a stop is the bearing from the
   previous stop to the next one. Each stop keeps up to 3 main directions, together with the set of route IDs that
   serve it and its number of timetable trips.
3. **Matching.** A GPS candidate is *eligible* for an official stop only if all three of these hold:
   - it lies within 100 m;
   - buses approach it within 60° of a direction the stop serves;
   - at least one route ID seen at the candidate (2 or more events) also serves the stop in the timetable.

   The nearest stop is **not** accepted automatically:
   - The candidate is assigned to its nearest *eligible* stop only when that stop is within 60 m.
   - It is marked **competing** when a second eligible stop is within 15 m of the same distance.
4. **Categories**, one per record. Every other finding is kept as a flag.

   | Official stop | Rule |
   |---|---|
   | 1 supported by GPS | an assigned candidate within 30 m, not of an "uncertain" class, seen on 5 or more days |
   | 2 weak GPS evidence | an assigned candidate, but not meeting rule 1 |
   | 3 no observed GPS evidence | no assigned candidate. This does **not** mean the stop is invalid: stops shorter than about 45 s are invisible at the feed's 33 s update interval |
   | 6 potentially misplaced | no evidence within 60 m, and either more than 100 m from its own route paths, or an unclaimed, eligible "possible passenger stop" (10 or more days) 60–200 m away. That candidate's position is stored in `proposed_lat/lon` and is **not applied** |
   | 7 ambiguous | its candidate competes with another stop, or it is a suspected same-direction duplicate |

   | GPS candidate | Rule |
   |---|---|
   | 4 matched | assigned to an official stop |
   | 5 unmatched | no eligible stop within 60 m. Kept in three groups (passenger-type, other stopping behaviour, uncertain). Only passenger-type candidates go to review: signals, congestion, queues, terminals and depots are expected to have no stop |
   | 7 ambiguous | assigned, but a second stop competes |

5. **Opposite-direction pairs.** Two stops are paired when all of these hold:
   - they are within 150 m of each other;
   - their served directions differ by 120° or more;
   - their names are 85% or more similar.

   Pairing is greedy, closest first, and each stop is used once. A pair gets an ID (`P#####`). Both stops keep their own IDs and rows. A pair is rated `high` when the names are identical and the two stops share a route number.
6. **Review list.** The list contains:
   - misplaced, ambiguous and duplicate stops;
   - stops with no GPS evidence;
   - opposite pairs;
   - unmatched passenger-type candidates.

   Each case gets a score: a case weight (config) × (1 + log10 of the stop's timetable trips, or of the candidate's events). Cases are tiered P1 (top 20%), P2 (next 40%) and P3. Each row has an OpenStreetMap link.

## Outputs

| File | Content |
|---|---|
| `cleaned_stops.csv` / `.geojson` | all 6,862 official stops. Each row has a canonical ID `BWS#####`, the original GTFS ID, code, name and coordinates (original text kept), served directions, route and trip counts, opposite pair, category, GPS evidence (nearest candidate, distance, events, buses, days), review status, flags, proposed correction plus reason, notes and provenance |
| `stop_reconciliation.csv` | one row per official stop and one per GPS candidate (`record_type`), with the matching details |
| `manual_review_stops.csv` | review cases with priority, detail and map link. Every case starts as `pending` |
| `opposite_direction_pairs.csv` | the pairs, with distance, direction difference, name similarity and GPS confirmation |
| `official_stop_audit.json`, `summary.json`, `validation.json` | audit counts, run summary (inputs, hashes, config hash) and the validation checks |
| `charts/01`–`06` | overlay map, matched/unmatched, distance distribution, official density, opposite pairs, misplaced and ambiguous examples |

## Validation

`validation.json` must be all `true`. It checks that:
- canonical IDs are unique;
- coordinates are valid;
- every GTFS stop is present exactly once;
- no record was deleted;
- the original name and coordinate text are unchanged;
- opposite pairs are two separate rows each;
- every proposal has a reason;
- every ambiguous stop is in the review list;
- CSV and GeoJSON agree;
- the GTFS files are unchanged.

## Notes on thresholds

The thresholds were set from the physical setting *before* the run and were not tuned for match counts:
- 30 and 60 m: a bus bay plus GPS error;
- 100 m: the search radius;
- 60°: approach direction;
- 150 m: the opposite side of a wide road.

To check sensitivity, change the config and re-run. The run summary records the config hash.

## Phase 1.2C: P1 priority review (`review_p1_stops.py`)

This step reviews the P1 official-stop cases in the 1.2B review list: potentially misplaced, ambiguous and suspected duplicate stops. For each case it gathers the evidence, then gives a *proposed* decision from 1 to 6 using the rules in `review_config.json`. The rules are described in the script docstring and in `review_summary.md`. All inputs are read only, and their fingerprints are checked after the run. Nothing in the cleaned inventory is changed: proposed coordinates sit beside the original GTFS values and wait for approval.

```bash
python scripts/stops/review_p1_stops.py --reconcile <1.2B output folder> --candidates <1.2A output folder> \
  --gtfs-dir <GTFS folder> --out <new folder>
```

Outputs:
- `p1_priority_review.csv` (one row per case);
- `stop_review_decisions.csv` (one row per stop);
- `count_reconciliation.json`;
- `review_run.json`;
- `p1_review_map.html` (interactive map, drawn by `review_map.py`);
- `charts/`.

## Phase 1.2D: validation and review-ready inventory (`phase_1_2d.py`)

This step runs the following on the read-only outputs of Phases 1.2A, 1.2B and 1.2C, plus the GTFS files:
- **Correction checks.** Each proposed coordinate correction is checked for:
  - route order (does the moved stop pass the previous or next stop on any timetable pattern?);
  - nearby same-direction official stops and the opposite-direction partner;
  - terminal-like GPS places;
  - weak evidence.
- **Spot-check sample.** About 15 of the corrections are picked for a closer look, with an interactive map.
- **P2 review.** The 15 P2 misplaced stops are reviewed with the unchanged Phase 1.2C rules (`review_p1_stops.py --priorities P2 --case-types "potentially misplaced official stop"`).
- **Stop groups.** Suspected duplicates are grouped in a separate `physical_stop_groups.csv`. Opposite-direction partners are never grouped.
- **Inventory.** `stop_inventory_phase_1_3_proposed.csv` lists all 6,862 stops, with official and proposed values kept in separate columns. No correction is applied.

SHA-256 fingerprints of every source file are recorded before and after the run in `fingerprints.json`.

## Phase 1.2E: approval register (`phase_1_2e.py`)

This step builds one register for every item that needs a human decision:
- the 72 P1 and 7 P2 coordinate proposals;
- the 20 physical stop groups;
- the 10 duplicate/opposite pairs, as information rows only.

It also builds an interactive map (from `phase_1_2e_map_template.html`) with filters for P1/P2, caution, decision status and group. The map can read a filled-in register to show the decisions on it.

The script checks every record against its source:
- the GPS candidate coordinates;
- the GTFS coordinate text;
- the Phase 1.2C and 1.2D files;
- the opposite-direction pairs.

It also fingerprints all source folders before and after the run. It needs a scratch re-run of `phase_1_2d.py`, whose work folder holds `validation_all_proposals.csv`. All decisions are written as `pending`.

## Phase 1.2F: approved stop inventory (`phase_1_2f.py`)

This step applies the reviewer's decision policy to the Phase 1.2E register:
- **P1 corrections with no caution (17):** approved and applied to the working coordinates.
- **P1 with minor caution, R100, and all P2 proposals:** deferred.
- **The 20 physical stop groups:** accepted as metadata only.
- **The 10 duplicate/opposite pairs:** kept separate.

Every input relationship is validated before anything is applied. The 12 output invariants are checked before any file is written. SHA-256 fingerprints of GTFS and Phases 1.2A–1.2E are recorded before and after the run.

The output inventory keeps the original GTFS text and numeric coordinates unchanged. It adds `working_lat/lon` columns for Phase 1.3, and the proposed values and their evidence sit in separate columns.

Tests: `tests/stops/test_phase_1_2f_inventory.py`. Set `BUSWISE_GTFS` and `BUSWISE_P12A` … `BUSWISE_P12F` to the input and output folders, then run `pytest`.
