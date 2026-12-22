"""Synthetic edge-case tests for the Phase 1.3B stop-visit detector (no data files needed).

Coordinates are local metres. Each test builds a route reference line, one or more GTFS-like patterns with stops
placed by the Phase 1.3A global alignment, and a run of GPS observations, then runs `scan_route`."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "arrivals"))
import phase_1_3b as B  # noqa: E402

P = B.P
CFG = json.load(open(os.path.join(ROOT, "scripts", "arrivals", "phase_1_3b_config.json")))
CFG13 = json.load(open(os.path.join(ROOT, "scripts", "routes", "phase_1_3a_config.json")))


def headings(x, y):
    hd = np.full(len(x), np.nan)
    for i in range(len(x)):
        if i + 1 < len(x) and np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) >= 15:
            hd[i] = B.heading(x[i + 1] - x[i], y[i + 1] - y[i])
        elif i > 0 and np.hypot(x[i] - x[i - 1], y[i] - y[i - 1]) >= 15:
            hd[i] = B.heading(x[i] - x[i - 1], y[i] - y[i - 1])
    return hd


def build(shape, patterns, runs, shapes=None):
    """patterns: {pid: [(stop_id, x, y), ...]}; runs: {run: [(t, x, y), ...]}; shapes: optional {pid: shape_xy}."""
    ref = P.Ref(np.asarray(shape, float), CFG13["projection"]["densify_m"], "test")
    stop_xy, slots, excl, trees = {}, {}, {}, {}
    for pid, stops in patterns.items():
        place = P.place_stops(ref, [s[1] for s in stops], [s[2] for s in stops], [[] for _ in stops], CFG13)
        ids = [s[0] for s in stops]
        occ = pd.Series(ids).groupby(pd.Series(ids)).cumcount().to_numpy() + 1
        df = pd.DataFrame({"gtfs_stop_id": ids, "scheduled_order": range(1, len(stops) + 1), "stop_sequence": range(len(stops)),
                           "visit_occurrence": occ, "is_terminal": [i in (0, len(stops) - 1) for i in range(len(stops))],
                           "measure_on_reference_m": [round(p[0], 1) for p in place], "route_order_status": [p[2] for p in place]})
        slots[pid] = df[df.route_order_status == "in_order"].reset_index(drop=True)
        excl[pid] = df[df.route_order_status != "in_order"].reset_index(drop=True)
        trees[pid] = P.cKDTree(P.densify(np.asarray((shapes or {}).get(pid, shape), float), 5))
        for s in stops:
            stop_xy[s[0]] = (s[1], s[2])
    rows = []
    for r, obs in runs.items():
        o = np.asarray(obs, float)
        hd = headings(o[:, 1], o[:, 2])
        rows.append(pd.DataFrame({"run": r, "ts": o[:, 0].astype(np.int64), "x": o[:, 1], "y": o[:, 2], "hd": hd,
                                  "vehicle_id": "V", "trip_id": "T", "day": 0}))
    pts = pd.concat(rows, ignore_index=True).sort_values(["run", "ts"]).reset_index(drop=True)
    amb = B.loop_mask(ref, CFG["projection"])
    runs_df, vis, items = B.scan_route("R", pts, ref, amb, slots, trees, excl, CFG, CFG13, stop_xy)
    return runs_df, vis, items, pts


def drive(t0, x0, x1, speed, dt=30, y=0.0, stops=(), t_end=None):
    """Observations of a bus moving along y=const from x0 to x1 at `speed` m/s, sampled every dt s.
    stops: [(x_stop, dwell_s)] -> the bus stands at x_stop for dwell_s."""
    obs, t, x = [], t0, x0
    sgn = 1 if x1 >= x0 else -1
    pending = sorted(stops, key=lambda s: sgn * s[0])
    while (x - x1) * sgn <= 0:
        obs.append((t, x, y))
        nx = x + sgn * speed * dt
        if pending and (nx - pending[0][0]) * sgn >= 0:
            xs, dw = pending.pop(0)
            tt = t + abs(xs - x) / speed
            # land exactly on the stop at the next sample times while dwelling
            k = 1
            while tt + dw >= t + k * dt:
                obs.append((t + k * dt, xs, y)) if t + k * dt >= tt else None
                k += 1
            t = t + (k - 1) * dt
            x = xs
            continue
        t, x = t + dt, nx
    return obs


def by_stop(vis):
    return {(r.gtfs_stop_id, r.visit_occurrence): r for r in vis.itertuples()}


def assert_bounds_are_observations(vis, pts):
    obs = set(pts.ts.astype(float))
    for c in ["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts", "passage_lower_ts", "passage_upper_ts"]:
        v = vis[c].dropna()
        assert set(v) <= obs, c                      # every bound is a real observation time, never a schedule
    a = vis.dropna(subset=["arrival_lower_ts", "arrival_upper_ts"])
    assert (a.arrival_lower_ts < a.arrival_upper_ts).all()
    d = vis.dropna(subset=["departure_lower_ts", "departure_upper_ts"])
    assert (d.departure_lower_ts < d.departure_upper_ts).all()


LINE = [(0, 0), (3000, 0)]
PAT = {"R|A": [("S1", 0, 3), ("S2", 1000, 3), ("S3", 2000, 3), ("S4", 3000, 3)]}


def test_dwell_at_stop_is_strong_arrival_with_interval_bounds():
    obs = drive(0, 0, 3000, 10, stops=[(1000, 70)])
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    v = by_stop(vis)[("S2", 1)]
    assert v.evidence_category == "strong_arrival"
    assert v.arrival_upper_ts > v.arrival_lower_ts and v.arrival_upper_ts - v.arrival_lower_ts <= 30
    assert v.departure_observed and v.departure_lower_ts >= v.arrival_upper_ts
    assert v.event_ts_kind == "arrival_interval_midpoint" and v.event_ts_repr == (v.arrival_lower_ts + v.arrival_upper_ts) / 2
    assert v.n_supporting_obs >= 2
    assert_bounds_are_observations(vis, pts)


def test_moving_past_is_passage_only_never_arrival():
    obs = drive(0, 0, 3000, 10)                     # 300 m per 30 s, an observation lands on/near each stop
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    v = by_stop(vis)[("S3", 1)]
    assert v.evidence_category == "passage_only"
    assert np.isnan(v.arrival_lower_ts) and np.isnan(v.arrival_upper_ts)
    assert v.passage_lower_ts < v.passage_upper_ts
    assert_bounds_are_observations(vis, pts)


def test_stop_between_distant_observations_is_not_a_visit():
    obs = [(0, 0, 0), (60, 700, 0), (120, 1400, 0), (180, 2100, 0), (240, 2800, 0), (270, 3000, 0)]
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    v = by_stop(vis)[("S2", 1)]                      # nearest observations 300 m and 400 m away
    assert v.evidence_category == "insufficient_gps_evidence"
    assert np.isnan(v.arrival_lower_ts)


def test_wide_gap_crossing_is_insufficient():
    obs = [(0, 0, 0), (30, 300, 0), (60, 600, 0), (90, 900, 0), (400, 1050, 0), (430, 1350, 0), (460, 1650, 0), (490, 1950, 0), (520, 2250, 0)]
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    assert by_stop(vis)[("S2", 1)].evidence_category == "insufficient_gps_evidence"


def test_stopping_near_but_not_at_the_stop_is_ambiguous():
    obs = drive(0, 0, 3000, 10, stops=[(940, 70)])  # 60 m before S2: signal or queue
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    v = by_stop(vis)[("S2", 1)]
    assert v.evidence_category == "ambiguous_stop_or_traffic"
    assert "outer" in v.category_reason


def test_one_episode_between_two_close_stops_is_not_assigned():
    pat = {"R|A": [("S1", 0, 3), ("S2", 1000, 3), ("S2b", 1020, 3), ("S3", 2000, 3), ("S4", 3000, 3)]}
    obs = drive(0, 0, 3000, 10, stops=[(1010, 70)])
    runs, vis, items, pts = build(LINE, pat, {1: obs})
    b = by_stop(vis)
    assert b[("S2", 1)].evidence_category != "strong_arrival" and b[("S2b", 1)].evidence_category != "strong_arrival"
    assert "ambiguous_stop_association" in {b[("S2", 1)].evidence_category, b[("S2b", 1)].evidence_category}


def test_queue_without_free_flow_is_ambiguous():
    obs = [(t, 700 + 5 * t / 30 * 12, 0) for t in range(0, 30 * 40, 30)]     # crawling ~7 km/h through S2
    obs = [o for o in obs if o[1] < 1300] + [(1300 + 30 * k, 1300 + 6 * k, 0) for k in range(0)]
    xs = np.array([o[1] for o in obs])
    i = int(np.argmin(np.abs(xs - 1000)))
    obs = obs[:i + 1] + [(obs[i][0] + 30, obs[i][1], 0), (obs[i][0] + 60, obs[i][1], 0)] + [(o[0] + 60, o[1], 0) for o in obs[i + 1:]]
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    v = by_stop(vis)[("S2", 1)]
    assert v.evidence_category == "ambiguous_stop_or_traffic"
    assert not v.freeflow_context


def test_run_starting_at_terminal_gives_departure_only_with_censored_arrival():
    obs = [(0, 0, 0), (30, 2, 0), (60, 1, 0)] + [(90 + 30 * k, 300 * (k + 1), 0) for k in range(10)]
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    v = by_stop(vis)[("S1", 1)]
    assert v.evidence_category == "departure_only"
    assert v.arrival_censored == "left_censored_run_start"
    assert np.isnan(v.arrival_lower_ts) and not np.isnan(v.event_ts_repr)
    assert v.event_ts_kind == "departure_interval_midpoint"


def test_long_dwell_at_intermediate_stop_is_ambiguous_but_not_at_terminal():
    obs = drive(0, 0, 3000, 10, stops=[(1000, 420), (3000, 600)])
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    b = by_stop(vis)
    assert b[("S2", 1)].evidence_category == "ambiguous_stop_or_traffic"
    assert b[("S4", 1)].evidence_category == "strong_arrival"          # terminal layover: one arrival, not repeated arrivals
    assert (vis.gtfs_stop_id == "S4").sum() == 1


def test_loop_revisit_gives_two_ordered_events():
    loop = [(0, 0), (1000, 0), (1000, 500), (0, 500), (0, 0), (1000, 0), (1000, 800)]
    pat = {"R|L": [("A", 0, 3), ("X", 500, 3), ("B", 1000, 250), ("C", 500, 503), ("D", 0, 250), ("X", 500, 3), ("E", 1000, 800)]}
    o = []
    t = 0
    pts_path = [(0, 0), (1000, 0), (1000, 500), (0, 500), (0, 0), (1000, 0), (1000, 800)]
    for (x0, y0), (x1, y1) in zip(pts_path[:-1], pts_path[1:]):
        L = np.hypot(x1 - x0, y1 - y0)
        for f in np.arange(0, L, 250):
            o.append((t, x0 + (x1 - x0) * f / L, y0 + (y1 - y0) * f / L))
            t += 30
            if abs(x0 + (x1 - x0) * f / L - 500) < 1 and y0 == 0 and y1 == 0:     # dwell at X on both passes
                o.append((t, 500, 0)); t += 30
                o.append((t, 500, 0)); t += 30
    o.append((t, 1000, 800))
    runs, vis, items, pts = build(loop, pat, {1: o})
    x = vis[vis.gtfs_stop_id == "X"].sort_values("scheduled_order")
    assert list(x.visit_occurrence) == [1, 2]
    assert list(x.evidence_category) == ["strong_arrival", "strong_arrival"]
    assert x.arrival_upper_ts.iloc[0] < x.arrival_upper_ts.iloc[1]          # repeated visit kept, in order
    assert runs.loop_points_resolved.iloc[0] > 0


def test_return_leg_dwell_is_not_given_to_outbound_stop():
    shape = [(0, 0), (1000, 0), (1000, -20), (0, -20)]                          # out and back on a two-way road
    pat = {"R|O": [("OUT0", 0, 3), ("OUT", 500, 3), ("TURN", 1000, -10), ("IN", 500, -23), ("IN0", 0, -23)]}
    o = [(30 * k, 250 * k, 0) for k in range(5)] + [(150, 1000, -20)]
    o += [(180, 750, -20), (210, 500, -20), (240, 500, -21), (270, 501, -20), (300, 250, -20), (330, 0, -20)]
    runs, vis, items, pts = build(shape, pat, {1: o})
    b = by_stop(vis)
    assert b[("IN", 1)].evidence_category == "strong_arrival"
    assert b[("OUT", 1)].evidence_category not in ("strong_arrival", "moderate_arrival")
    assert not (b[("OUT", 1)].arrival_upper_ts == b[("IN", 1)].arrival_upper_ts)


def test_run_off_every_pattern_is_not_associated():
    obs = [(30 * k, 300 * k, 900) for k in range(10)]                            # 900 m from the route
    runs, vis, items, pts = build(LINE, PAT, {1: obs})
    assert runs.pattern_association.iloc[0] == "no_pattern_match"
    assert len(vis) == 0


def test_tied_patterns_record_the_tie_and_scan_only_common_stops():
    pats = {"R|FULL": [("S1", 0, 3), ("S2", 1000, 3), ("S3", 2000, 3), ("S4", 3000, 3)],
            "R|SHORT": [("S1", 0, 3), ("S2", 1000, 3), ("S2x", 1500, 3)]}
    shapes = {"R|FULL": LINE, "R|SHORT": [(0, 0), (1500, 0)]}
    obs = drive(0, 0, 1300, 10, stops=[(1000, 70)])
    runs, vis, items, pts = build(LINE, pats, {1: obs}, shapes)
    assert runs.pattern_association.iloc[0] == "tied"
    assert set(runs.pattern_candidates.iloc[0].split(";")) == {"R|FULL", "R|SHORT"}
    v = by_stop(vis)[("S2", 1)]
    assert v.evidence_category == "strong_arrival" and v.pattern_id == "R|FULL"
    assert set(vis.gtfs_stop_id) <= {"S1", "S2"}                               # S3/S2x are not common or outside extent


def test_full_run_prefers_the_pattern_it_actually_follows():
    pats = {"R|FULL": [("S1", 0, 3), ("S2", 1000, 3), ("S3", 2000, 3), ("S4", 3000, 3)],
            "R|SHORT": [("S1", 0, 3), ("S2", 1000, 3), ("S2x", 1500, 3)]}
    shapes = {"R|FULL": LINE, "R|SHORT": [(0, 0), (1500, 0)]}
    runs, vis, items, pts = build(LINE, pats, {1: drive(0, 0, 3000, 10)}, shapes)
    assert runs.pattern_association.iloc[0] == "unique" and runs.pattern_candidates.iloc[0] == "R|FULL"


def test_each_stop_gets_at_most_one_row_per_run_and_runs_do_not_mix():
    o1 = drive(0, 0, 3000, 10, stops=[(1000, 70)])
    o2 = drive(5000, 0, 3000, 10, stops=[(2000, 70)])
    runs, vis, items, pts = build(LINE, PAT, {1: o1, 2: o2})
    assert not vis.duplicated(["run", "pattern_id", "scheduled_order"]).any()
    v1 = vis[vis.run == 1].set_index("gtfs_stop_id")
    v2 = vis[vis.run == 2].set_index("gtfs_stop_id")
    assert v1.loc["S2", "evidence_category"] == "strong_arrival" and v1.loc["S3", "evidence_category"] == "passage_only"
    assert v2.loc["S3", "evidence_category"] == "strong_arrival" and v2.loc["S2", "evidence_category"] == "passage_only"
    for r, v in [(1, v1), (2, v2)]:
        own = set(pts[pts.run == r].ts.astype(float))
        for c in ["arrival_lower_ts", "arrival_upper_ts", "passage_lower_ts", "passage_upper_ts"]:
            assert set(v[c].dropna()) <= own                                      # bounds never come from another run


def test_later_revisit_behind_progress_is_not_given_to_an_earlier_stop():
    # the bus runs S1 -> S4, returns on a parallel road (unprojected, 250 m away), then waits at S1 facing outbound
    # (same run): the wait must not become an arrival at S1, which the run left long before
    obs = [(0, -300, 0), (30, 0, 0), (60, 300, 0)] + [(60 + 30 * k, 300 + 300 * k, 0) for k in range(1, 10)]
    t = obs[-1][0]
    back = [(t + 30 * k, 3000 - 300 * k, 250) for k in range(1, 11)]
    t = back[-1][0]
    back += [(t + 60, 0, 120), (t + 90, -30, 60), (t + 120, -60, 3), (t + 150, -20, 2), (t + 180, 0, 2), (t + 210, 2, 3), (t + 240, 3, 2)]
    runs, vis, items, pts = build(LINE, PAT, {1: obs + back})
    v = by_stop(vis)[("S1", 1)]
    assert v.evidence_category not in ("strong_arrival", "moderate_arrival", "departure_only")
    assert (items.assigned == "behind_run_progress").any()
    assert np.isnan(v.arrival_upper_ts) and np.isnan(v.event_ts_repr)   # no time taken from the later wait
