"""Unit tests for the Phase 1.3A reconstruction functions on small synthetic cases (no project data needed)."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "routes"))
import phase_1_3a as P  # noqa: E402

CFG = json.load(open(os.path.join(ROOT, "scripts", "routes", "phase_1_3a_config.json")))
KX, KY = P.to_xy(1.0, 1.0)


def ll(x, y):
    lat, lon = P.to_latlon(np.asarray(x, float), np.asarray(y, float))
    return lat, lon


def positions(rows):
    """rows: (vehicle, route, trip, ts, x, y)"""
    d = pd.DataFrame(rows, columns=["vehicle_id", "route_id", "trip_id", "ts", "x", "y"])
    d["lat"], d["lon"] = ll(d.x, d.y)
    return d.drop(columns=["x", "y"])


X0, Y0 = P.to_xy(28.6, 77.2)
X0, Y0 = float(X0), float(Y0)


def east_line(n=50, step=100.0):
    return np.column_stack([X0 + np.arange(n) * step, np.full(n, Y0)])


# ---- segmentation
def test_runs_break_on_gap_route_trip_and_jump():
    rows = [("V1", "10", "10_7_0", 1000 + 30 * i, X0 + 200 * i, Y0) for i in range(5)]           # run 1
    rows += [("V1", "10", "10_7_0", 1120 + 700, X0 + 1000, Y0)]                                 # gap 700 s -> new run
    rows += [("V1", "11", "11_8_0", 1120 + 730, X0 + 1100, Y0)]                                 # route change -> new run
    rows += [("V1", "11", "11_8_5", 1120 + 760, X0 + 1200, Y0)]                                 # trip change -> new run
    rows += [("V1", "11", "11_8_5", 1120 + 790, X0 + 4200, Y0)]                                 # 3 km in 30 s -> jump -> new run
    rows += [("V2", "10", "10_7_9", 1000, X0, Y0 + 50)]                                         # other vehicle
    d = P.segment_runs(positions(rows), CFG)
    v1 = d[d.vehicle_id == "V1"]
    assert v1.run.nunique() == 5
    assert list(v1.break_reason[v1.break_reason != ""]) == ["new_vehicle", "gap", "route_change", "trip_change", "jump"]
    assert d[d.vehicle_id == "V2"].run.nunique() == 1 and not set(d[d.vehicle_id == "V2"].run) & set(v1.run)
    # no run spans a gap of more than max_gap_s
    for _, g in d.groupby("run"):
        assert (np.diff(g.ts) <= CFG["segmentation"]["max_gap_s"]).all()


def test_heading_comes_from_movement():
    rows = [("V1", "10", "t", 1000 + 30 * i, X0 + 100 * i, Y0) for i in range(4)]               # moving east
    rows += [("V2", "10", "t2", 1000 + 30 * i, X0, Y0 + 100 * i) for i in range(4)]              # moving north
    rows += [("V3", "10", "t3", 1000 + 30 * i, X0, Y0) for i in range(3)]                        # stationary
    d = P.segment_runs(positions(rows), CFG)
    assert np.allclose(d[d.vehicle_id == "V1"].hd, 90, atol=0.5)
    assert np.allclose(d[d.vehicle_id == "V2"].hd, 0, atol=0.5) or np.allclose(d[d.vehicle_id == "V2"].hd % 360, 0, atol=0.5)
    assert d[d.vehicle_id == "V3"].hd.isna().all()


# ---- projection on a shared road used in both directions (out-and-back loop)
def out_and_back():
    out = east_line(21, 100.0)
    back = out[::-1][1:] + np.array([0, 8.0])           # return leg 8 m to the north, same road
    return P.Ref(np.vstack([out, back]), 5, "test")


def test_projection_uses_direction_on_shared_road():
    ref = out_and_back()
    x = np.array([X0 + 500, X0 + 500]); y = np.array([Y0 + 4, Y0 + 4])
    m, d = P.project(ref, x, y, np.array([90.0, 270.0]), CFG)
    assert m[0] == pytest.approx(500, abs=10)           # eastbound -> outbound leg
    assert m[1] == pytest.approx(3500, abs=10)          # westbound -> return leg (2000 + 1500)


def test_points_far_from_reference_are_not_projected():
    ref = P.Ref(east_line(), 5, "test")
    m, d = P.project(ref, np.array([X0 + 500]), np.array([Y0 + 300]), np.array([90.0]), CFG)
    assert np.isnan(m[0]) and np.isinf(d[0])


# ---- run classification: partial trips are never full trips
def test_run_classes():
    L = 4900.0
    rows = []
    rows += [(1, i, i * 100.0) for i in range(50)]                       # full trip
    rows += [(2, i, 1000 + i * 50.0) for i in range(40)]                 # partial (span ~0.4)
    rows += [(3, i, 3000 - i * 60.0) for i in range(40)]                 # reverse
    rows += [(4, i, np.nan if i % 3 else 100.0 * i) for i in range(30)]  # mostly off path
    rows += [(5, i, 2000 + (i % 2) * 3.0) for i in range(30)]            # stationary
    rp = pd.DataFrame(rows, columns=["run", "ts", "m"])
    c = P.classify_runs(rp, L, CFG).set_index("run").run_class.to_dict()
    assert c == {1: "full_trip", 2: "partial_trip", 3: "reverse_direction", 4: "off_path", 5: "short_or_stationary"}


# ---- path bins need two different buses
def test_bins_need_two_buses():
    ref = P.Ref(east_line(5), 5, "test")
    m = np.array([10.0, 12, 14, 60, 62, 64])
    x = X0 + m; y = np.full(6, Y0)
    veh = np.array(["A", "A", "A", "A", "B", "B"])
    b = P.bin_path(ref, m, x, y, veh, CFG)
    assert not b.loc[0, "supported"]            # 3 points, 1 bus
    assert b.loc[2, "supported"]                # 3 points, 2 buses
    assert b.loc[0, "work_source"] == "reference_fill" and b.loc[2, "work_source"] == "gps_median"


# ---- stop placement
def test_stops_in_order_conflict_and_off_route():
    ref = P.Ref(east_line(), 5, "test")
    sx = [X0 + 500, X0 + 1500, X0 + 1000, X0 + 2500, X0 + 3000]
    sy = [Y0 + 10, Y0 - 10, Y0 + 5, Y0 + 400, Y0]
    h = [[90.0]] * 5
    res = P.place_stops(ref, sx, sy, h, CFG)
    st = [r[2] for r in res]
    assert st[0] == "in_order" and st[3] == "off_route" and st[4] == "in_order"
    assert sorted(st[1:3]) == ["in_order", "order_conflict"]      # one of the two swapped stops is out of order
    assert res[0][0] == pytest.approx(500, abs=5)


def test_closed_loop_first_stop_does_not_cascade():
    """Regression: on a closed loop the first stop lies at both the start and the end of the shape.
    A greedy placement put it at the end and marked every later stop as an order conflict."""
    sq = np.array([[0, 0], [2000, 0], [2000, 2000], [0, 2000], [0, 0]], float) + [X0, Y0]
    ref = P.Ref(sq, 5, "test")
    sx = [X0 + 5, X0 + 1000, X0 + 2000, X0 + 1000, X0 + 5]
    sy = [Y0 + 5, Y0 + 5, Y0 + 1000, Y0 + 1995, Y0 + 1000]
    h = [[180.0, 90.0], [90.0], [0.0], [270.0], [180.0]]            # terminal served on arrival and departure
    res = P.place_stops(ref, sx, sy, h, CFG)
    assert [r[2] for r in res] == ["in_order"] * 5
    m = [r[0] for r in res]
    assert m == sorted(m) and m[0] < 50


def test_loop_stop_visited_twice_gets_two_increasing_positions():
    ref = out_and_back()
    s = (X0 + 1000, Y0 + 4)
    res = P.place_stops(ref, [X0 + 200, s[0], X0 + 1800, s[0]], [Y0, s[1], Y0 + 6, s[1]], [[], [], [], []], CFG)
    m = [r[0] for r in res]
    assert [r[2] for r in res] == ["in_order"] * 4
    assert m[1] == pytest.approx(1000, abs=10) and m[3] == pytest.approx(3000, abs=10) and m == sorted(m)


def test_opposite_direction_stop_is_flagged_not_silently_matched():
    ref = P.Ref(east_line(), 5, "test")
    res = P.place_stops(ref, [X0 + 800], [Y0 + 12], [[270.0]], CFG)     # westbound stop beside an eastbound route
    assert res[0][3] == "heading_mismatch"


# ---- confidence categories
def test_confidence_levels_and_live_only_cap():
    hi = dict(has_static=True, days=20, buses=40, trips=200, path_coverage=0.98, direction_consistency=0.97, stop_order_consistency=1.0,
              stops_on_path_share=0.95, shape_dev_median_m=8)
    assert P.route_confidence(hi, CFG) == "high"
    assert P.route_confidence({**hi, "has_static": False}, CFG) == "low"
    assert P.route_confidence({**hi, "trips": 12, "shape_dev_median_m": 60}, CFG) == "medium"
    assert P.route_confidence({**hi, "trips": 3, "path_coverage": 0.5, "direction_consistency": 0.5}, CFG) == "low"
    assert P.route_confidence({**hi, "trips": 0}, CFG) == "insufficient_evidence"
    assert P.route_confidence({"has_static": True, "trips": 0, "path_coverage": 0.0}, CFG) == "insufficient_evidence"


def test_bus_driving_against_the_route_is_reverse_not_off_path():
    """Heading-aware projection drops points moving against the route; the heading-free projection must still
    recognise the run as travelling the same road in the opposite direction."""
    ref = P.Ref(east_line(), 5, "test")
    xs = X0 + 3000 - np.arange(30) * 60.0                                  # westbound along an eastbound route
    ys = np.full(30, Y0 + 5)
    hd = np.full(30, 270.0)
    m, _ = P.project(ref, xs, ys, hd, CFG)
    assert np.isnan(m).all()                                               # not projected in the route's direction
    dfree, ifree = ref.tree.query(np.column_stack([xs, ys]))
    rp = pd.DataFrame({"run": 7, "ts": np.arange(30), "m": m, "m_free": ref.cum[ifree]})
    assert P.classify_runs(rp, ref.L, CFG).run_class.iloc[0] == "reverse_direction"
    # a run on a different road stays off_path
    rp2 = pd.DataFrame({"run": 8, "ts": np.arange(30), "m": np.nan, "m_free": np.nan})
    assert P.classify_runs(rp2, ref.L, CFG).run_class.iloc[0] == "off_path"


def test_live_only_reference_is_representative_not_longest():
    """A long one-off detour must not become the reference of a live-only route."""
    rows = []
    for r in range(6):                                                    # six ordinary trips along one road (5 km)
        rows += [(r, i, X0 + i * 100.0, Y0 + r) for i in range(50)]
    rows += [(99, i, X0 + i * 100.0, Y0 + 3000 + (i % 7) * 50) for i in range(120)]   # one long run elsewhere (12 km)
    g = pd.DataFrame(rows, columns=["run", "ts", "x", "y"])
    assert P.representative_run(g, CFG) != 99
