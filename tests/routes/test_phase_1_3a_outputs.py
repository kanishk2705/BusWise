"""Output tests for Phase 1.3A. Set BUSWISE_GTFS, BUSWISE_P12F (approved inventory CSV), BUSWISE_P13A (output folder),
BUSWISE_P13A_WORK (work folder) and BUSWISE_P13A_SOURCES (sources JSON). Reads files only."""

import glob
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV = {k: os.environ.get(f"BUSWISE_{k}") for k in ["GTFS", "P12F", "P13A", "P13A_WORK", "P13A_SOURCES"]}
pytestmark = pytest.mark.skipif(not all(ENV.values()), reason="set BUSWISE_GTFS, BUSWISE_P12F, BUSWISE_P13A, BUSWISE_P13A_WORK, BUSWISE_P13A_SOURCES")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@pytest.fixture(scope="module")
def d():
    o = ENV["P13A"]
    S = pd.read_csv(os.path.join(o, "reconstructed_stop_sequences.csv"), dtype={"gtfs_stop_id": str, "route_id": str, "shape_id": str}, float_precision="round_trip")
    M = pd.read_csv(os.path.join(o, "route_reconstruction_metrics.csv"), dtype={"route_id": str})
    REC = pd.read_csv(os.path.join(o, "route_id_reconciliation.csv"), dtype=str)
    inv = pd.read_csv(ENV["P12F"], dtype={"gtfs_stop_id": str}, float_precision="round_trip").set_index("gtfs_stop_id")
    runs = pd.read_parquet(os.path.join(o, "evidence", "route_runs.parquet"))
    trips = pd.read_csv(os.path.join(ENV["GTFS"], "trips.txt"), dtype=str)
    st = pd.read_csv(os.path.join(ENV["GTFS"], "stop_times.txt"), dtype=str, usecols=["trip_id", "stop_id", "stop_sequence"])
    routes = pd.read_csv(os.path.join(ENV["GTFS"], "routes.txt"), dtype=str)
    return dict(S=S, M=M, REC=REC, inv=inv, runs=runs, trips=trips, st=st, routes=routes)


def test_no_duplicate_route_pattern_stop_entries(d):
    S = d["S"]
    assert not S.duplicated(["pattern_id", "scheduled_order"]).any()
    assert not S.duplicated(["pattern_id", "stop_sequence"]).any()


def test_stop_sequences_valid_and_consistent(d):
    S = d["S"]
    for pid, g in S.groupby("pattern_id"):
        assert list(g.scheduled_order) == list(range(1, len(g) + 1)), pid
        assert (np.diff(g.stop_sequence.astype(int)) > 0).all(), pid
        assert g.is_terminal.iloc[0] and g.is_terminal.iloc[-1]
    assert set(S.route_order_status) <= {"in_order", "order_conflict", "off_route"}
    assert set(S.stop_support_status) <= {"gps_passage_and_stopping", "gps_passage_only", "off_observed_path", "no_gps_passage", "route_not_observed"}


def test_every_stop_in_approved_inventory_with_same_working_coordinates(d):
    S, inv = d["S"], d["inv"]
    assert S.gtfs_stop_id.isin(inv.index).all()
    assert (S.working_lat.to_numpy() == inv.loc[S.gtfs_stop_id, "working_lat"].to_numpy()).all()
    assert (S.working_lon.to_numpy() == inv.loc[S.gtfs_stop_id, "working_lon"].to_numpy()).all()
    corrected = S[S.working_coordinate_source.str.startswith("approved")]
    assert corrected.gtfs_stop_id.nunique() <= 17 and len(corrected) > 0


def test_original_gtfs_stop_ids_and_order_preserved(d):
    S, trips, st = d["S"], d["trips"], d["st"]
    st = st.assign(seq=st.stop_sequence.astype(int)).sort_values(["trip_id", "seq"])
    sig = st.groupby("trip_id").stop_id.agg(" ".join)
    trips = trips.assign(sig=trips.trip_id.map(sig))
    gt = trips.groupby(["route_id", "shape_id"]).sig.agg(lambda s: sorted(set(s)))
    got = S.groupby(["route_id", "shape_id", "pattern_id"]).gtfs_stop_id.agg(" ".join).reset_index()
    for (r, shp), sigs in gt.items():
        mine = sorted(got[(got.route_id == r) & (got.shape_id == shp)].gtfs_stop_id)
        assert mine == sigs, (r, shp)
    assert set(S.gtfs_stop_id) <= set(st.stop_id)
    assert not S.gtfs_stop_id.str.startswith("PSG").any()      # group IDs never replace stop IDs


def test_opposite_direction_patterns_not_merged(d):
    S, routes = d["S"], d["routes"]
    assert (S.groupby("pattern_id").route_id.nunique() == 1).all()
    assert all(p.split("|")[0] == r for p, r in zip(S.pattern_id, S.route_id))
    base = routes.route_short_name.str.upper().str.replace(r"(UP|DOWN|DWON|DN)\s*$", "", regex=True)
    pairs = routes.assign(b=base).groupby("b").route_id.agg(list)
    pairs = [p for p in pairs if len(p) == 2]
    pats = S.groupby("route_id").pattern_id.agg(set)
    for a, b in pairs:
        if a in pats and b in pats:
            assert not pats[a] & pats[b]


def test_partial_trips_not_treated_as_full(d):
    r = d["runs"]
    cfg = json.load(open(os.path.join(ROOT, "scripts", "routes", "phase_1_3a_config.json")))["runs"]
    assert (r[r.run_class == "full_trip"].span_frac >= cfg["full_trip_min_span_frac"]).all()
    assert (r[r.run_class == "partial_trip"].span_frac < cfg["full_trip_min_span_frac"]).all()
    assert (r[r.run_class == "partial_trip"].span_frac >= cfg["trip_min_span_frac"]).all()
    M = d["M"]
    assert (M.trips == M.full_trips.fillna(0) + M.partial_trips.fillna(0)).all()     # routes without GPS have 0 trips


def check_segment_integrity(seg_dir, days, n_buckets, seg_cfg):
    """Exhaustive scan of the segmentation outputs: every expected bucket file of every expected day, every point.

    Fails (AssertionError) on a missing or unreadable expected file, on any run that crosses a gap > max_gap_s, holds a
    non-increasing timestamp, implies a step faster than max_jump_kmh, or holds more than one vehicle, route ID, trip ID
    or day, on a run found in more than one bucket file, and on any disagreement with the per-day run summaries
    (runs_<day>.parquet), so that no run or point can go unchecked. Returns the totals scanned."""
    assert days, "no expected days"
    expected = [os.path.join(seg_dir, f"b{b:02d}_{day}.parquet") for day in days for b in range(n_buckets)]
    missing = [f for f in expected + [os.path.join(seg_dir, f"runs_{day}.parquet") for day in days] if not os.path.isfile(f)]
    assert not missing, f"missing segmentation files: {missing[:5]} ({len(missing)} in all)"
    tot = dict(files=0, points=0, runs=0)
    seen = {}                                                     # run -> file it was first seen in
    for day in days:
        try:
            summary = pd.read_parquet(os.path.join(seg_dir, f"runs_{day}.parquet"), columns=["run", "n"])
        except Exception as e:                                    # unreadable file = failure, never a silent pass
            raise AssertionError(f"unreadable runs_{day}.parquet: {e!r}")
        day_counts = []
        day_values = set()
        for b in range(n_buckets):
            f = os.path.join(seg_dir, f"b{b:02d}_{day}.parquet")
            try:
                g = pd.read_parquet(f, columns=["route_id", "trip_id", "vehicle_id", "run", "ts", "x", "y", "day"])
            except Exception as e:
                raise AssertionError(f"unreadable {os.path.basename(f)}: {e!r}")
            assert g[["route_id", "trip_id", "vehicle_id", "run", "ts", "day"]].notna().all().all(), f"empty identity value in {f}"
            g = g.sort_values(["run", "ts"], kind="stable")
            run = g.run.to_numpy()
            same = run[1:] == run[:-1]
            dt = np.diff(g.ts.to_numpy()).astype(float)[same]
            step = np.hypot(np.diff(g.x.to_numpy()), np.diff(g.y.to_numpy()))[same]
            assert (dt > 0).all(), f"repeated or decreasing timestamp inside a run in {f}"
            assert (dt <= seg_cfg["max_gap_s"]).all(), f"run crosses a gap of {dt.max():.0f} s in {f}"
            kmh = step / dt * 3.6
            assert (kmh <= seg_cfg["max_jump_kmh"]).all(), f"run holds a {kmh.max():.1f} km/h jump in {f}"
            per = g.groupby("run").agg(v=("vehicle_id", "nunique"), r=("route_id", "nunique"), t=("trip_id", "nunique"),
                                       day=("day", "nunique"), n=("ts", "size"))
            for col, what in [("v", "vehicle IDs"), ("r", "route IDs"), ("t", "trip IDs"), ("day", "days")]:
                bad = per.index[per[col] > 1]
                assert len(bad) == 0, f"{len(bad)} runs hold more than one of {what} in {f}, e.g. run {bad[0]}"
            for r_ in per.index:
                assert r_ not in seen, f"run {r_} is split across {seen[r_]} and {os.path.basename(f)}"
                seen[r_] = os.path.basename(f)
            day_values |= set(g.day.unique().tolist())
            day_counts.append(per.n)
            tot["files"] += 1
            tot["points"] += len(g)
            tot["runs"] += len(per)
        assert len(day_values) <= 1, f"{day}: bucket files disagree on the day index {sorted(day_values)}"
        got = pd.concat(day_counts).sort_index()
        want = summary.set_index("run").n.sort_index()
        assert got.index.equals(want.index), f"{day}: runs in bucket files differ from runs_{day}.parquet"
        assert (got.to_numpy() == want.to_numpy()).all(), f"{day}: points per run differ from runs_{day}.parquet"
    return tot


def expected_segment_days():
    """Days come from the raw position files recorded in the Phase 1.3A source fingerprints, not from the work folder."""
    fp = json.load(open(os.path.join(ENV["P13A"], "fingerprints.json")))
    return sorted(re.search(r"(\d{4}-\d{2}-\d{2})", k).group(1) for k in fp["before"]["raw_gps"] if k.startswith("positions_"))


def test_runs_never_cross_invalid_gaps():
    """Exhaustive: all bucket files of all collected days (16 x 25 = 400 files, every point) of the current evidence set."""
    cfg = json.load(open(os.path.join(ROOT, "scripts", "routes", "phase_1_3a_config.json")))
    days = expected_segment_days()
    tot = check_segment_integrity(os.path.join(ENV["P13A_WORK"], "segments"), days, cfg["buckets"], cfg["segmentation"])
    assert tot["files"] == len(days) * cfg["buckets"]
    print(f"\nsegmentation scanned: {tot['files']} files, {tot['points']:,} points, {tot['runs']:,} runs")


def check_live_only_ids(REC, M, routes):
    un = REC[REC.match_status == "unmatched_live_only"]
    assert len(un) > 0
    assert un.live_route_id.notna().all() and (un.live_route_id.astype(str).str.strip() != "").all()
    assert not un.live_route_id.isin(routes.route_id).any()
    assert un.static_route_id.isna().all()                     # never forced onto a static route
    live = set(un.live_route_id.astype(str).str.strip())
    in_metrics = set(M.route_id.dropna().astype(str).str.strip())
    missing = sorted(live - in_metrics)
    assert not missing, f"{len(missing)} live-only route IDs missing from the metrics, e.g. {missing[:5]}"
    rows = M[M.route_id.astype(str).str.strip().isin(live)]
    assert len(rows) == len(live) and not rows.has_static.astype(bool).any()   # one row each, as a live-only route
    return un


def test_unmatched_live_ids_remain_identifiable(d):
    REC = d["REC"]
    check_live_only_ids(REC, d["M"], d["routes"])
    matched = REC[REC.match_status == "matched_exact_id"]
    assert (matched.live_route_id == matched.static_route_id).all()
    assert REC.live_route_id.dropna().is_unique


def test_low_confidence_routes_kept(d):
    M = d["M"]
    assert {"high", "medium", "low", "insufficient_evidence"} >= set(M.confidence)
    assert (M.confidence == "insufficient_evidence").sum() > 0
    assert set(d["routes"].route_id) <= set(M.route_id)                       # every GTFS route reported
    assert set(d["S"].route_id) == set(d["trips"].route_id)


def test_previous_phase_sources_unchanged():
    fp = json.load(open(os.path.join(ENV["P13A"], "fingerprints.json")))
    assert fp["unchanged"]
    src = json.load(open(ENV["P13A_SOURCES"]))
    for k, folder in src.items():
        for rel, h in list(fp["before"][k].items())[:50]:
            assert sha(os.path.join(folder, rel)) == h, f"{k}/{rel}"


def test_assembly_reproducible(tmp_path):
    out = tmp_path / "o"
    args = [sys.executable, os.path.join(ROOT, "scripts", "routes", "phase_1_3a_assemble.py"), "--work", ENV["P13A_WORK"], "--gtfs-dir", ENV["GTFS"],
            "--inventory", ENV["P12F"], "--out", str(out), "--sources", ENV["P13A_SOURCES"], "--no-charts"]
    subprocess.run(args, check=True, capture_output=True)
    for f in ["reconstructed_stop_sequences.csv", "route_reconstruction_metrics.csv", "route_id_reconciliation.csv",
              "route_reconstruction_exceptions.csv", "reconstructed_route_paths.geojson"]:
        assert sha(out / f) == sha(os.path.join(ENV["P13A"], f)), f


@pytest.mark.skipif(not os.environ.get("BUSWISE_SLOW"), reason="set BUSWISE_SLOW=1 to re-run one bucket of the reconstruction (~1 min)")
def test_reconstruction_bucket_reproducible(tmp_path):
    """Re-run the reconstruct stage for one bucket in a separate process and compare with the stored bucket outputs."""
    import shutil
    work = tmp_path / "w"
    (work / "segments").mkdir(parents=True)
    for f in glob.glob(os.path.join(ENV["P13A_WORK"], "segments", "b05_*.parquet")):
        os.symlink(f, work / "segments" / os.path.basename(f))
    args = [sys.executable, os.path.join(ROOT, "scripts", "routes", "phase_1_3a.py"), "--raw", "unused", "--gtfs-dir", ENV["GTFS"],
            "--p12a", os.environ["BUSWISE_P12A"], "--p12b", os.environ["BUSWISE_P12B"], "--inventory", ENV["P12F"], "--work", str(work),
            "--stage", "reconstruct", "--buckets", "5"]
    subprocess.run(args, check=True, capture_output=True, env={**os.environ, "PYTHONHASHSEED": "12345"})
    for k in ["metrics", "stops", "bins", "runs"]:
        a = pd.read_parquet(work / "buckets" / f"{k}_b05.parquet")
        b = pd.read_parquet(os.path.join(ENV["P13A_WORK"], "buckets", f"{k}_b05.parquet"))
        pd.testing.assert_frame_equal(a, b, check_exact=True)
