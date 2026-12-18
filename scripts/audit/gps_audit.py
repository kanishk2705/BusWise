"""BusWise Phase 1.1: GPS data audit.

Reads the daily files the collector and the nightly job produce
(positions_<date>.parquet and health_<date>.parquet, one pair per IST date)
and, optionally, the official static GTFS. Writes tables, charts and a run log.
Nothing is ever written to the input folders.

Usage
    python scripts/audit/gps_audit.py --raw-dir <folder with the daily parquet files>
        --out <output folder> [--gtfs-dir <static GTFS folder>]
        [--start 2026-11-14] [--end 2026-12-17] [--config scripts/audit/audit_config.json]

The daily files come from the GitHub releases raw-YYYY-MM-DD.
Each day is read on its own, so memory use is about one day of data.
All reporting is in IST (UTC+05:30); timestamps in the files are Unix seconds (UTC).
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
POS_COLS = ["vehicle_id", "vehicle_label", "route_id", "trip_id", "trip_start_date",
            "trip_start_time", "lat", "lon", "speed", "bearing", "ts", "fetched_at"]
HEALTH_COLS = ["fetched_at", "status", "entities", "kept", "dropped_bbox", "dropped_stale",
               "dropped_repeat", "dropped_jump", "dropped_stationary", "header_ts", "latency_ms"]
# The feed moved from OTD to the Delhi Transport Stack; the first new-feed position is on 16 Dec 2026.
NEW_FEED_FROM = "2026-12-16"


# ----------------------------------------------------------------------------- helpers

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def hav_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000.0 * 2 * np.arcsin(np.sqrt(h))


def xy(lat, lon, lat0=28.6):
    """Local metres (equirectangular), good to well under 1% across Delhi."""
    return np.column_stack([np.asarray(lon) * 111320.0 * np.cos(np.radians(lat0)),
                            np.asarray(lat) * 110540.0])


def runs(mask):
    """Start and end (inclusive) indices of runs of True in a 1-D boolean array."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


class Hist:
    """Histogram accumulated over days (fixed bins, with an overflow count)."""

    def __init__(self, edges):
        self.edges = np.asarray(edges, float)
        self.counts = np.zeros(len(edges) - 1, np.int64)
        self.over = 0
        self.under = 0

    def add(self, x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        self.counts += np.histogram(x, self.edges)[0]
        self.over += int((x >= self.edges[-1]).sum())
        self.under += int((x < self.edges[0]).sum())

    def to_dict(self):
        return {"edges": self.edges.tolist(), "counts": self.counts.tolist(),
                "overflow": self.over, "underflow": self.under}


def date_range(a, b):
    d = date.fromisoformat(a)
    while d <= date.fromisoformat(b):
        yield d.isoformat()
        d += timedelta(days=1)


# ----------------------------------------------------------------------------- static GTFS

class Static:
    def __init__(self, gdir, cfg):
        self.ok = gdir is not None and os.path.exists(os.path.join(gdir, "routes.txt"))
        if not self.ok:
            log("no static GTFS given: route checks against the timetable are skipped")
            return
        from scipy.spatial import cKDTree
        self.cKDTree = cKDTree
        self.routes = pd.read_csv(os.path.join(gdir, "routes.txt"), dtype=str)
        self.trips = pd.read_csv(os.path.join(gdir, "trips.txt"), dtype=str,
                                 usecols=["route_id", "trip_id", "shape_id"])
        self.stops = pd.read_csv(os.path.join(gdir, "stops.txt"), dtype={"stop_id": str})
        self.stop_tree = cKDTree(xy(self.stops.stop_lat, self.stops.stop_lon))
        depot = self.stops.stop_name.str.contains("depot", case=False, na=False)
        self.depot_tree = cKDTree(xy(self.stops.stop_lat[depot], self.stops.stop_lon[depot])) if depot.any() else None
        self.shapes_path = os.path.join(gdir, "shapes.txt")
        self.cfg = cfg
        self._shape_pts = None
        name = self.routes.route_short_name.fillna("").str.strip()
        up = name.str.upper()
        self.routes["direction_token"] = np.select(
            [up.str.endswith("UP") | up.str.contains(r"\(\+\)"), up.str.endswith("DOWN") | up.str.contains(r"\(-\)")],
            ["UP", "DOWN"], "none")
        self.routes["is_stl"] = up.str.contains("STL")
        self.routes["base_name"] = up.str.replace(r"(UP|DOWN|DWON)\s*$", "", regex=True).str.strip()
        self.route_info = self.routes.set_index("route_id")

    def shape_points(self):
        """Shape points per route_id, densified so neighbouring points are at most densify_m apart."""
        if self._shape_pts is not None:
            return self._shape_pts
        step = self.cfg["route_geometry"]["densify_m"]
        sh = pd.read_csv(self.shapes_path, dtype={"shape_id": str})
        sh = sh.sort_values(["shape_id", "shape_pt_sequence"])
        pts = {}
        for sid, g in sh.groupby("shape_id", sort=False):
            p = xy(g.shape_pt_lat.values, g.shape_pt_lon.values)
            out = [p[:1]]
            for a, b in zip(p[:-1], p[1:]):
                n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
                t = np.linspace(0, 1, n + 1)[1:, None]
                out.append(a + (b - a) * t)
            pts[sid] = np.vstack(out)
        by_route = defaultdict(list)
        for r, s in self.trips.dropna(subset=["shape_id"]).drop_duplicates(["route_id", "shape_id"])[["route_id", "shape_id"]].itertuples(index=False, name=None):
            if s in pts:
                by_route[r].append(pts[s])
        self._shape_pts = {r: np.vstack(v) for r, v in by_route.items()}
        return self._shape_pts


# ----------------------------------------------------------------------------- one day

def audit_day(day, raw, cfg, st, hists, route_rows):
    off = timedelta(minutes=cfg["timezone_offset_minutes"])
    pf = os.path.join(raw, f"positions_{day}.parquet")
    hf = os.path.join(raw, f"health_{day}.parquet")
    out = {"date": day, "feed": "new (Delhi Transport Stack)" if day >= NEW_FEED_FROM else "old (OTD)"}
    hourly = pd.DataFrame({"date": day, "hour": range(24), "expected_polls": 3600 // cfg["poll_seconds"]})
    if not os.path.exists(pf):
        out["status"] = "unavailable"
        hourly["polls"] = 0
        hourly["records"] = 0
        hourly["buses"] = 0
        return out, hourly

    schema = pq.read_schema(pf)
    out["schema"] = ";".join(f"{f.name}:{f.type}" for f in schema)
    missing = [c for c in POS_COLS if c not in schema.names]
    if missing:
        raise ValueError(f"{pf}: missing columns {missing}")
    p = pd.read_parquet(pf, columns=POS_COLS)
    for c in ["vehicle_id", "vehicle_label", "route_id", "trip_id", "trip_start_date", "trip_start_time"]:
        p[c] = p[c].astype("string")

    # ---- health log (polls)
    if os.path.exists(hf):
        h = pd.read_parquet(hf, columns=[c for c in HEALTH_COLS if c in pq.read_schema(hf).names])
        h = h.sort_values("fetched_at")
        hh = (pd.to_datetime(h.fetched_at, unit="s") + off).dt.hour
        hourly["polls"] = hourly.hour.map(hh.value_counts()).fillna(0).astype(int)
        ent = int(h.entities.sum())
        e = (h.entities == 0).to_numpy()
        t = h.fetched_at.to_numpy(float)
        longest, start = 0.0, None
        for i, x in enumerate(e):
            if x and start is None:
                start = t[i - 1] if i > 0 else t[i]
            if not x and start is not None:
                longest, start = max(longest, t[i] - start), None
        if start is not None:
            longest = max(longest, t[-1] - start)
        out.update(polls=len(h), poll_coverage_pct=round(100 * len(h) / (86400 / cfg["poll_seconds"]), 2),
                   http_errors=int((h.status != 200).sum()), empty_polls=int((h.entities == 0).sum()),
                   longest_empty_stretch_min=round(longest / 60, 1), reports_returned=ent,
                   kept_by_collector=int(h.kept.sum()))
        for k in ["dropped_bbox", "dropped_stale", "dropped_repeat", "dropped_jump", "dropped_stationary"]:
            out[k] = int(h[k].sum())
            out[k + "_pct"] = round(100 * h[k].sum() / ent, 3) if ent else np.nan
        if "header_ts" in h:
            ha = (h.fetched_at - h.header_ts)[h.header_ts.notna() & (h.entities > 0)]
            out["feed_header_age_median_s"] = float(ha.median()) if len(ha) else np.nan
        out["latency_median_ms"] = float(h.latency_ms.median())
    else:
        hourly["polls"] = np.nan

    # ---- coverage
    tsl = pd.to_datetime(p.ts, unit="s") + off
    hr = tsl.dt.hour
    hourly["records"] = hourly.hour.map(hr.value_counts()).fillna(0).astype(int)
    hourly["buses"] = hourly.hour.map(p.groupby(hr).vehicle_id.nunique()).fillna(0).astype(int)
    out.update(records=len(p), first_record_ist=str(tsl.min()), last_record_ist=str(tsl.max()),
               buses=int(p.vehicle_id.nunique()), route_ids=int(p.route_id.nunique()),
               trip_ids=int(p.trip_id.nunique()),
               hours_with_records=int((hourly.records > 0).sum()),
               missing_hours=",".join(str(x) for x in hourly.hour[hourly.records == 0]),
               hours_below_poll_threshold=",".join(str(x) for x in hourly.hour[hourly.polls < cfg["hour_min_polls"]]))
    out["records_outside_ist_date"] = int((tsl.dt.strftime("%Y-%m-%d") != day).sum())

    # ---- fields
    bb = cfg["bbox"]
    out.update(
        null_vehicle_id=int(p.vehicle_id.isna().sum()), null_route_id=int(p.route_id.isna().sum()),
        null_trip_id=int(p.trip_id.isna().sum()), null_lat_lon=int((p.lat.isna() | p.lon.isna()).sum()),
        null_ts=int(p.ts.isna().sum()), zero_lat_lon=int(((p.lat == 0) | (p.lon == 0)).sum()),
        outside_bbox=int((~p.lat.between(bb["lat_min"], bb["lat_max"]) | ~p.lon.between(bb["lon_min"], bb["lon_max"])).sum()),
        lat_min=float(p.lat.min()), lat_max=float(p.lat.max()), lon_min=float(p.lon.min()), lon_max=float(p.lon.max()),
        vehicle_id_pattern_pct=round(100 * p.vehicle_id.str.match(cfg["vehicle_id_pattern"]).mean(), 3),
        label_equals_id_pct=round(100 * (p.vehicle_label == p.vehicle_id).mean(), 3),
        route_id_numeric_pct=round(100 * p.route_id.str.fullmatch(r"\d+").mean(), 3),
        trip_id_parts=json.dumps({int(k): int(v) for k, v in p.trip_id.str.count("_").add(1).value_counts().sort_index().items()}),
        trip_start_time_valid_pct=round(100 * p.trip_start_time.str.fullmatch(r"\d{2}:\d{2}:\d{2}").mean(), 3),
        trip_start_date_same_or_prev_day_pct=round(100 * p.trip_start_date.isin(
            [day.replace("-", ""), (date.fromisoformat(day) - timedelta(days=1)).isoformat().replace("-", "")]).mean(), 3),
        speed_present_pct=round(100 * p.speed.notna().mean(), 3),
        bearing_present_pct=round(100 * p.bearing.notna().mean(), 3),
        future_ts=int((p.ts > p.fetched_at + 5).sum()),
    )

    # ---- duplicates
    out["exact_duplicate_rows"] = int(p.duplicated().sum())
    out["duplicate_bus_timestamp"] = int(p.duplicated(["vehicle_id", "ts"]).sum())

    # ---- per-bus sequences
    p = p.sort_values(["vehicle_id", "fetched_at", "ts"], kind="stable").reset_index(drop=True)
    same = p.vehicle_id.to_numpy()[1:] == p.vehicle_id.to_numpy()[:-1]
    ts = p.ts.to_numpy(np.int64)
    dt = (ts[1:] - ts[:-1]).astype(float)
    out["ts_not_increasing"] = int(((dt <= 0) & same).sum())
    d = hav_m(p.lat.to_numpy()[:-1], p.lon.to_numpy()[:-1], p.lat.to_numpy()[1:], p.lon.to_numpy()[1:])
    samexy = (p.lat.to_numpy()[1:] == p.lat.to_numpy()[:-1]) & (p.lon.to_numpy()[1:] == p.lon.to_numpy()[:-1])
    out["repeated_coordinates_exact"] = int((samexy & same).sum())
    gap = dt[same]
    out.update(interval_median_s=float(np.median(gap)), interval_p90_s=float(np.quantile(gap, .9)),
               interval_le_60s_pct=round(100 * (gap <= 60).mean(), 2))
    hists["interval_s"].add(gap)
    age = (p.fetched_at - p.ts).to_numpy(float)
    hists["age_s_" + ("new" if day >= NEW_FEED_FROM else "old")].add(age)
    out.update(age_median_s=float(np.median(age)), age_p95_s=float(np.quantile(age, .95)),
               age_over_flag_pct=round(100 * (age > cfg["position_age_flag_s"]).mean(), 3))

    # implied speed
    ic = cfg["implied_speed"]
    ok = same & (dt > 0) & (dt <= ic["max_pair_gap_s"])
    v = d[ok] / dt[ok] * 3.6
    hists["implied_kmh"].add(v)
    out.update(implied_pairs=int(ok.sum()), implied_kmh_median=round(float(np.median(v)), 2),
               implied_kmh_moving_median=round(float(np.median(v[v > 3])), 2),
               implied_over_suspicious=int((v > ic["suspicious_kmh"]).sum()),
               implied_over_suspicious_pct=round(100 * (v > ic["suspicious_kmh"]).mean(), 4),
               implied_over_cap=int((v > ic["collector_cap_kmh"]).sum()))
    dtb = pd.cut(dt[ok], [0, 15, 30, 45, 60, 90, 120])
    sus = pd.Series(v > ic["suspicious_kmh"]).groupby(np.asarray(dtb.codes)).sum()
    for code, cnt in sus.items():
        if code >= 0:
            hists["jumps_by_gap"][str(dtb.categories[code])] += int(cnt)
    hists["pairs_by_gap"] = hists.get("pairs_by_gap", defaultdict(int))
    for code, cnt in pd.Series(np.asarray(dtb.codes)).value_counts().items():
        if code >= 0:
            hists["pairs_by_gap"][str(dtb.categories[code])] += int(cnt)

    # stationary episodes (consecutive kept positions of a bus within radius_m)
    sc = cfg["stationary"]
    stat = same & (d < sc["radius_m"])
    s0, s1 = runs(stat)
    ep_start, ep_end = s0, s1 + 1  # row indices
    dur = (ts[ep_end] - ts[ep_start]).astype(float)
    rows_in = int((ep_end - ep_start + 1).sum())
    edges = [0] + sc["episode_classes_s"] + [10 ** 9]
    cls = pd.cut(dur, edges, right=False, labels=["<2 min", "2-15 min", "15 min-2 h", "2-6 h", ">=6 h"])
    out["stationary_episodes"] = int(len(dur))
    out["rows_in_stationary_episodes"] = rows_in
    out["rows_in_stationary_episodes_pct"] = round(100 * rows_in / len(p), 2)
    for k, cnt in pd.Series(cls).value_counts().items():
        out[f"episodes_{k}"] = int(cnt)
    out["buses_with_episode_over_6h"] = len(set(p.vehicle_id.to_numpy()[ep_start[dur >= 21600]]))
    hists["stationary_min"].add(dur / 60)
    if st.ok and len(dur):
        pxy = xy(p.lat.to_numpy()[ep_start], p.lon.to_numpy()[ep_start])
        near_stop = st.stop_tree.query(pxy, distance_upper_bound=sc["stop_match_radius_m"])[0] < np.inf
        near_depot = (st.depot_tree.query(pxy, distance_upper_bound=300)[0] < np.inf) if st.depot_tree is not None else np.zeros(len(dur), bool)
        for k in ["<2 min", "2-15 min", "15 min-2 h", "2-6 h", ">=6 h"]:
            m = np.asarray(cls == k)
            if m.any():
                out[f"episodes_{k}_at_stop_pct"] = round(100 * near_stop[m].mean(), 1)
                out[f"episodes_{k}_near_depot_pct"] = round(100 * near_depot[m].mean(), 1)

    # speed field
    sf = cfg["speed_field"]
    sp = p.speed.to_numpy(float)
    out.update(speed_zero_pct=round(100 * (sp == 0).mean(), 3), speed_negative=int((sp < 0).sum()),
               speed_median=float(np.nanmedian(sp)), speed_p99=float(np.nanquantile(sp, .99)),
               speed_max=float(np.nanmax(sp)))
    hists["speed_" + ("new" if day >= NEW_FEED_FROM else "old")].add(sp)
    okc = same & (dt > 0) & (dt <= sf["compare_max_pair_gap_s"])
    gv = d[okc] / dt[okc] * 3.6
    sv = sp[1:][okc]
    if np.nanstd(sv) > 0:
        out["speed_vs_gps_spearman"] = round(float(pd.Series(sv).corr(pd.Series(gv), method="spearman")), 3)
        out["speed_vs_gap_spearman"] = round(float(pd.Series(sv).corr(pd.Series(dt[okc]), method="spearman")), 3)
        out["speed_vs_age_spearman"] = round(float(pd.Series(sv).corr(pd.Series(age[1:][okc]), method="spearman")), 3)
        b = pd.cut(sv, sf["bins"], right=False)
        tab = pd.DataFrame({"bin": b.astype(str), "gps": gv}).groupby("bin", sort=False).gps.agg(["median", "size"])
        hists["speed_bins"][day] = tab.reset_index().to_dict("records")

    # ---- route IDs: per-day aggregates
    g = p.groupby("route_id")
    rr = pd.DataFrame({"records": g.size(), "buses": g.vehicle_id.nunique(),
                       "lat_mean": g.lat.mean(), "lon_mean": g.lon.mean(),
                       "lat_min": g.lat.min(), "lat_max": g.lat.max(), "lon_min": g.lon.min(), "lon_max": g.lon.max()})
    rr["date"] = day
    route_rows.append(rr.reset_index())
    out["vehicles_with_multiple_route_ids_pct"] = round(100 * (p.groupby("vehicle_id").route_id.nunique() > 1).mean(), 2)
    if st.ok:
        known = p.route_id.isin(st.routes.route_id)
        out["records_route_id_in_static_pct"] = round(100 * known.mean(), 3)
        out["route_ids_in_static_pct"] = round(100 * pd.Series(p.route_id.unique()).isin(st.routes.route_id).mean(), 2)
        out["trip_ids_in_static"] = int(pd.Series(p.trip_id.unique()).isin(st.trips.trip_id).sum())
    return out, hourly


# ----------------------------------------------------------------------------- route investigation

def route_investigation(raw, cfg, st, outdir):
    """Detailed route-ID checks on the configured sample days."""
    rg, tc = cfg["route_geometry"], cfg["trips"]
    res, geo_rows = {}, []
    shape_pts = st.shape_points() if st.ok else {}
    trees = {}
    rng = np.random.default_rng(0)
    for day in rg["days"]:
        pf = os.path.join(raw, f"positions_{day}.parquet")
        if not os.path.exists(pf):
            log(f"route investigation: {day} missing, skipped")
            continue
        p = pd.read_parquet(pf, columns=["vehicle_id", "route_id", "trip_id", "lat", "lon", "ts"])
        p = p.sort_values(["vehicle_id", "ts"], kind="stable")
        g = p.groupby(["vehicle_id", "trip_id"], sort=False)
        t = g.agg(route_id=("route_id", "first"), nroute=("route_id", "nunique"), n=("ts", "size"),
                  t0=("ts", "min"), t1=("ts", "max"), lat0=("lat", "first"), lon0=("lon", "first"),
                  lat1=("lat", "last"), lon1=("lon", "last")).reset_index()
        t["dur_min"] = (t.t1 - t.t0) / 60
        t["span_km"] = hav_m(t.lat0, t.lon0, t.lat1, t.lon1) / 1000
        r = {"trips": int(len(t)), "trips_with_more_than_one_route_id": int((t.nroute > 1).sum()),
             "trip_ids_shared_by_several_buses": int(t.trip_id.duplicated(keep=False).sum())}
        frag = (t.dur_min < tc["fragment_max_min"]) | (t.span_km < tc["fragment_max_km"])
        r["fragment_trips_pct"] = round(100 * frag.mean(), 1)
        r["fragment_rows_pct"] = round(100 * t.n[frag].sum() / t.n.sum(), 2)
        t = t.sort_values(["vehicle_id", "t0"])
        nxt = t.groupby("vehicle_id").route_id.shift(-1)
        tr = pd.DataFrame({"a": t.route_id.values, "b": nxt.values}).dropna()
        r["next_trip_same_route_id_pct"] = round(100 * (tr.a == tr.b).mean(), 2)
        diff = tr[tr.a != tr.b]
        top = diff.groupby("a").b.agg(lambda s: s.value_counts().index[0])
        pairs = sorted({tuple(sorted((a, b))) for a, b in top.items() if top.get(b) == a})
        r["mutual_partner_pairs"] = len(pairs)
        r["pairs_consecutive_numbers_pct"] = round(100 * np.mean([a.isdigit() and b.isdigit() and abs(int(a) - int(b)) == 1 for a, b in pairs]), 1)
        full = t[(t.dur_min >= tc["full_min_min"]) & (t.span_km >= tc["full_min_km"])]
        m = full.groupby("route_id").agg(k=("n", "size"), lat0=("lat0", "median"), lon0=("lon0", "median"),
                                         lat1=("lat1", "median"), lon1=("lon1", "median"))
        m = m[m.k >= 3]
        f = full.join(m[["lat0", "lon0", "lat1", "lon1"]], on="route_id", rsuffix="_r").dropna(subset=["lat0_r"])
        R = tc["terminal_radius_m"]
        r["full_trips_start_at_usual_end_pct"] = round(100 * (hav_m(f.lat0, f.lon0, f.lat1_r, f.lon1_r) < R).mean(), 2)
        r["full_trips_start_and_end_at_usual_terminals_pct"] = round(100 * ((hav_m(f.lat0, f.lon0, f.lat0_r, f.lon0_r) < R) & (hav_m(f.lat1, f.lon1, f.lat1_r, f.lon1_r) < R)).mean(), 1)
        opp = [hav_m(m.lat0[a], m.lon0[a], m.lat1[b], m.lon1[b]) < R and hav_m(m.lat1[a], m.lon1[a], m.lat0[b], m.lon0[b]) < R
               for a, b in pairs if a in m.index and b in m.index]
        r["pairs_opposite_terminals_pct"] = round(100 * np.mean(opp), 1) if opp else None
        if st.ok:
            info = st.route_info
            both = [(a, b) for a, b in pairs if a in info.index and b in info.index]
            same_base = [info.base_name[a] == info.base_name[b] for a, b in both]
            opp_dir = [{info.direction_token[a], info.direction_token[b]} == {"UP", "DOWN"} for a, b in both]
            r["pairs_in_static"] = len(both)
            r["pairs_same_static_route_name_pct"] = round(100 * np.mean(same_base), 1) if both else None
            r["pairs_static_up_down_pct"] = round(100 * np.mean(opp_dir), 1) if both else None
            r["pairs_same_name_and_up_down_pct"] = round(100 * np.mean(np.array(same_base) & np.array(opp_dir)), 1) if both else None
            # geometry: sampled positions against their own route's shapes
            p_route_known = p[p.route_id.isin(list(shape_pts))]
            if len(trees) == 0:
                allp = np.vstack(list(shape_pts.values()))
                trees["__all__"] = st.cKDTree(allp)
            for rid, gp in p_route_known.groupby("route_id"):
                if len(gp) > rg["sample_points_per_route"]:
                    gp = gp.iloc[rng.choice(len(gp), rg["sample_points_per_route"], replace=False)]
                if rid not in trees:
                    trees[rid] = st.cKDTree(shape_pts[rid])
                pxy = xy(gp.lat.values, gp.lon.values)
                dd = trees[rid].query(pxy)[0]
                da = trees["__all__"].query(pxy)[0]
                row = {"date": day, "route_id": rid, "n": len(gp), "median_m": float(np.median(dd)),
                       "off_route_share": float((dd > rg["off_route_m"]).mean()),
                       "any_route_median_m": float(np.median(da)),
                       "static_name": info.route_short_name.get(rid)}
                for nm in rg["near_m"]:
                    row[f"within_{nm}m_share"] = float((dd <= nm).mean())
                geo_rows.append(row)
        res[day] = r
        log(f"route investigation {day}: {r}")
    geo = pd.DataFrame(geo_rows)
    if len(geo):
        geo.to_csv(os.path.join(outdir, "route_geometry_check.csv"), index=False)
        for day, gg in geo.groupby("date"):
            w = gg.n
            res[day]["geometry_routes_checked"] = int(len(gg))
            for nm in rg["near_m"]:
                res[day][f"geometry_points_within_{nm}m_pct"] = round(100 * float((gg[f"within_{nm}m_share"] * w).sum() / w.sum()), 1)
            res[day]["geometry_route_median_distance_m"] = round(float(gg.median_m.median()), 1)
            flag = gg.off_route_share > rg["off_route_flag_share"]
            res[day]["routes_flagged_off_route"] = int(flag.sum())
            res[day]["routes_flagged_examples"] = gg[flag].sort_values("off_route_share", ascending=False).head(10)[["route_id", "static_name", "off_route_share"]].to_dict("records")
    return res


# ----------------------------------------------------------------------------- charts

def charts(daily, hourly, hists, routes_sum, outdir, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.dpi": 100})
    cdir = os.path.join(outdir, "charts")
    os.makedirs(cdir, exist_ok=True)
    colors = {"complete": "#2A6F97", "partial": "#E09F3E", "unavailable": "#BBBBBB", "anomalous": "#9E2A2B"}
    dts = pd.to_datetime(daily.date)
    labels = [d.strftime("%d %b") for d in dts]

    def daily_bar(col, ylabel, title, fname, scale=1.0):
        # Methods: one bar per IST date; colour = day status from the audit's complete-day rule; grey = no data.
        fig, ax = plt.subplots(figsize=(7.2, 2.8))
        vals = daily[col].fillna(0) / scale
        ax.bar(range(len(daily)), vals, color=[colors[s] for s in daily.status], width=0.8)
        ax.set_xticks(range(0, len(daily), 3))
        ax.set_xticklabels(labels[::3], rotation=0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        from matplotlib.patches import Patch
        unav = np.flatnonzero((daily.status == "unavailable").to_numpy())
        if len(unav):
            ax.axvspan(unav.min() - 0.5, unav.max() + 0.5, color="#E6E6E6", zorder=0)
            ax.text((unav.min() + unav.max()) / 2, ax.get_ylim()[1] * 0.5, "no data\n(feed moved)", ha="center", va="center", fontsize=8, color="#555555")
        handles = [Patch(color=colors[s], label=s) for s in ["complete", "partial", "anomalous"] if (daily.status == s).any()]
        if len(unav):
            handles.append(Patch(color="#E6E6E6", label="unavailable"))
        ax.legend(handles=handles, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12))
        fig.savefig(os.path.join(cdir, fname))
        plt.close(fig)

    # 1-3 daily records, buses, route IDs
    daily_bar("records", "GPS records (millions)", "Daily GPS records kept", "01_daily_records.png", 1e6)
    daily_bar("buses", "Distinct buses", "Distinct buses per day", "03_daily_buses.png")
    daily_bar("route_ids", "Distinct route IDs", "Distinct route IDs per day", "04_daily_route_ids.png")

    # 2 hourly record coverage heatmap
    piv = hourly.pivot(index="date", columns="hour", values="records").reindex(daily.date)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad("#E6E6E6")
    im = ax.imshow(np.ma.masked_less_equal(piv.to_numpy(float), 0) / 1000, aspect="auto", cmap=cm, interpolation="nearest")
    ax.set_yticks(range(0, len(piv), 2))
    ax.set_yticklabels([pd.Timestamp(x).strftime("%a %d %b") for x in piv.index[::2]], fontsize=7)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day (IST)")
    ax.set_title("GPS records per hour (grey = no records)")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Records in the hour (thousands)")
    fig.savefig(os.path.join(cdir, "02_hourly_record_coverage.png"))
    plt.close(fig)

    # 5 polls completed per hour vs expected (missing hours and gaps)
    exp = 3600 // cfg["poll_seconds"]
    pv = hourly.pivot(index="date", columns="hour", values="polls").reindex(daily.date).to_numpy(float) / exp * 100
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    cm2 = matplotlib.colormaps["cividis"].copy()
    cm2.set_bad("#E6E6E6")
    im = ax.imshow(np.ma.masked_less_equal(pv, 0), aspect="auto", cmap=cm2, vmin=0, vmax=100, interpolation="nearest")
    ax.set_yticks(range(0, len(piv), 2))
    ax.set_yticklabels([pd.Timestamp(x).strftime("%a %d %b") for x in piv.index[::2]], fontsize=7)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day (IST)")
    ax.set_title(f"Collector polls completed per hour, % of the expected {exp} (grey = collector not running)")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Polls completed (%)")
    fig.savefig(os.path.join(cdir, "05_polls_and_gaps.png"))
    plt.close(fig)

    # 6 reported speed distribution (old vs new feed)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, k, title in [(axs[0], "speed_old", "Old feed (OTD)"), (axs[1], "speed_new", "New feed (Transport Stack)")]:
        hgm = hists[k]
        tot = hgm.counts.sum() + hgm.over
        if tot:
            ax.bar(hgm.edges[:-1], hgm.counts / tot * 100, width=np.diff(hgm.edges), align="edge", color="#2A6F97")
        ax.set_title(title)
        ax.set_xlabel("Reported speed value (units not stated)")
    axs[0].set_ylabel("Share of records (%)")
    fig.savefig(os.path.join(cdir, "06_reported_speed_distribution.png"))
    plt.close(fig)

    # 7 implied GPS speed distribution
    hgm = hists["implied_kmh"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    tot = hgm.counts.sum() + hgm.over
    ax.bar(hgm.edges[:-1], hgm.counts / tot * 100, width=np.diff(hgm.edges), align="edge", color="#2A6F97")
    ax.axvline(cfg["implied_speed"]["suspicious_kmh"], color="#9E2A2B", lw=1, ls="--")
    ax.text(cfg["implied_speed"]["suspicious_kmh"] + 1, ax.get_ylim()[1] * 0.85, "flag threshold", color="#9E2A2B", fontsize=8)
    ax.set_xlabel(f"Speed between consecutive positions of a bus (km/h), gaps up to {cfg['implied_speed']['max_pair_gap_s']} s")
    ax.set_ylabel("Share of pairs (%)")
    ax.set_title("Speed implied by GPS movement, all days")
    fig.savefig(os.path.join(cdir, "07_implied_speed_distribution.png"))
    plt.close(fig)

    # 8 duplicate / repeat summary
    tot_rep = daily.reports_returned.sum()
    items = [("Exact duplicate rows (kept data)", daily.exact_duplicate_rows.sum() / daily.records.sum() * 100),
             ("Same bus + timestamp twice (kept data)", daily.duplicate_bus_timestamp.sum() / daily.records.sum() * 100),
             ("Repeat snapshots removed by collector", daily.dropped_repeat.sum() / tot_rep * 100),
             ("Exactly repeated coordinates (kept data)", daily.repeated_coordinates_exact.sum() / daily.records.sum() * 100)]
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    ax.barh(range(len(items)), [v for _, v in items], color="#2A6F97", height=0.55)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([k for k, _ in items])
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Share (%) of kept records, or of all reports for the collector row")
    ax.set_title("Duplicates and repeats")
    fig.savefig(os.path.join(cdir, "08_duplicate_summary.png"))
    plt.close(fig)

    # 9 stale / stationary summary
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for k, lab, c in [("age_s_old", "old feed", "#2A6F97"), ("age_s_new", "new feed", "#E09F3E")]:
        hgm = hists[k]
        tot = hgm.counts.sum() + hgm.over
        if tot:
            axs[0].step(hgm.edges[:-1], hgm.counts / tot * 100, where="post", label=lab, color=c)
    axs[0].set_xlabel("Position age when collected (s)")
    axs[0].set_ylabel("Share of records (%)")
    axs[0].set_title("Freshness of positions")
    axs[0].legend(frameon=False)
    cls = ["<2 min", "2-15 min", "15 min-2 h", "2-6 h", ">=6 h"]
    tot_ep = [daily.get(f"episodes_{k}", pd.Series(0)).sum() for k in cls]
    axs[1].bar(range(len(cls)), np.array(tot_ep) / 1000, color="#2A6F97")
    axs[1].set_xticks(range(len(cls)))
    axs[1].set_xticklabels(cls, fontsize=7)
    axs[1].set_ylabel("Episodes (thousands)")
    axs[1].set_title("Stationary episodes by length")
    axs[1].set_xlabel("Stops under ~5 min are mostly not visible (collector heartbeat)", fontsize=7)
    fig.savefig(os.path.join(cdir, "09_stale_and_stationary.png"))
    plt.close(fig)

    # 10 GPS jump summary
    jb, pb = hists["jumps_by_gap"], hists["pairs_by_gap"]
    keys = sorted(pb, key=lambda k: float(k.strip("(]").split(",")[0]))
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    share = [100 * jb.get(k, 0) / pb[k] if pb[k] else 0 for k in keys]
    ax.bar(range(len(keys)), share, color="#9E2A2B")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace("(", "").replace("]", "") + " s" for k in keys])
    for i, v in enumerate(share):
        ax.text(i, v, f"{v:.3f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Time between the two positions")
    ax.set_ylabel("Pairs over the flag speed (%)")
    ax.set_title(f"Implied speeds above {cfg['implied_speed']['suspicious_kmh']} km/h, by time gap (all days)")
    fig.savefig(os.path.join(cdir, "10_gps_jump_summary.png"))
    plt.close(fig)

    # 11 route ID frequency
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    axs[0].hist(routes_sum.records_per_day_median.clip(lower=1), bins=np.logspace(0, 5, 41), color="#2A6F97")
    axs[0].set_xscale("log")
    axs[0].set_xticks([1, 10, 100, 1000, 10000, 100000])
    axs[0].set_xticklabels(["1", "10", "100", "1k", "10k", "100k"])
    axs[0].set_xlabel("Records per day for the route ID (median over complete days)")
    axs[0].set_ylabel("Route IDs")
    axs[0].set_title("Records per route ID")
    axs[1].hist(routes_sum.days_seen, bins=range(1, int(routes_sum.days_seen.max()) + 2), color="#2A6F97")
    axs[1].set_xlabel("Days the route ID appeared")
    axs[1].set_title("Route ID stability")
    fig.savefig(os.path.join(cdir, "11_route_id_frequency.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gtfs-dir")
    ap.add_argument("--start", default="2026-11-14")
    ap.add_argument("--end")
    ap.add_argument("--config", default=os.path.join(HERE, "audit_config.json"))
    ap.add_argument("--skip-routes", action="store_true", help="skip the detailed route-ID investigation")
    ap.add_argument("--charts-only", action="store_true", help="redraw the charts from the tables already in --out")
    a = ap.parse_args()

    t0 = time.time()
    started = datetime.now(timezone.utc)
    if a.charts_only:
        cfg = json.load(open(a.config))
        daily = pd.read_csv(os.path.join(a.out, "daily_coverage_and_quality.csv"))
        hourly = pd.read_csv(os.path.join(a.out, "hourly_coverage.csv"))
        f = json.load(open(os.path.join(a.out, "findings.json")))
        hists = {}
        for k, v in f["histograms"].items():
            hgm = Hist(v["edges"])
            hgm.counts, hgm.over, hgm.under = np.array(v["counts"]), v["overflow"], v["underflow"]
            hists[k] = hgm
        hists["jumps_by_gap"], hists["pairs_by_gap"] = f["jumps_by_gap"], f["pairs_by_gap"]
        routes_sum = pd.read_csv(os.path.join(a.out, "route_id_summary.csv"), dtype={"route_id": str})
        charts(daily, hourly, hists, routes_sum, a.out, cfg)
        log("charts redrawn")
        return
    if not os.path.isdir(a.raw_dir):
        sys.exit(f"raw folder not found: {a.raw_dir}")
    if os.path.abspath(a.out).startswith(os.path.abspath(a.raw_dir)):
        sys.exit("output folder must not be inside the raw-data folder")
    cfg = json.load(open(a.config))
    cfg_hash = hashlib.sha256(open(a.config, "rb").read()).hexdigest()[:12]
    avail = sorted(f[10:20] for f in os.listdir(a.raw_dir) if f.startswith("positions_") and f.endswith(".parquet"))
    if not avail:
        sys.exit("no positions_<date>.parquet files found")
    end = a.end or avail[-1]
    os.makedirs(a.out, exist_ok=True)
    st = Static(a.gtfs_dir, cfg)

    hists = {k: Hist(e) for k, e in {
        "interval_s": np.arange(0, 610, 10), "age_s_old": np.arange(0, 610, 10), "age_s_new": np.arange(0, 610, 10),
        "implied_kmh": np.arange(0, 155, 5), "stationary_min": [0, 2, 5, 15, 30, 60, 120, 360, 720, 1440],
        "speed_old": np.arange(0, 41, 1), "speed_new": np.arange(0, 41, 1)}.items()}
    hists["jumps_by_gap"] = defaultdict(int)
    hists["speed_bins"] = {}
    rows, hrs, route_rows = [], [], []
    for day in date_range(a.start, end):
        t1 = time.time()
        try:
            r, h = audit_day(day, a.raw_dir, cfg, st, hists, route_rows)
        except Exception as exc:  # keep going; the failure is recorded in the table
            log(f"{day}: FAILED {type(exc).__name__}: {exc}")
            r, h = {"date": day, "status": "error", "error": f"{type(exc).__name__}: {exc}"}, None
        rows.append(r)
        if h is not None:
            hrs.append(h)
        log(f"{day}: {r.get('records', 0):>9} records  {time.time() - t1:5.1f} s")

    daily = pd.DataFrame(rows)
    if not hrs:
        sys.exit("every day failed; see the messages above")
    hourly = pd.concat(hrs, ignore_index=True)
    cd = cfg["complete_day"]

    def status(r):
        if r.get("status") in ("unavailable", "error"):
            return r["status"]
        ok = (r.get("poll_coverage_pct", 0) >= cd["min_poll_coverage_pct"] and
              r.get("hours_with_records", 0) >= cd["min_hours_with_records"] and
              r.get("longest_empty_stretch_min", 1e9) <= cd["max_empty_stretch_min"])
        return "complete" if ok else "partial"

    daily["status"] = daily.apply(status, axis=1)
    comp = daily[daily.status == "complete"]
    k = cfg["anomaly_mad_multiplier"]
    daily["anomaly_note"] = ""
    for col in ["records", "buses", "route_ids"]:
        med = comp[col].median()
        mad = (comp[col] - med).abs().median() * 1.4826
        if mad > 0:
            bad = (daily.status == "complete") & ((daily[col] - med).abs() > k * mad)
            daily.loc[bad, "anomaly_note"] += f"{col} far from typical; "
    # Sundays carry less service, so an anomaly is only declared if it is not explained by the weekday pattern.
    sunday = pd.to_datetime(daily.date).dt.dayofweek == 6
    daily.loc[(daily.anomaly_note != "") & ~sunday, "status"] = "anomalous"
    daily.loc[(daily.anomaly_note != "") & sunday, "anomaly_note"] += "(Sunday: lower service expected)"

    daily.to_csv(os.path.join(a.out, "daily_coverage_and_quality.csv"), index=False)
    hourly.to_csv(os.path.join(a.out, "hourly_coverage.csv"), index=False)

    rt = pd.concat(route_rows, ignore_index=True)
    rt.to_csv(os.path.join(a.out, "route_id_daily.csv.gz"), index=False)
    full_days = set(comp.date)
    rtf = rt[rt.date.isin(full_days)]
    routes_sum = rtf.groupby("route_id").agg(days_seen=("date", "nunique"), records_per_day_median=("records", "median"),
                                             buses_per_day_median=("buses", "median"),
                                             lat_span_km=("lat_max", lambda s: np.nan), first_seen=("date", "min"),
                                             last_seen=("date", "max"))
    ext = rtf.groupby("route_id").agg(lat_min=("lat_min", "min"), lat_max=("lat_max", "max"),
                                      lon_min=("lon_min", "min"), lon_max=("lon_max", "max"))
    routes_sum["extent_km"] = (hav_m(ext.lat_min, ext.lon_min, ext.lat_max, ext.lon_max) / 1000).round(1)
    routes_sum = routes_sum.drop(columns="lat_span_km")
    if st.ok:
        routes_sum = routes_sum.join(st.route_info[["agency_id", "route_short_name", "route_desc", "direction_token", "is_stl"]], how="left")
        routes_sum["in_static"] = routes_sum.route_short_name.notna()
    routes_sum.to_csv(os.path.join(a.out, "route_id_summary.csv"))
    sets = {d: set(g.route_id) for d, g in rt.groupby("date")}
    ds = sorted(sets)
    jac = [{"from": x, "to": y, "jaccard": round(len(sets[x] & sets[y]) / len(sets[x] | sets[y]), 3)} for x, y in zip(ds[:-1], ds[1:])]

    route_res = {}
    if not a.skip_routes:
        route_res = route_investigation(a.raw_dir, cfg, st, a.out)

    charts(daily, hourly, hists, routes_sum, a.out, cfg)

    findings = {
        "date_range": [a.start, end], "dates_available": avail,
        "status_counts": daily.status.value_counts().to_dict(),
        "complete_days": comp.date.tolist(),
        "partial_days": daily.date[daily.status == "partial"].tolist(),
        "unavailable_days": daily.date[daily.status == "unavailable"].tolist(),
        "anomalous_days": daily.date[daily.status == "anomalous"].tolist(),
        "records_total": int(daily.records.fillna(0).sum()),
        "reports_returned_total": int(daily.reports_returned.fillna(0).sum()),
        "route_id_jaccard_consecutive_days": jac,
        "route_ids_total_seen": int(rt.route_id.nunique()),
        "route_investigation": route_res,
        "histograms": {k: v.to_dict() for k, v in hists.items() if isinstance(v, Hist)},
        "jumps_by_gap": dict(hists["jumps_by_gap"]), "pairs_by_gap": dict(hists["pairs_by_gap"]),
        "speed_bins": hists["speed_bins"],
    }
    json.dump(findings, open(os.path.join(a.out, "findings.json"), "w"), indent=1, default=str)
    run = {"started_utc": started.isoformat(timespec="seconds"), "duration_s": round(time.time() - t0, 1),
           "input_raw_dir": os.path.abspath(a.raw_dir), "input_dates": [a.start, end],
           "gtfs_dir": a.gtfs_dir, "config": a.config, "config_sha256_12": cfg_hash,
           "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
           "command": " ".join(sys.argv)}
    json.dump(run, open(os.path.join(a.out, "run_info.json"), "w"), indent=1)
    log(f"done in {run['duration_s']} s; outputs in {a.out}")


if __name__ == "__main__":
    main()
