"""BusWise Phase 1.3A: GPS-based route reconstruction and stop-sequence validation.

route_id -> ordered GPS route path -> ordered official stops (GTFS v32 order, Phase 1.2F working coordinates).

Stages (each checkpointed in --work):
  segment      per day: sort by vehicle and time, cut into runs (vehicle + route_id + trip_id, no gap > 600 s,
               no implied speed > 80 km/h, no day boundary), compute movement heading from coordinates;
               write points into route buckets
  reconstruct  per bucket and route: reference line (longest GTFS shape, or longest GPS run for live-only routes),
               heading-aware projection of every point, 25 m bins -> observed GPS path and reconciled working path,
               run classification (full / partial trip, reverse, off-path), stop placement in scheduled order,
               route metrics
  assemble     reconciliation table, GeoJSON, stop sequences, metrics, exceptions, confidence categories
Nothing derives arrival times. Sources are read only.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stops"))
from discover_stops import to_xy, to_latlon, heading, angdiff, log  # noqa: E402

IST = 19800


# ----------------------------------------------------------------------------- geometry helpers

def densify(xy, step):
    xy = np.asarray(xy, float)
    keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-6]
    xy = xy[keep]
    if len(xy) < 2:
        return xy
    seg = np.diff(xy, axis=0)
    n = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / step).astype(int))
    k = np.repeat(np.arange(len(seg)), n)
    f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    return np.vstack([xy[k] + seg[k] * f[:, None], xy[-1:]])


class Ref:
    """A densified reference polyline with measures, segment bearings and a KD-tree."""

    def __init__(self, xy, step, source):
        self.xy = densify(xy, step)
        d = np.hypot(*np.diff(self.xy, axis=0).T)
        self.cum = np.r_[0, np.cumsum(d)]
        b = heading(*np.diff(self.xy, axis=0).T)
        self.bear = np.r_[b, b[-1:]] if len(b) else np.array([np.nan])
        self.L = float(self.cum[-1])
        self.tree = cKDTree(self.xy)
        self.source = source

    def point_at(self, m):
        m = np.clip(m, 0, self.L)
        return np.interp(m, self.cum, self.xy[:, 0]), np.interp(m, self.cum, self.xy[:, 1])


def project(ref, x, y, hd, cfg):
    """Heading-aware projection. Returns measure m, lateral distance d (inf if none) for each point."""
    P = cfg["projection"]
    k = min(P["k_candidates"], len(ref.xy))
    dist, idx = ref.tree.query(np.column_stack([x, y]), k=k, distance_upper_bound=P["max_lateral_m"], workers=2)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    ok = np.isfinite(dist)
    idxc = np.where(ok, idx, 0)
    bd = angdiff(ref.bear[idxc], hd[:, None])
    good = ok & ((bd <= P["heading_tolerance_deg"]) | np.isnan(hd)[:, None])
    dd = np.where(good, dist, np.inf)
    j = np.argmin(dd, axis=1)
    best = dd[np.arange(len(j)), j]
    m = np.where(np.isfinite(best), ref.cum[idxc[np.arange(len(j)), j]], np.nan)
    return m, best


# ----------------------------------------------------------------------------- stage: segmentation

def segment_runs(d, cfg):
    """d: one day of positions for all vehicles. Adds run (local int), break_reason, x, y, hd (movement heading)."""
    S = cfg["segmentation"]
    d = d.sort_values(["vehicle_id", "ts"], kind="stable").drop_duplicates(["vehicle_id", "ts"]).reset_index(drop=True)
    x, y = to_xy(d.lat.to_numpy(), d.lon.to_numpy())
    d["x"], d["y"] = x, y
    v = d.vehicle_id.to_numpy()
    same_v = np.r_[False, v[1:] == v[:-1]]
    dt = np.r_[np.inf, np.diff(d.ts.to_numpy())].astype(float)
    step = np.r_[0, np.hypot(np.diff(x), np.diff(y))]
    kmh = np.where(dt > 0, step / np.maximum(dt, 1) * 3.6, np.inf)
    r = d.route_id.to_numpy()
    t = d.trip_id.to_numpy()
    reason = np.full(len(d), "", dtype=object)
    reason[~same_v] = "new_vehicle"
    cond = [(same_v & (r != np.r_[r[:1], r[:-1]])) if S["break_on_route_change"] else np.zeros(len(d), bool),
            (same_v & (t != np.r_[t[:1], t[:-1]])) if S["break_on_trip_change"] else np.zeros(len(d), bool),
            same_v & (dt > S["max_gap_s"]),
            same_v & (kmh > S["max_jump_kmh"])]
    names = ["route_change", "trip_change", "gap", "jump"]
    for c, n in zip(cond[::-1], names[::-1]):      # first listed reason wins
        reason[c] = n
    brk = reason != ""
    d["run"] = np.cumsum(brk) - 1
    d["break_reason"] = reason
    # heading from movement: to the next point if it moved enough, else from the previous point
    run = d.run.to_numpy()
    same_next = np.r_[run[1:] == run[:-1], False]
    dxn, dyn = np.r_[np.diff(x), 0], np.r_[np.diff(y), 0]
    mv_n = same_next & (np.hypot(dxn, dyn) >= S["min_move_for_heading_m"])
    same_prev = np.r_[False, run[1:] == run[:-1]]
    dxp, dyp = np.r_[0, np.diff(x)], np.r_[0, np.diff(y)]
    mv_p = same_prev & (np.hypot(dxp, dyp) >= S["min_move_for_heading_m"])
    hd = np.full(len(d), np.nan)
    hd[mv_p] = heading(dxp[mv_p], dyp[mv_p])
    hd[mv_n] = heading(dxn[mv_n], dyn[mv_n])
    d["hd"] = hd.astype("float32")
    return d


def bucket_of(route_id, nb):
    return zlib.crc32(str(route_id).encode()) % nb


def stage_segment(raw, work, cfg):
    files = sorted(glob.glob(os.path.join(raw, "positions_*.parquet")))
    nb = cfg["buckets"]
    out = os.path.join(work, "segments")
    os.makedirs(out, exist_ok=True)
    for di, f in enumerate(files):
        day = re.search(r"(\d{4}-\d{2}-\d{2})", f).group(1)
        done = os.path.join(out, f"runs_{day}.parquet")
        if os.path.exists(done):
            continue
        t0 = time.time()
        d = pd.read_parquet(f, columns=["vehicle_id", "route_id", "trip_id", "lat", "lon", "ts"])
        d = segment_runs(d, cfg)
        d["run"] = d.run.astype("int64") + di * 10_000_000
        d["day"] = np.int8(di)
        d["bucket"] = d.route_id.map(lambda r: bucket_of(r, nb)).astype("int8")
        for b, g in d.groupby("bucket"):
            g[["route_id", "trip_id", "vehicle_id", "run", "ts", "x", "y", "hd", "day"]].to_parquet(
                os.path.join(out, f"b{b:02d}_{day}.parquet"), index=False)
        runs = d.groupby("run").agg(day=("day", "first"), vehicle_id=("vehicle_id", "first"), route_id=("route_id", "first"),
                                    trip_id=("trip_id", "first"), n=("ts", "size"), t0=("ts", "min"), t1=("ts", "max"),
                                    start_reason=("break_reason", "first")).reset_index()
        runs["date"] = day
        runs.to_parquet(done, index=False)
        log(f"segment {day}: {len(d):,} points, {len(runs):,} runs ({time.time() - t0:.0f} s)")
        del d


# ----------------------------------------------------------------------------- stage: reconstruction

def bin_path(ref, m, x, y, veh, cfg):
    P = cfg["path"]
    nb = int(np.ceil(ref.L / P["bin_m"])) or 1
    ok = np.isfinite(m)
    b = np.minimum((m[ok] // P["bin_m"]).astype(int), nb - 1)
    g = pd.DataFrame({"b": b, "x": x[ok], "y": y[ok], "v": veh[ok]}).groupby("b")
    agg = pd.DataFrame({"n": g.size(), "buses": g.v.nunique(), "mx": g.x.median(), "my": g.y.median()})
    bins = pd.DataFrame({"bin": np.arange(nb)})
    bins = bins.join(agg, on="bin")
    bins["n"] = bins.n.fillna(0).astype(int)
    bins["buses"] = bins.buses.fillna(0).astype(int)
    bins["supported"] = (bins.n >= P["min_points_per_bin"]) & (bins.buses >= P["min_buses_per_bin"])
    rx, ry = ref.point_at((bins.bin.to_numpy() + 0.5) * P["bin_m"])
    bins["ref_x"], bins["ref_y"] = rx, ry
    bins["work_x"] = np.where(bins.supported, bins.mx, rx)
    bins["work_y"] = np.where(bins.supported, bins.my, ry)
    bins["work_source"] = np.where(bins.supported, "gps_median", "reference_fill")
    dev = np.full(nb, np.nan)
    s = bins.supported.to_numpy()
    if s.any():
        dev[s] = ref.tree.query(np.column_stack([bins.mx[s], bins.my[s]]))[0]
    bins["dev_from_reference_m"] = dev
    return bins


def classify_runs(rp, L, cfg):
    """rp: points of one route with run, ts, m (nan if not projected). Returns one row per run."""
    Rc = cfg["runs"]
    rp = rp.sort_values(["run", "ts"], kind="stable")
    run = rp.run.to_numpy()
    m = rp.m.to_numpy()
    mf = rp.m_free.to_numpy() if "m_free" in rp else np.full(len(rp), np.nan)
    out = []
    starts = np.r_[0, np.flatnonzero(run[1:] != run[:-1]) + 1, len(run)]
    for a, b in zip(starts[:-1], starts[1:]):
        mm = m[a:b]
        pm = mm[np.isfinite(mm)]
        n, npj = b - a, len(pm)
        span = round((pm.max() - pm.min()) / L, 4) if npj >= 2 and L > 0 else 0.0    # classify on the stored value
        dm = np.diff(pm)
        dm = dm[np.abs(dm) > Rc["min_step_m"]]
        fwd = float((dm > 0).mean()) if len(dm) else np.nan
        if n >= Rc["min_points"] and npj / n < Rc["off_path_run_max_projected_frac"]:
            # not on the route in its direction: is it on the same road the other way (heading-free projection)?
            pf = mf[a:b]
            pf = pf[np.isfinite(pf)]
            dmf = np.diff(pf)
            dmf = dmf[np.abs(dmf) > Rc["min_step_m"]]
            ffr = float((dmf > 0).mean()) if len(dmf) else np.nan
            spf = (pf.max() - pf.min()) / L if len(pf) >= 2 and L > 0 else 0.0
            if len(pf) / n >= Rc["off_path_run_max_projected_frac"] and spf >= Rc["trip_min_span_frac"] and ffr <= Rc["reverse_max_frac"]:
                cls = "reverse_direction"
            else:
                cls = "off_path"
        elif npj >= Rc["min_points"] and span >= Rc["trip_min_span_frac"] and fwd >= Rc["forward_min_frac"]:
            cls = "full_trip" if span >= Rc["full_trip_min_span_frac"] else "partial_trip"
        elif npj >= Rc["min_points"] and span >= Rc["trip_min_span_frac"] and fwd <= Rc["reverse_max_frac"]:
            cls = "reverse_direction"
        elif npj >= Rc["min_points"] and span >= Rc["trip_min_span_frac"]:
            cls = "mixed_direction"
        else:
            cls = "short_or_stationary"
        out.append((run[a], n, npj, span, fwd, float(pm.min()) if npj else np.nan, float(pm.max()) if npj else np.nan, cls))
    return pd.DataFrame(out, columns=["run", "n_points", "n_projected", "span_frac", "forward_frac", "m_min", "m_max", "run_class"])


def place_stops(ref, sx, sy, sheads, cfg):
    """Place stops on the reference in scheduled order by global alignment.

    Each stop gets one candidate per pass of the reference within off_route_m (a loop or a road used twice gives
    two passes). A dynamic programme picks the chain of candidates whose measures never go backwards by more than
    back_tolerance_m and that places the most stops, then prefers candidates whose segment direction matches the
    stop's timetable direction, then the smallest total distance. Stops left out of the chain are order conflicts;
    stops with no candidate are off-route. One awkward stop therefore costs one flag instead of a cascade.
    Returns (measure, offset to reference, status, heading flag) per stop.
    """
    St = cfg["stops"]
    step = float(np.median(np.diff(ref.cum))) if len(ref.cum) > 1 else 5.0
    cands = []
    for x, y, hs in zip(sx, sy, sheads):
        v = np.array(ref.tree.query_ball_point([x, y], St["off_route_m"]), dtype=int)
        cs = []
        if len(v):
            v = v[np.argsort(ref.cum[v])]
            cut = np.flatnonzero(np.diff(ref.cum[v]) > 2.5 * step)
            for part in np.split(v, cut + 1):
                d = np.hypot(ref.xy[part, 0] - x, ref.xy[part, 1] - y)
                k = part[np.argmin(d)]
                hok = (not hs) or min(angdiff(ref.bear[k], h) for h in hs) <= St["heading_tolerance_deg"]
                cs.append((float(ref.cum[k]), float(d.min()), bool(hok), int(k)))
        cands.append(cs)
    flat = [(i, c) for i, cs in enumerate(cands) for c in cs]
    W1, W2 = 1e8, 1e5
    if flat:
        fm = np.array([c[0] for _, c in flat])
        fs = np.zeros(len(flat))
        back = np.full(len(flat), -1)
        fi = np.array([i for i, _ in flat])
        for t, (i, c) in enumerate(flat):
            own = W1 + (W2 if c[2] else 0) - min(c[1], 9e4)
            ok = (fi < i) & (fm <= c[0] + St["back_tolerance_m"])
            ok[t:] = False
            if ok.any():
                j = int(np.flatnonzero(ok)[np.argmax(fs[ok])])
                fs[t], back[t] = fs[j] + own, j
            else:
                fs[t] = own
        chain = {}
        t = int(np.argmax(fs))
        while t >= 0:
            chain[flat[t][0]] = flat[t][1]
            t = back[t]
    else:
        chain = {}
    res = []
    for i, (x, y, hs) in enumerate(zip(sx, sy, sheads)):
        if i in chain:
            m, d, hok, k = chain[i]
            res.append((m, d, "in_order", "heading_match" if (hok and hs) else ("no_timetable_heading" if not hs else "heading_mismatch")))
        elif cands[i]:
            m, d, hok, k = min(cands[i], key=lambda c: c[1])
            res.append((m, d, "order_conflict", "heading_match" if (hok and hs) else ("no_timetable_heading" if not hs else "heading_mismatch")))
        else:
            k = int(ref.tree.query([x, y])[1])
            res.append((float(ref.cum[k]), float(np.hypot(ref.xy[k, 0] - x, ref.xy[k, 1] - y)), "off_route", "no_timetable_heading" if not hs else "not_checked"))
    return res


def representative_run(g, cfg):
    """Reference for a live-only route: among its longest runs, the one along which most of the route's GPS points lie
    (a medoid-like choice), so that one unusual long run (deadhead, diversion) does not become the reference."""
    U = cfg["unmatched_reference"]
    g = g.sort_values(["run", "ts"])
    seg = np.hypot(np.diff(g.x.to_numpy()), np.diff(g.y.to_numpy()))
    same = g.run.to_numpy()[1:] == g.run.to_numpy()[:-1]
    length = pd.Series(np.where(same, seg, 0.0)).groupby(g.run.to_numpy()[1:]).sum()
    npts = g.groupby("run").size()
    cand = length[npts.reindex(length.index).fillna(0) >= U["min_reference_points"]].sort_values(ascending=False, kind="stable").head(U["candidate_runs"])
    if not len(cand):
        return int(length.idxmax()) if len(length) else int(g.run.iloc[0])
    smp = g.sample(min(U["sample_points"], len(g)), random_state=0)
    sxy = np.column_stack([smp.x, smp.y])
    best, score = None, -1
    for r in cand.index:
        q = g[g.run == r]
        t = cKDTree(densify(q[["x", "y"]].to_numpy(), 10))
        sc = int((t.query(sxy, distance_upper_bound=U["near_m"])[0] < np.inf).sum())
        if sc > score:
            best, score = r, sc
    return int(best)


def route_confidence(r, cfg):
    C = cfg["confidence"]
    def meets(level):
        t = C[level]
        for k, key in [("days", "days"), ("buses", "buses"), ("trips", "trips"), ("coverage", "path_coverage"), ("direction", "direction_consistency"),
                       ("stop_order", "stop_order_consistency"), ("stops_on_path", "stops_on_path_share")]:
            if k in t and not (pd.notna(r.get(key)) and r[key] >= t[k]):
                return False
        if "shape_dev_median_m" in t and not (pd.notna(r.get("shape_dev_median_m")) and r["shape_dev_median_m"] <= t["shape_dev_median_m"]):
            return False
        return True
    order = ["high", "medium", "low"]
    if not r.get("has_static", True):
        order = order[order.index(C["live_only_cap"]):]
    for lvl in order:
        if lvl == "low":
            if r.get("trips", 0) >= C["low"]["trips"] and pd.notna(r.get("path_coverage")) and r["path_coverage"] >= C["low"]["coverage"]:
                return "low"
        elif meets(lvl):
            return lvl
    return "insufficient_evidence"


def load_static(gtfs, inv):
    routes = pd.read_csv(os.path.join(gtfs, "routes.txt"), dtype=str)
    trips = pd.read_csv(os.path.join(gtfs, "trips.txt"), dtype=str)
    trips["kind"] = trips.trip_id.str.extract(r"_(FULL|SHORT)_")[0]
    st = pd.read_csv(os.path.join(gtfs, "stop_times.txt"), dtype=str, usecols=["trip_id", "stop_id", "stop_sequence"])
    st["seq"] = st.stop_sequence.astype(int)
    st = st.sort_values(["trip_id", "seq"])
    sig = st.groupby("trip_id").agg(stops=("stop_id", list), seqs=("seq", list))
    trips = trips.join(sig, on="trip_id")
    trips["sig"] = trips.stops.map(" ".join)
    pats = (trips.groupby(["route_id", "shape_id", "sig"])
            .agg(n_trips=("trip_id", "size"), kinds=("kind", lambda s: "/".join(sorted(set(s.dropna())))), stops=("stops", "first"), seqs=("seqs", "first"))
            .reset_index())
    sh = pd.read_csv(os.path.join(gtfs, "shapes.txt"), dtype={"shape_id": str}).sort_values(["shape_id", "shape_pt_sequence"])
    shapes = {k: np.column_stack(to_xy(g.shape_pt_lat.to_numpy(), g.shape_pt_lon.to_numpy())) for k, g in sh.groupby("shape_id")}
    return routes, trips, pats, shapes


def stage_reconstruct(work, cfg, gtfs, inv, stopping, buckets=None):
    routes, trips, pats, shapes = load_static(gtfs, inv)
    route_shapes = trips.groupby("route_id").shape_id.agg(lambda s: sorted(set(s))).to_dict()
    I = inv.set_index("gtfs_stop_id")
    sx_all, sy_all = to_xy(I.working_lat.to_numpy(), I.working_lon.to_numpy())
    SX, SY = dict(zip(I.index, sx_all)), dict(zip(I.index, sy_all))
    SH = {k: [float(v) for v in str(h).split(";") if v not in ("", "nan")] for k, h in I.served_headings.items()}
    out = os.path.join(work, "buckets")
    os.makedirs(out, exist_ok=True)
    nb = cfg["buckets"]
    P = cfg["path"]
    for b in (buckets if buckets is not None else range(nb)):
        done = os.path.join(out, f"metrics_b{b:02d}.parquet")
        if os.path.exists(done):
            continue
        t0 = time.time()
        files = sorted(glob.glob(os.path.join(work, "segments", f"b{b:02d}_*.parquet")))
        pts = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame(
            columns=["route_id", "trip_id", "vehicle_id", "run", "ts", "x", "y", "hd", "day"])
        live_ids = set(pts.route_id.unique())
        gidx = pts.groupby("route_id").indices
        static_ids = {r for r in routes.route_id if bucket_of(r, nb) == b}
        metrics, allbins, allruns, seqrows = [], [], [], []
        for rid in sorted(live_ids | static_ids, key=lambda s: (len(s), s)):
            g = pts.iloc[gidx[rid]] if rid in gidx else pts.iloc[0:0]
            has_static = rid in route_shapes
            # reference line
            if has_static:
                shp = max(route_shapes[rid], key=lambda k: np.hypot(*np.diff(shapes[k], axis=0).T).sum())
                ref = Ref(shapes[shp], cfg["projection"]["densify_m"], f"gtfs_shape:{shp}")
            else:
                if len(g) == 0:
                    continue
                best = representative_run(g, cfg)
                q = g[g.run == best].sort_values("ts")
                if len(q) < cfg["unmatched_reference"]["min_reference_points"]:
                    metrics.append({"route_id": rid, "has_static": False, "n_points": len(g), "buses": g.vehicle_id.nunique(), "days": g.day.nunique(),
                                    "reference": "none (no GPS run long enough)", "trips": 0})
                    continue
                ref = Ref(q[["x", "y"]].to_numpy(), cfg["projection"]["densify_m"], f"gps_run:{best}")
            r = {"route_id": rid, "has_static": has_static, "reference": ref.source, "reference_length_m": round(ref.L, 1)}
            if len(g):
                m, lat = project(ref, g.x.to_numpy(), g.y.to_numpy(), g.hd.to_numpy().astype(float), cfg)
                bins = bin_path(ref, m, g.x.to_numpy(), g.y.to_numpy(), g.vehicle_id.to_numpy(), cfg)
                dfree, ifree = ref.tree.query(np.column_stack([g.x, g.y]), distance_upper_bound=cfg["projection"]["max_lateral_m"], workers=2)
                m_free = np.where(np.isfinite(dfree), ref.cum[np.minimum(ifree, len(ref.cum) - 1)], np.nan)
                rp = pd.DataFrame({"run": g.run.to_numpy(), "ts": g.ts.to_numpy(), "m": m, "m_free": m_free})
                runs = classify_runs(rp, ref.L, cfg)
                runs["route_id"] = rid
                rc = runs.run_class.value_counts()
                eligible = runs[(runs.n_projected >= cfg["runs"]["min_points"]) & (runs.span_frac >= cfg["runs"]["trip_min_span_frac"])]
                trips_n = int(rc.get("full_trip", 0) + rc.get("partial_trip", 0))
                own = np.vstack([densify(shapes[k], 5) for k in route_shapes.get(rid, [])]) if has_static else None
                near = (cKDTree(own).query(np.column_stack([g.x, g.y]), distance_upper_bound=cfg["route_match"]["near_m"], workers=2)[0] < np.inf).mean() if has_static else np.nan
                r.update({"n_points": len(g), "buses": g.vehicle_id.nunique(), "days": g.day.nunique(), "runs": len(runs),
                          "trips": trips_n, "full_trips": int(rc.get("full_trip", 0)), "partial_trips": int(rc.get("partial_trip", 0)),
                          "reverse_runs": int(rc.get("reverse_direction", 0)), "mixed_runs": int(rc.get("mixed_direction", 0)),
                          "off_path_runs": int(rc.get("off_path", 0)), "short_runs": int(rc.get("short_or_stationary", 0)),
                          "projected_share": float(np.isfinite(m).mean()), "off_reference_points": int((~np.isfinite(m)).sum()),
                          "direction_consistency": trips_n / len(eligible) if len(eligible) else np.nan,
                          "path_coverage": float(bins.supported.mean()), "supported_bins": int(bins.supported.sum()), "bins": len(bins),
                          "shape_dev_median_m": float(np.nanmedian(bins.dev_from_reference_m)) if has_static and bins.supported.any() else np.nan,
                          "shape_dev_p90_m": float(np.nanpercentile(bins.dev_from_reference_m, 90)) if has_static and bins.supported.any() else np.nan,
                          "share_within_50m_of_own_shapes": near, "live_trip_ids": g.trip_id.nunique()})
                bins["route_id"] = rid
                allbins.append(bins)
                allruns.append(runs)
            else:
                bins = None
                r.update({"n_points": 0, "buses": 0, "days": 0, "runs": 0, "trips": 0, "path_coverage": 0.0})
            # stop sequences for every static pattern of the route
            if has_static:
                pr = pats[pats.route_id == rid]
                pstats = []
                for p in pr.itertuples():
                    pid = f"{rid}|{p.shape_id}" + (f"|{zlib.crc32(p.sig.encode()):08x}" if (pr.shape_id == p.shape_id).sum() > 1 else "")
                    stops = p.stops
                    place = place_stops(ref, [SX[s] for s in stops], [SY[s] for s in stops], [SH.get(s, []) for s in stops], cfg)
                    rank = pd.Series([pl[0] for pl in place]).rank(method="first").astype(int).to_numpy()
                    occ = pd.Series(stops).groupby(pd.Series(stops)).cumcount().to_numpy() + 1
                    for i, (s, seq, pl) in enumerate(zip(stops, p.seqs, place)):
                        mm, off_ref, status, hflag = pl
                        row = {"route_id": rid, "pattern_id": pid, "shape_id": p.shape_id, "pattern_trip_kinds": p.kinds, "pattern_n_trips": p.n_trips,
                               "stop_sequence": seq, "scheduled_order": i + 1, "gtfs_stop_id": s, "visit_occurrence": int(occ[i]),
                               "is_terminal": i == 0 or i == len(stops) - 1, "measure_on_reference_m": round(mm, 1), "offset_to_reference_m": round(off_ref, 1),
                               "observed_order_rank": int(rank[i]), "route_order_status": status, "heading_check": hflag}
                        if bins is not None:
                            bi = int(min(mm // P["bin_m"], len(bins) - 1))
                            w = bins.iloc[max(0, bi - cfg["stops"]["passage_window_bins"]): bi + cfg["stops"]["passage_window_bins"] + 1]
                            sup = w[w.supported]
                            ow = float(np.min(np.hypot(sup.mx - SX[s], sup.my - SY[s]))) if len(sup) else np.nan
                            row.update({"offset_to_observed_path_m": round(ow, 1) if np.isfinite(ow) else np.nan,
                                        "gps_points_near": int(w.n.sum()), "gps_buses_near_max": int(w.buses.max())})
                            passage = len(sup) > 0 and ow <= cfg["stops"]["off_route_m"]
                            ev = stopping.get((rid, s), 0)
                            row["stopping_events"] = int(ev)
                            if passage:
                                support = "gps_passage_and_stopping" if ev >= cfg["stops"]["stopping_evidence_min_events"] else "gps_passage_only"
                            elif len(sup):
                                support = "off_observed_path"
                            else:
                                support = "no_gps_passage"
                        else:
                            row.update({"offset_to_observed_path_m": np.nan, "gps_points_near": 0, "gps_buses_near_max": 0, "stopping_events": 0})
                            support = "route_not_observed"
                        row["stop_support_status"] = support
                        seqrows.append(row)
                    ps = pd.DataFrame(seqrows[-len(stops):])
                    pstats.append((p.n_trips, ps))
                allp = pd.concat([x[1] for x in pstats])
                prim = max(pstats, key=lambda z: z[0])[1]
                r.update({"static_patterns": len(pstats), "scheduled_stops_primary": len(prim), "scheduled_stop_rows_all": len(allp),
                          "stop_order_consistency": float((allp.route_order_status == "in_order").mean()),
                          "stops_on_path_share": float((allp.stop_support_status.isin(["gps_passage_and_stopping", "gps_passage_only"])).mean()),
                          "stops_with_gps_passage": int(allp.stop_support_status.isin(["gps_passage_and_stopping", "gps_passage_only"]).sum()),
                          "stops_with_stopping_evidence": int((allp.stop_support_status == "gps_passage_and_stopping").sum()),
                          "stops_without_gps_support": int((~allp.stop_support_status.isin(["gps_passage_and_stopping", "gps_passage_only"])).sum()),
                          "order_conflicts": int((allp.route_order_status == "order_conflict").sum()),
                          "off_route_stops": int((allp.route_order_status == "off_route").sum()),
                          "loop_or_repeat_pattern": bool((allp.visit_occurrence > 1).any() or any(len(x[1]) and x[1].gtfs_stop_id.iloc[0] == x[1].gtfs_stop_id.iloc[-1] for x in pstats))})
            r["confidence"] = route_confidence(r, cfg)
            metrics.append(r)
        pd.DataFrame(seqrows).to_parquet(os.path.join(out, f"stops_b{b:02d}.parquet"), index=False)
        (pd.concat(allbins) if allbins else pd.DataFrame()).to_parquet(os.path.join(out, f"bins_b{b:02d}.parquet"), index=False)
        (pd.concat(allruns) if allruns else pd.DataFrame()).to_parquet(os.path.join(out, f"runs_b{b:02d}.parquet"), index=False)
        pd.DataFrame(metrics).to_parquet(done, index=False)
        log(f"bucket {b}: {len(metrics)} routes, {len(pts):,} points ({time.time() - t0:.0f} s)")
        del pts


def stopping_evidence(p12a, p12b):
    ev = pd.read_parquet(os.path.join(p12a, "events_assigned.parquet"), columns=["route_id", "cand"])
    ev = ev[ev.cand >= 0]
    rec = pd.read_csv(os.path.join(p12b, "stop_reconciliation.csv"), dtype=str, low_memory=False)
    rc = rec[rec.record_type == "gps_candidate"][["candidate_id", "matched_stop_id"]].dropna()
    rc = rc[rc.matched_stop_id != ""]
    cmap = dict(zip(rc.candidate_id.str[1:].astype(int), rc.matched_stop_id))
    ev["stop"] = ev.cand.map(cmap)
    ev = ev.dropna(subset=["stop"])
    c = ev.groupby(["route_id", "stop"], observed=True).size()
    return {(str(r), str(s)): int(n) for (r, s), n in c.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--p12a", required=True)
    ap.add_argument("--p12b", required=True)
    ap.add_argument("--inventory", required=True, help="stop_inventory_phase_1_2f_approved.csv")
    ap.add_argument("--work", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "phase_1_3a_config.json"))
    ap.add_argument("--stage", default="all", choices=["segment", "reconstruct", "all"])
    ap.add_argument("--buckets", default=None, help="comma list (reconstruct only these)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(a.work, exist_ok=True)
    if a.stage in ("segment", "all"):
        stage_segment(a.raw, a.work, cfg)
    if a.stage in ("reconstruct", "all"):
        inv = pd.read_csv(a.inventory, dtype={"gtfs_stop_id": str}, float_precision="round_trip")
        stop_ev = stopping_evidence(a.p12a, a.p12b)
        stage_reconstruct(a.work, cfg, a.gtfs_dir, inv, stop_ev, [int(x) for x in a.buckets.split(",")] if a.buckets else None)


if __name__ == "__main__":
    main()
