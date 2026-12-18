"""BusWise Phase 1.2A: GPS-based bus stop discovery.

Finds places where buses repeatedly stop or nearly stop, using only the collected GPS
positions (no static GTFS), and classifies each place with an explicit confidence.
The result is a candidate inventory for later comparison with the official stop list.
It is not a stop list: no names or official IDs are assigned, and opposite directions
are kept apart.

Stages
  1. events    one row per stop event (a run of near-stationary movement of one bus), per day
  2. sites     spatial clustering of events (grid density peaks + suppression radius)
  3. split     each site split by approach direction into directional candidates
  4. passes    how many bus trips pass each candidate on sample days, to get a stop rate
  5. classify  rule-based class, confidence and alternative explanation
  6. outputs   CSV, GeoJSON, summary JSON, charts

Usage
  python scripts/stops/discover_stops.py --raw-dir <daily parquet folder> --out <output folder>
      [--audit-csv <daily_coverage_and_quality.csv from the Phase 1.1 audit>] [--days 2026-12-04,...]
      [--config scripts/stops/stop_discovery_config.json] [--stage all|events|candidates|charts]

Only complete days (from the audit table) are used unless --days is given. Raw files are only read.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
from gps_audit import runs, log  # noqa: E402  (shared helpers from the Phase 1.1 audit)

LAT0 = 28.6
KX = 111320.0 * np.cos(np.radians(LAT0))
KY = 110540.0


def to_xy(lat, lon):
    return np.asarray(lon) * KX, np.asarray(lat) * KY


def to_latlon(x, y):
    return np.asarray(y) / KY, np.asarray(x) / KX


def heading(dx, dy):
    """Compass heading in degrees (0 = north, 90 = east)."""
    return (np.degrees(np.arctan2(dx, dy)) + 360) % 360


def angdiff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def circ_mean(h):
    h = np.radians(np.asarray(h))
    return float((np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())) + 360) % 360)


# ----------------------------------------------------------------------------- 1. events

def load_day(raw, day, cols):
    p = pd.read_parquet(os.path.join(raw, f"positions_{day}.parquet"), columns=cols)
    for c in ("vehicle_id", "route_id", "trip_id"):
        if c in p:
            p[c] = p[c].astype("string")
    return p.sort_values(["vehicle_id", "ts"], kind="stable").reset_index(drop=True)


def extract_events(raw, day, cfg):
    ec = cfg["events"]
    off = cfg["timezone_offset_minutes"] * 60
    p = load_day(raw, day, ["vehicle_id", "route_id", "trip_id", "lat", "lon", "ts", "fetched_at"])
    h = pd.read_parquet(os.path.join(raw, f"health_{day}.parquet"), columns=["fetched_at", "entities"])
    x, y = to_xy(p.lat.to_numpy(), p.lon.to_numpy())
    vid = p.vehicle_id.to_numpy()
    ts = p.ts.to_numpy(np.int64)
    same = vid[1:] == vid[:-1]
    dt = np.diff(ts).astype(float)
    d = np.hypot(np.diff(x), np.diff(y))
    # A pair spanning a poll that returned no buses has an artificial gap; it cannot be a "slow" pair.
    empty = np.sort(h.fetched_at[h.entities == 0].to_numpy())
    fa = p.fetched_at.to_numpy()
    spans_empty = np.searchsorted(empty, fa[:-1], "right") < np.searchsorted(empty, fa[1:], "left")
    v = np.where(dt > 0, d / np.maximum(dt, 1) * 3.6, np.inf)
    stationary = same & (dt > 0) & (dt <= ec["max_pair_gap_s"]) & (d < ec["stationary_radius_m"])
    slow = same & ~spans_empty & (dt >= ec["min_gap_s"]) & (dt <= ec["max_pair_gap_s"]) & (v < ec["slow_kmh"])
    flag = stationary | slow
    s0, s1 = runs(flag)          # pair indices; event covers points s0..s1, departure at s1+1
    if len(s0) == 0:
        return pd.DataFrame()
    # event location: median of the points before departure
    npts = s1 - s0 + 1
    idx = np.repeat(np.arange(len(s0)), npts)
    pts = np.repeat(s0, npts) + (np.arange(npts.sum()) - np.repeat(np.cumsum(npts) - npts, npts))
    ex = pd.Series(x[pts]).groupby(idx).median().to_numpy()
    ey = pd.Series(y[pts]).groupby(idx).median().to_numpy()
    # approach heading from the previous point (if recent and far enough)
    prev = s0 - 1
    okp = (prev >= 0) & (vid[np.maximum(prev, 0)] == vid[s0]) & ((ts[s0] - ts[np.maximum(prev, 0)]) <= ec["approach_max_gap_s"])
    dxp, dyp = x[s0] - x[np.maximum(prev, 0)], y[s0] - y[np.maximum(prev, 0)]
    okp &= np.hypot(dxp, dyp) >= ec["approach_min_move_m"]
    appr = np.where(okp, heading(dxp, dyp), np.nan)
    dep = s1 + 1
    ev = pd.DataFrame({
        "date": day, "vehicle_id": vid[s0], "route_id": p.route_id.to_numpy()[s0],
        "trip_id": p.trip_id.to_numpy()[s0], "route_after": p.route_id.to_numpy()[dep],
        "trip_after": p.trip_id.to_numpy()[dep], "x": ex, "y": ey,
        "start_ts": ts[s0], "duration_s": ts[dep] - ts[s0], "n_points": npts + 1,
        "has_stationary_pair": pd.Series(stationary[pts]).groupby(idx).any().to_numpy(),
        "approach_heading": appr,
        "hour_ist": ((ts[s0] + off) // 3600) % 24,
    })
    ev["trip_change"] = (ev.trip_id != ev.trip_after) | (ev.route_id != ev.route_after)
    return ev


# ----------------------------------------------------------------------------- 2-3. sites and directional candidates

def find_sites(ev, cfg):
    cc = cfg["clustering"]
    cell = cc["cell_m"]
    gx = np.floor(ev.x.to_numpy() / cell).astype(np.int64)
    gy = np.floor(ev.y.to_numpy() / cell).astype(np.int64)
    cells = pd.DataFrame({"gx": gx, "gy": gy, "x": ev.x.to_numpy(), "y": ev.y.to_numpy()})
    g = cells.groupby(["gx", "gy"]).agg(n=("x", "size"), x=("x", "mean"), y=("y", "mean")).reset_index()
    g = g[g.n >= cc["min_cell_events"]].sort_values("n", ascending=False).reset_index(drop=True)
    xy = g[["x", "y"]].to_numpy()
    tree = cKDTree(xy)
    taken = np.zeros(len(g), bool)
    seeds = []
    for i in range(len(g)):
        if taken[i]:
            continue
        near = tree.query_ball_point(xy[i], cc["seed_radius_m"])
        w = g.n.to_numpy()[near]
        sx, sy = np.average(xy[near, 0], weights=w), np.average(xy[near, 1], weights=w)
        seeds.append((sx, sy))
        taken[tree.query_ball_point((sx, sy), cc["suppress_radius_m"])] = True
        taken[i] = True
    seeds = np.array(seeds)
    st = cKDTree(seeds)
    dist, site = st.query(ev[["x", "y"]].to_numpy(), distance_upper_bound=cc["assign_radius_m"])
    site = np.where(np.isfinite(dist), site, -1)
    return seeds, site


def split_directions(e, cfg):
    """Split one site's events into up to four direction groups; returns group labels and axis count."""
    dc = cfg["direction"]
    ha = dc["split_half_angle_deg"]
    hd = e.approach_heading.to_numpy()
    has = np.isfinite(hd)
    grp = np.full(len(e), -1)
    axes = 0
    remaining = has.copy()
    for base in range(2):  # up to two road axes, each with two opposite directions
        if remaining.sum() < dc["min_group_events"]:
            break
        hh = hd[remaining]
        bins = np.histogram(hh, bins=36, range=(0, 360))[0]
        sm = sum(np.roll(bins, k) for k in (-2, -1, 0, 1, 2))
        h1 = (np.argmax(sm) * 10 + 5) % 360
        g1 = remaining & (angdiff(hd, h1) <= ha)
        g2 = remaining & (angdiff(hd, (h1 + 180) % 360) <= ha)
        if (g1.sum() + g2.sum()) < dc["axis_min_share"] * has.sum() and base > 0:
            break
        grp[g1] = 2 * base
        grp[g2] = 2 * base + 1
        remaining &= ~(g1 | g2)
        axes += 1
    # merge tiny groups and assign unheaded or unassigned events to the nearest group centre
    labels = [k for k in range(4) if (grp == k).sum() >= dc["min_group_events"]]
    if not labels:
        return np.zeros(len(e), int), max(axes, 0)
    cen = {k: (np.median(e.x.to_numpy()[grp == k]), np.median(e.y.to_numpy()[grp == k])) for k in labels}
    bad = ~np.isin(grp, labels)
    if bad.any():
        c = np.array([cen[k] for k in labels])
        dd = np.hypot(e.x.to_numpy()[bad, None] - c[None, :, 0], e.y.to_numpy()[bad, None] - c[None, :, 1])
        grp[bad] = np.array(labels)[dd.argmin(1)]
    big = [k for k in labels if (grp == k).sum() >= dc["axis_min_share"] * len(e)]
    axes = len({k // 2 for k in big}) if big else 1
    return grp, axes


def build_candidates(ev, cfg):
    seeds, site = find_sites(ev, cfg)
    ev["site"] = site
    ev["cand"] = -1
    rows = []
    cid = 0
    minsite = cfg["clustering"]["min_site_events"]
    for s, e in ev[ev.site >= 0].groupby("site"):
        if len(e) < minsite:
            continue
        grp, axes = split_directions(e, cfg)
        for k in np.unique(grp):
            m = grp == k
            ee = e[m]
            cx, cy = np.median(ee.x), np.median(ee.y)
            hdg = ee.approach_heading.dropna()
            lat, lon = to_latlon(cx, cy)
            rc = ee.route_id.value_counts()
            dur = ee.duration_s.to_numpy(float)
            per_day = ee.date.value_counts()
            nc = cfg["classify"]
            night = ee.hour_ist.between(nc["night_hours"][0], nc["night_hours"][1] - 1) & (ee.duration_s >= nc["night_min_duration_s"])
            rows.append({
                "candidate_id": f"C{cid:06d}", "site_id": f"S{s:06d}", "direction_group": int(k),
                "lat": round(float(lat), 6), "lon": round(float(lon), 6),
                "approach_heading_deg": round(circ_mean(hdg), 0) if len(hdg) >= 3 else np.nan,
                "site_road_axes": axes,
                "n_events": len(ee), "n_buses": ee.vehicle_id.nunique(), "n_route_ids": ee.route_id.nunique(),
                "n_days": ee.date.nunique(), "top_day_share": round(per_day.iloc[0] / len(ee), 3),
                "median_duration_s": float(np.median(dur)), "p90_duration_s": float(np.quantile(dur, .9)),
                "spread_m": round(float(np.median(np.hypot(ee.x - cx, ee.y - cy))), 1),
                "share_long": round(float((dur >= nc["layover_long_s"]).mean()), 3),
                "share_night_parked": round(float(night.mean()), 3),
                "share_trip_change": round(float(ee.trip_change.mean()), 3),
                "share_with_stationary_pair": round(float(ee.has_stationary_pair.mean()), 3),
                "hours_active": int(ee.hour_ist.nunique()),
                "share_peak_hours": round(float(ee.hour_ist.isin(nc["peak_hours"]).mean()), 3),
                "top_route_ids": ";".join(f"{r}:{n}" for r, n in rc.head(5).items()),
            })
            ev.loc[ee.index, "cand"] = cid
            cid += 1
    return pd.DataFrame(rows), ev


# ----------------------------------------------------------------------------- 4. pass-through

def pass_counts(raw, cand, ev, cfg):
    pc = cfg["pass_through"]
    cx, cy = to_xy(cand.lat.to_numpy(), cand.lon.to_numpy())
    tree = cKDTree(np.column_stack([cx, cy]))
    chd = cand.approach_heading_deg.to_numpy()
    passes = np.zeros(len(cand), np.int64)
    stops = np.zeros(len(cand), np.int64)
    for day in pc["days"]:
        if not os.path.exists(os.path.join(raw, f"positions_{day}.parquet")):
            log(f"pass-through: {day} missing, skipped")
            continue
        t0 = time.time()
        p = load_day(raw, day, ["vehicle_id", "trip_id", "lat", "lon", "ts"])
        x, y = to_xy(p.lat.to_numpy(), p.lon.to_numpy())
        vid = p.vehicle_id.to_numpy()
        keys = p.vehicle_id.astype(str) + "|" + p.trip_id.astype(str)
        kcode, kindex = pd.factorize(keys)
        ts = p.ts.to_numpy(np.int64)
        same = (vid[1:] == vid[:-1]) & (np.diff(ts) <= pc["max_segment_gap_s"])
        L = np.hypot(np.diff(x), np.diff(y))
        ok = np.flatnonzero(same & (L <= pc["max_segment_m"]))
        hits = []
        for chunk in np.array_split(ok, max(1, len(ok) // 150_000)):
            n = np.ceil(L[chunk] / pc["sample_step_m"]).astype(int) + 1
            seg = np.repeat(chunk, n)
            frac = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(np.maximum(n - 1, 1), n)
            sx = x[seg] + (x[seg + 1] - x[seg]) * frac
            sy = y[seg] + (y[seg + 1] - y[seg]) * frac
            dist, j = tree.query(np.column_stack([sx, sy]), k=3, distance_upper_bound=pc["radius_m"])
            for col in range(3):
                m = np.isfinite(dist[:, col])
                if not m.any():
                    continue
                sg, cj = seg[m], j[m, col]
                shd = heading(x[sg + 1] - x[sg], y[sg + 1] - y[sg])
                moving = L[sg] >= 5
                okh = ~np.isfinite(chd[cj]) | ~moving | (angdiff(shd, chd[cj]) <= pc["heading_tolerance_deg"])
                hits.append(np.unique(cj[okh].astype(np.int64) * 10_000_000 + kcode[sg[okh]]))
        hk = np.unique(np.concatenate(hits)) if hits else np.array([], np.int64)
        ed = ev[(ev.date.astype(str) == day) & (ev.cand >= 0)]
        ek = pd.Index(kindex).get_indexer(ed.vehicle_id.astype(str) + "|" + ed.trip_id.astype(str))
        sk = np.unique(ed.cand.to_numpy().astype(np.int64)[ek >= 0] * 10_000_000 + ek[ek >= 0])
        allk = np.union1d(hk, sk)
        passes += np.bincount(allk // 10_000_000, minlength=len(cand))
        stops += np.bincount(sk // 10_000_000, minlength=len(cand))
        log(f"pass-through {day}: {len(allk):,} visits, {len(sk):,} with a stop, {time.time() - t0:.0f} s")
        del p, hits, hk, keys
    cand["pass_days_visits"] = passes
    cand["pass_days_stop_visits"] = stops
    cand["detected_stop_rate"] = np.where(passes >= pc["min_passes"], np.round(stops / np.maximum(passes, 1), 3), np.nan)
    return cand


# ----------------------------------------------------------------------------- 5. classify

def local_peaks(c, cfg):
    """A candidate is a local peak if no candidate within R metres, facing the same way, has more stop events.
    Buses stop more often at a stop or signal than in the queue or slow traffic around it."""
    k = cfg["classify"]
    x, y = to_xy(c.lat.to_numpy(), c.lon.to_numpy())
    h = c.approach_heading_deg.to_numpy()
    n = c.n_events.to_numpy()
    tree = cKDTree(np.column_stack([x, y]))
    peak = np.ones(len(c), bool)
    dist = np.full(len(c), np.nan)
    for i, js in enumerate(tree.query_ball_point(np.column_stack([x, y]), k["local_peak_radius_m"])):
        for j in js:
            if j == i:
                continue
            same_way = not np.isfinite(h[i]) or not np.isfinite(h[j]) or angdiff(h[i], h[j]) <= k["local_peak_heading_deg"]
            if same_way and (n[j] > n[i] or (n[j] == n[i] and j < i)):
                peak[i] = False
                dd = float(np.hypot(x[j] - x[i], y[j] - y[i]))
                dist[i] = dd if np.isnan(dist[i]) else min(dist[i], dd)
    c["local_peak"] = peak
    c["stronger_neighbour_m"] = np.round(dist, 0)
    return c


def classify(c, cfg):
    k = cfg["classify"]
    out = []
    for r in c.itertuples(index=False):
        reasons = []
        if r.n_events < k["min_events"] or r.n_buses < k["min_buses"] or r.n_days < k["min_days"]:
            cls, conf, alt = "uncertain: insufficient evidence", "low", "GPS noise or a one-off stop"
            reasons.append(f"{r.n_events} events, {r.n_buses} buses, {r.n_days} days")
        elif r.spread_m > k["max_spread_m"]:
            cls, conf, alt = "uncertain: diffuse location", "low", "slow traffic over a stretch of road, or GPS scatter"
            reasons.append(f"spread {r.spread_m} m")
        elif r.share_night_parked >= k["depot_night_share"] or r.median_duration_s >= k["depot_median_duration_s"]:
            cls, alt = "likely depot or overnight parking", "a terminal with long layovers"
            conf = "high" if r.n_buses >= 10 and r.n_days >= 10 else "medium"
            reasons.append(f"night-parked share {r.share_night_parked}, median {r.median_duration_s:.0f} s")
        elif r.share_trip_change >= k["terminal_trip_change_share"] or r.share_long >= k["layover_long_share"]:
            cls, alt = "likely terminal or layover point", "a depot gate, or a busy stop where crews change"
            conf = "high" if r.share_trip_change >= 0.5 and r.n_days >= 10 else "medium"
            reasons.append(f"trip change share {r.share_trip_change}, long-stop share {r.share_long}")
        elif r.n_days <= k["temporary_max_days"] and r.top_day_share >= k["temporary_top_day_share"]:
            cls, conf, alt = "possible temporary disruption", "low", "a road works diversion, an event or a breakdown"
            reasons.append(f"{r.n_days} days, {r.top_day_share:.0%} on one day")
        elif r.site_road_axes >= 2:
            cls, alt = "likely junction or traffic signal", "a passenger stop right at a junction"
            conf = "medium" if r.n_days >= 10 else "low"
            reasons.append("buses arrive on two crossing road axes")
        elif r.share_peak_hours >= k["congestion_peak_share"]:
            cls, alt = "likely congestion point", "a stop used mainly at peak hours"
            conf = "medium" if r.n_days >= 10 else "low"
            reasons.append(f"{r.share_peak_hours:.0%} of stops in peak hours")
        elif not r.local_peak:
            cls, conf, alt = "likely queue or slow-traffic point", "low", "a secondary stop close to a busier stopping point"
            reasons.append(f"a stronger stopping point {r.stronger_neighbour_m:.0f} m away in the same direction")
        else:
            cls, alt = "possible passenger stop", "a traffic signal on a straight road (GPS alone cannot tell them apart)"
            strong = r.n_days >= k["high_conf_days"] and r.n_buses >= k["high_conf_buses"] and r.hours_active >= k["stop_min_hours_active"]
            conf = "medium" if strong else "low"
            reasons.append(f"strongest stopping point within {k['local_peak_radius_m']} m on one road axis, {r.n_days} days, {r.n_buses} buses, {r.hours_active} active hours, detected stop rate {r.detected_stop_rate}")
        out.append((cls, conf, alt, "; ".join(reasons)))
    c[["class", "confidence", "alternative_explanation", "evidence"]] = pd.DataFrame(out, index=c.index)
    return c


# ----------------------------------------------------------------------------- 6. charts

CLASS_COLORS = {
    "possible passenger stop": "#2A6F97",
    "likely junction or traffic signal": "#E09F3E",
    "likely congestion point": "#F4D35E",
    "likely queue or slow-traffic point": "#B8C4CC",
    "likely terminal or layover point": "#7B2CBF",
    "likely depot or overnight parking": "#9E2A2B",
    "possible temporary disruption": "#6A994E",
    "uncertain: diffuse location": "#CFCFCF",
    "uncertain: insufficient evidence": "#E0E0E0",
}


def charts(c, ev, raw, out, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    cdir = os.path.join(out, "charts")
    os.makedirs(cdir, exist_ok=True)
    day = cfg.get("chart_day", cfg["pass_through"]["days"][0])
    p = pd.read_parquet(os.path.join(raw, f"positions_{day}.parquet"), columns=["lat", "lon"])
    ext = [76.84, 77.36, 28.40, 28.88]
    order = list(CLASS_COLORS)

    def backdrop(ax, extent):
        hb, xe, ye = np.histogram2d(p.lon, p.lat, bins=600, range=[extent[:2], extent[2:]])
        ax.imshow(np.log1p(hb.T), origin="lower", extent=extent, cmap="Greys", vmax=np.log1p(hb).max() * 0.9, aspect=1 / np.cos(np.radians(LAT0)), interpolation="nearest", alpha=0.5)

    # Methods: 01 map. Backdrop = log density of all positions on one sample day (the road network as buses use it);
    # points = directional candidates, coloured by class; uncertain classes drawn first and smallest.
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    backdrop(ax, ext)
    for cls in order[::-1]:
        s = c[c["class"] == cls]
        if len(s):
            ax.scatter(s.lon, s.lat, s=2 if cls.startswith("uncertain") else 3, c=CLASS_COLORS[cls], lw=0, label=f"{cls} ({len(s):,})")
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"GPS-derived candidate stopping locations ({len(c):,} directional candidates)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CLASS_COLORS[k], label=f"{k} ({(c['class'] == k).sum():,})") for k in order if (c["class"] == k).any()],
              frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(os.path.join(cdir, "01_candidate_map.png"))
    plt.close(fig)

    # 02 density of stop events (all complete days)
    lat, lon = to_latlon(ev.x.to_numpy(), ev.y.to_numpy())
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    hb, _, _ = np.histogram2d(lon, lat, bins=500, range=[ext[:2], ext[2:]])
    im = ax.imshow(np.ma.masked_equal(hb.T, 0), origin="lower", extent=ext, cmap="magma_r",
                   norm=matplotlib.colors.LogNorm(vmin=1, vmax=hb.max()), aspect=1 / np.cos(np.radians(LAT0)), interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Stop events per cell (about 100 m), all days")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"Density of bus stop events ({len(ev):,} events, {ev.date.nunique()} days)")
    fig.savefig(os.path.join(cdir, "02_stop_event_density.png"))
    plt.close(fig)

    # 03 spatial distribution by route ID: candidates touched by the three busiest route IDs, and candidates per route ID
    rc = ev[ev.cand >= 0].groupby("route_id").cand.nunique().sort_values(ascending=False)
    top = rc.index[:3].tolist()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
    ecs = ["#2A6F97", "#E09F3E", "#9E2A2B"]
    sub = ev[(ev.route_id.isin(top)) & (ev.cand >= 0)]
    for r, col in zip(top, ecs):
        cc_ = c.iloc[np.unique(sub[sub.route_id == r].cand.to_numpy().astype(int))]
        axs[0].scatter(cc_.lon, cc_.lat, s=6, c=col, label=f"route ID {r} ({len(cc_)})", lw=0)
    axs[0].set_aspect(1 / np.cos(np.radians(LAT0)))
    axs[0].legend(frameon=False, fontsize=7)
    axs[0].set_title("Candidates used by the 3 busiest route IDs")
    axs[0].set_xlabel("Longitude")
    axs[0].set_ylabel("Latitude")
    axs[1].hist(rc.to_numpy(), bins=50, color="#2A6F97")
    axs[1].set_xlabel("Candidates with a stop by the route ID")
    axs[1].set_ylabel("Route IDs")
    axs[1].set_title("Candidates per route ID")
    fig.savefig(os.path.join(cdir, "03_candidates_by_route_id.png"))
    plt.close(fig)

    # 04 confidence distribution
    tab = c.groupby(["class", "confidence"]).size().unstack(fill_value=0).reindex(order).dropna(how="all").fillna(0)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    left = np.zeros(len(tab))
    for conf, col in [("high", "#1B4965"), ("medium", "#5FA8D3"), ("low", "#CAE9FF")]:
        if conf in tab:
            ax.barh(range(len(tab)), tab[conf], left=left, color=col, label=conf, height=0.6)
            left += tab[conf].to_numpy()
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels(tab.index, fontsize=8)
    ax.invert_yaxis()
    for i, v in enumerate(left):
        ax.text(v, i, f" {int(v):,}", va="center", fontsize=7)
    ax.set_xlabel("Directional candidates")
    ax.set_title("Candidates by class and confidence")
    ax.legend(frameon=False, title="confidence", fontsize=7, title_fontsize=7)
    fig.savefig(os.path.join(cdir, "04_confidence_distribution.png"))
    plt.close(fig)

    # 05 example trajectories around selected candidates (one sample day)
    picks = []
    for cls in ["possible passenger stop", "likely junction or traffic signal", "likely terminal or layover point", "likely depot or overnight parking"]:
        s = c[(c["class"] == cls)]
        if (s.confidence == "high").any():
            s = s[s.confidence == "high"]
        elif (s.confidence == "medium").any():
            s = s[s.confidence == "medium"]
        if len(s):
            s = s.sort_values("n_buses")
            picks.append(s.iloc[int(len(s) * 0.75)])
    q = load_day(raw, day, ["vehicle_id", "lat", "lon", "ts"])
    qx, qy = to_xy(q.lat.to_numpy(), q.lon.to_numpy())
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.8), gridspec_kw={"hspace": 0.45, "wspace": 0.35})
    for ax, r in zip(axs.flat, picks):
        cx, cy = to_xy(r.lat, r.lon)
        m = (np.abs(qx - cx) < 250) & (np.abs(qy - cy) < 250)
        sq = q[m].copy()
        sq["x"], sq["y"] = qx[m] - cx, qy[m] - cy
        for i, (_, g) in enumerate(sq.groupby("vehicle_id")):
            if i > 60:
                break
            g = g.sort_values("ts")
            br = np.flatnonzero(np.diff(g.ts.to_numpy()) > 300)
            for part in np.split(np.arange(len(g)), br + 1):
                ax.plot(g.x.to_numpy()[part], g.y.to_numpy()[part], lw=0.4, color="#9E9E9E", alpha=0.6)
        ax.scatter(sq.x, sq.y, s=1, color="#555555", lw=0)
        e_ = ev[(ev.cand == int(r.candidate_id[1:])) & (ev.date == day)]
        ax.scatter(e_.x - cx, e_.y - cy, s=8, color=CLASS_COLORS[r["class"]], lw=0, label="stop events (this day)")
        ax.scatter([0], [0], marker="x", s=40, color="black", label="candidate centre")
        if np.isfinite(r.approach_heading_deg):
            hr = np.radians(r.approach_heading_deg)
            ax.annotate("", xy=(60 * np.sin(hr), 60 * np.cos(hr)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.2, color="black"))
        ax.set_xlim(-250, 250)
        ax.set_ylim(-250, 250)
        ax.set_aspect(1)
        ax.set_title(f"{r.candidate_id}: {r['class'].replace('likely ', '')}\n{r.confidence} confidence, {r.n_buses} buses, {r.n_days} days", fontsize=8)
        ax.set_xlabel("metres east")
        ax.set_ylabel("metres north")
    axs.flat[0].legend(frameon=False, fontsize=6, loc="lower left")
    fig.savefig(os.path.join(cdir, "05_example_trajectories.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit-csv")
    ap.add_argument("--days")
    ap.add_argument("--config", default=os.path.join(HERE, "stop_discovery_config.json"))
    ap.add_argument("--stage", default="all", choices=["all", "events", "candidates", "passes", "classify", "charts"])
    a = ap.parse_args()
    t0 = time.time()
    if os.path.abspath(a.out).startswith(os.path.abspath(a.raw_dir)):
        sys.exit("output folder must not be inside the raw-data folder")
    cfg = json.load(open(a.config))
    os.makedirs(os.path.join(a.out, "events"), exist_ok=True)
    if a.days:
        days = a.days.split(",")
    elif a.audit_csv:
        au = pd.read_csv(a.audit_csv)
        days = au.date[au.status == "complete"].tolist()
    else:
        sys.exit("give --days or --audit-csv so that only complete days are used")
    log(f"{len(days)} days: {days[0]} .. {days[-1]}")

    if a.stage in ("all", "events"):
        for day in days:
            f = os.path.join(a.out, "events", f"events_{day}.parquet")
            if os.path.exists(f):
                continue
            t1 = time.time()
            ev = extract_events(a.raw_dir, day, cfg)
            ev.to_parquet(f, index=False)
            log(f"events {day}: {len(ev):,} in {time.time() - t1:.0f} s")
    pre = os.path.join(a.out, "candidates_pre_pass.csv")
    assigned = os.path.join(a.out, "events_assigned.parquet")
    if a.stage in ("all", "candidates"):
        cols = ["date", "vehicle_id", "route_id", "trip_id", "x", "y", "start_ts", "duration_s", "approach_heading",
                "hour_ist", "trip_change", "has_stationary_pair"]
        ev = pd.concat([pd.read_parquet(os.path.join(a.out, "events", f"events_{d}.parquet"), columns=cols) for d in days], ignore_index=True)
        for col in ("date", "vehicle_id", "route_id", "trip_id"):
            ev[col] = ev[col].astype("category")
        log(f"{len(ev):,} events in total; clustering")
        cand, ev = build_candidates(ev, cfg)
        log(f"{len(cand):,} directional candidates from {cand.site_id.nunique():,} sites; {int((ev.cand < 0).sum()):,} events unassigned")
        cand.to_csv(pre, index=False)
        ev.drop(columns=["has_stationary_pair"]).to_parquet(assigned, index=False)
        del ev
    if a.stage in ("all", "candidates", "passes"):
        import gc
        gc.collect()
        cand = pd.read_csv(pre)
        ev = pd.read_parquet(assigned, columns=["date", "vehicle_id", "trip_id", "cand"])
        ev = ev[ev.date.isin(cfg["pass_through"]["days"])]
        cand = pass_counts(a.raw_dir, cand, ev, cfg)
        del ev
        cand.to_csv(os.path.join(a.out, "candidate_stops.csv"), index=False)
    if a.stage in ("all", "candidates", "passes", "classify"):
        cand = pd.read_csv(os.path.join(a.out, "candidate_stops.csv"))
        cand = cand.drop(columns=[k for k in ["class", "confidence", "alternative_explanation", "evidence", "local_peak", "stronger_neighbour_m"] if k in cand])
        cand = local_peaks(cand, cfg)
        cand = classify(cand, cfg)
        cand.to_csv(os.path.join(a.out, "candidate_stops.csv"), index=False)
        keep = ["candidate_id", "site_id", "class", "confidence", "approach_heading_deg", "n_events", "n_buses",
                "n_route_ids", "n_days", "median_duration_s", "spread_m", "detected_stop_rate", "local_peak"]
        def clean(v):
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            if isinstance(v, np.integer):
                return int(v)
            if isinstance(v, (float, np.floating)):
                return None if np.isnan(v) else float(v)
            return v
        feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(r["lon"]), float(r["lat"])]},
                  "properties": {k: clean(r[k]) for k in keep}}
                 for r in cand[["lat", "lon"] + keep].to_dict("records")]
        json.dump({"type": "FeatureCollection", "features": feats}, open(os.path.join(a.out, "candidate_stops.geojson"), "w"), default=str)
        evc = pd.read_parquet(assigned, columns=["cand"]).cand
        summary = {"days": days, "events_total": int(len(evc)), "events_unassigned": int((evc < 0).sum()),
                   "sites": int(cand.site_id.nunique()), "candidates": int(len(cand)),
                   "by_class": cand["class"].value_counts().to_dict(),
                   "by_class_confidence": {f"{k[0]} | {k[1]}": int(v) for k, v in cand.groupby(["class", "confidence"]).size().items()},
                   "config_sha256_12": hashlib.sha256(open(a.config, "rb").read()).hexdigest()[:12],
                   "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "duration_s": round(time.time() - t0, 1),
                   "command": " ".join(sys.argv)}
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    if a.stage in ("all", "candidates", "passes", "classify", "charts"):
        cand = pd.read_csv(os.path.join(a.out, "candidate_stops.csv"))
        ev = pd.read_parquet(assigned, columns=["date", "route_id", "x", "y", "cand"])
        charts(cand, ev, a.raw_dir, a.out, cfg)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
