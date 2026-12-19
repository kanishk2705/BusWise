"""BusWise Phase 1.2B: reconcile the official GTFS stop list with GPS-derived stopping locations.

Inputs (read only)
  --gtfs-dir     official static GTFS (stops, stop_times, trips, routes, shapes)
  --candidates   Phase 1.2A output folder (candidate_stops.csv, events_assigned.parquet)
Outputs (--out)
  cleaned_stops.csv / .geojson   every official stop, unchanged IDs, names and coordinates, plus GPS evidence,
                                 opposite-side pair IDs, flags, review status and any proposed correction
  stop_reconciliation.csv        one row per official stop and one per GPS candidate, with the matching details
  manual_review_stops.csv        prioritised cases for a person to check, with map links
  official_stop_audit.json, validation.json, summary.json, charts/

Method in short
  1. Each official stop gets its served direction(s) from the timetable (previous stop -> next stop on every
     trip) and the set of route IDs that serve it.
  2. A GPS candidate is eligible for a stop only if it lies within the search radius, buses arrive at it in a
     direction compatible with the stop (within 60 degrees), and at least one route ID seen at the candidate
     serves the stop. Each candidate is assigned to its nearest eligible stop if that is within the plausible
     distance; it is ambiguous if a second eligible stop is almost as close.
  3. Stops are put in one primary category; every other finding is kept as a flag.
Nothing in the inputs is changed, no official stop is removed, and opposite-direction stops are never merged.
"""

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from discover_stops import to_xy, heading, angdiff, circ_mean, log  # noqa: E402

PROVENANCE = "official GTFS v32 stops.txt (DTC/DIMTS); GPS evidence from Phase 1.2A (22 complete days, 15 Nov-17 Dec 2026)"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_name(s):
    s = str(s).lower()
    s = re.sub(r"\(t\)|\(terminal\)", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def osm(lat, lon):
    return f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=19/{lat:.6f}/{lon:.6f}"


# ----------------------------------------------------------------------------- official GTFS

def load_gtfs(gdir, cfg):
    stops = pd.read_csv(os.path.join(gdir, "stops.txt"), dtype=str)
    stops["lat"] = pd.to_numeric(stops.stop_lat, errors="coerce")
    stops["lon"] = pd.to_numeric(stops.stop_lon, errors="coerce")
    stops["x"], stops["y"] = to_xy(stops.lat.to_numpy(), stops.lon.to_numpy())
    routes = pd.read_csv(os.path.join(gdir, "routes.txt"), dtype=str)
    trips = pd.read_csv(os.path.join(gdir, "trips.txt"), dtype=str, usecols=["route_id", "trip_id", "shape_id"])
    stt = pd.read_csv(os.path.join(gdir, "stop_times.txt"), dtype={"trip_id": str, "stop_id": str},
                      usecols=["trip_id", "stop_id", "stop_sequence"])
    stt = stt.sort_values(["trip_id", "stop_sequence"], kind="stable").reset_index(drop=True)
    return stops, routes, trips, stt


def served_directions(stops, trips, stt):
    """Per stop: travel heading(s) from the timetable, serving route IDs, and trip count."""
    pos = stops.set_index("stop_id")[["x", "y"]]
    x = pos.x.reindex(stt.stop_id).to_numpy()
    y = pos.y.reindex(stt.stop_id).to_numpy()
    t = stt.trip_id.to_numpy()
    prev_ok = np.r_[False, t[1:] == t[:-1]]
    next_ok = np.r_[t[:-1] == t[1:], False]
    px = np.where(prev_ok, np.r_[np.nan, x[:-1]], x)
    py = np.where(prev_ok, np.r_[np.nan, y[:-1]], y)
    nx = np.where(next_ok, np.r_[x[1:], np.nan], x)
    ny = np.where(next_ok, np.r_[y[1:], np.nan], y)
    dx, dy = nx - px, ny - py
    hd = np.where(np.hypot(dx, dy) > 1, heading(dx, dy), np.nan)
    tr = trips.set_index("trip_id")
    d = pd.DataFrame({"stop_id": stt.stop_id.to_numpy(), "h": hd,
                      "route_id": tr.route_id.reindex(stt.trip_id).to_numpy(),
                      "shape_id": tr.shape_id.reindex(stt.trip_id).to_numpy()})
    out = {}
    for sid, g in d.groupby("stop_id"):
        h = g.h.dropna().to_numpy()
        heads = []
        if len(h):
            bins = np.histogram(h, bins=12, range=(0, 360))[0]
            share = bins / bins.sum()
            used = np.zeros(len(h), bool)
            for b in np.argsort(-bins):
                if share[b] < 0.15:
                    break
                centre = b * 30 + 15
                m = ~used & (angdiff(h, centre) <= 45)
                if m.sum() == 0:
                    continue
                hm = circ_mean(h[m])
                if all(angdiff(hm, e) > 45 for e in heads):
                    heads.append(round(hm, 1))
                used |= m
                if len(heads) == 3:
                    break
        out[sid] = {"headings": heads, "routes": set(g.route_id.dropna()), "n_trips": int(len(g)),
                    "shapes": set(g.shape_id.dropna())}
    return out


def shape_distance(stops, gdir, sdir, step):
    """Distance from each stop to the nearest point of any shape used by trips that serve it."""
    sh = pd.read_csv(os.path.join(gdir, "shapes.txt"), dtype={"shape_id": str})
    sh = sh.sort_values(["shape_id", "shape_pt_sequence"])
    need = defaultdict(list)
    idx = {s: i for i, s in enumerate(stops.stop_id)}
    for sid, v in sdir.items():
        for shp in v["shapes"]:
            need[shp].append(idx[sid])
    best = np.full(len(stops), np.inf)
    sx, sy = stops.x.to_numpy(), stops.y.to_numpy()
    for shp, g in sh.groupby("shape_id", sort=False):
        if shp not in need:
            continue
        gx, gy = to_xy(g.shape_pt_lat.to_numpy(), g.shape_pt_lon.to_numpy())
        p = np.column_stack([gx, gy])
        seg = np.diff(p, axis=0)
        n = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / step).astype(int))
        k = np.repeat(np.arange(len(seg)), n)
        f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
        dense = np.vstack([p[k] + seg[k] * f[:, None], p[-1:]])
        ii = np.array(need[shp])
        dd = cKDTree(dense).query(np.column_stack([sx[ii], sy[ii]]))[0]
        best[ii] = np.minimum(best[ii], dd)
    return best


def audit_official(stops, sdir, cfg):
    bb = cfg["bbox"]
    dec = lambda s: s.str.split(".").str[1].str.len().fillna(0)
    a = {"total_stops": int(len(stops)), "duplicate_stop_ids": int(stops.stop_id.duplicated().sum()),
         "duplicate_stop_codes": int(stops.stop_code.duplicated().sum()),
         "duplicate_exact_coordinates": int(stops.duplicated(["stop_lat", "stop_lon"]).sum()),
         "missing_names": int(stops.stop_name.isna().sum() + (stops.stop_name.fillna("").str.strip() == "").sum()),
         "invalid_coordinates": int((~stops.lat.between(-90, 90) | ~stops.lon.between(-180, 180) | stops.lat.isna() | stops.lon.isna()).sum()),
         "fields": stops.columns[:5].tolist(),
         "parent_station_field": "parent_station" in stops.columns, "location_type_field": "location_type" in stops.columns}
    stops["outside_bbox"] = ~(stops.lat.between(bb["lat_min"], bb["lat_max"]) & stops.lon.between(bb["lon_min"], bb["lon_max"]))
    stops["coord_decimals"] = np.minimum(dec(stops.stop_lat), dec(stops.stop_lon)).astype(int)
    stops["low_precision"] = stops.coord_decimals <= cfg["low_precision_max_decimals"]
    a["outside_delhi_box"] = int(stops.outside_bbox.sum())
    a["low_precision_coordinates"] = int(stops.low_precision.sum())
    a["coordinate_decimals"] = {int(k): int(v) for k, v in stops.coord_decimals.value_counts().sort_index().items()}
    stops["norm_name"] = stops.stop_name.map(norm_name)
    vc = stops.stop_name.value_counts()
    a["names_used_by_more_than_one_stop"] = int((vc > 1).sum())
    a["stops_sharing_a_name"] = int(vc[vc > 1].sum())
    return a


# ----------------------------------------------------------------------------- matching

def compatible(stop_heads, cand_head, tol):
    if not np.isfinite(cand_head) or not stop_heads:
        return True
    return any(angdiff(h, cand_head) <= tol for h in stop_heads)


def reconcile(stops, sdir, cand, cand_routes, cfg):
    mc = cfg["matching"]
    radius = max(mc["search_radius_m"], cfg["misplaced"]["search_m"])
    ct = cKDTree(cand[["x", "y"]].to_numpy())
    rows = []
    for i, js in enumerate(ct.query_ball_point(stops[["x", "y"]].to_numpy(), radius)):
        for j in js:
            rows.append((i, j))
    pr = pd.DataFrame(rows, columns=["s", "c"])
    pr["d"] = np.hypot(stops.x.to_numpy()[pr.s] - cand.x.to_numpy()[pr.c], stops.y.to_numpy()[pr.s] - cand.y.to_numpy()[pr.c])
    sids = stops.stop_id.to_numpy()
    ch = cand.approach_heading_deg.to_numpy()
    comp, ovl = [], []
    for s, c in zip(pr.s.to_numpy(), pr.c.to_numpy()):
        sd = sdir[sids[s]]
        comp.append(compatible(sd["headings"], ch[c], mc["heading_tolerance_deg"]))
        ovl.append(len(sd["routes"] & cand_routes.get(c, set())))
    pr["compatible"] = comp
    pr["route_overlap"] = ovl
    pr["eligible"] = pr.compatible & (pr.route_overlap >= mc["min_route_overlap"])
    return pr


def candidate_side(pr, cand, cfg):
    mc = cfg["matching"]
    el = pr[pr.eligible & (pr.d <= mc["search_radius_m"])].sort_values(["c", "d"])
    first = el.groupby("c").head(1).set_index("c")
    second = el.groupby("c").nth(1).set_index("c") if len(el) else el
    cs = pd.DataFrame(index=cand.index)
    cs["nearest_eligible_stop"] = first.s.reindex(cs.index)
    cs["nearest_eligible_m"] = first.d.reindex(cs.index)
    cs["route_overlap"] = first.route_overlap.reindex(cs.index)
    cs["second_eligible_stop"] = second.s.reindex(cs.index)
    cs["second_eligible_m"] = second.d.reindex(cs.index)
    cs["assigned_stop"] = np.where(cs.nearest_eligible_m <= mc["plausible_m"], cs.nearest_eligible_stop, np.nan)
    cs["competing"] = (cs.second_eligible_m <= mc["plausible_m"]) & ((cs.second_eligible_m - cs.nearest_eligible_m) <= mc["ambiguity_margin_m"])
    cs["n_eligible_stops_plausible"] = el[el.d <= mc["plausible_m"]].groupby("c").size().reindex(cs.index).fillna(0).astype(int)
    anyst = pr[pr.d <= mc["search_radius_m"]].sort_values(["c", "d"]).groupby("c").head(1).set_index("c")
    cs["nearest_any_stop"] = anyst.s.reindex(cs.index)
    cs["nearest_any_stop_m"] = anyst.d.reindex(cs.index)
    near = pr[pr.d <= mc["search_radius_m"]]
    has_dir = near[near.compatible].groupby("c").size().reindex(cs.index).fillna(0) > 0
    reason = np.select(
        [cs.nearest_eligible_m <= mc["plausible_m"], cs.nearest_any_stop.isna(), cs.nearest_eligible_m.notna(), ~has_dir],
        ["", f"no official stop within {mc['search_radius_m']} m",
         f"nearest compatible official stop is {mc['plausible_m']}-{mc['search_radius_m']} m away",
         "official stops nearby serve another direction"],
        "official stops nearby in this direction share no route ID with the candidate")
    cs["unmatched_reason"] = reason
    return cs


def opposite_pairs(stops, sdir, cfg):
    oc = cfg["opposite_pairs"]
    xy = stops[["x", "y"]].to_numpy()
    t = cKDTree(xy)
    sids = stops.stop_id.to_numpy()
    nn = stops.norm_name.to_numpy()
    cands = []
    for i, j in t.query_pairs(oc["max_m"]):
        hi, hj = sdir[sids[i]]["headings"], sdir[sids[j]]["headings"]
        if not hi or not hj:
            continue
        diff = angdiff(hi[0], hj[0])
        if diff < oc["min_heading_diff_deg"]:
            continue
        sim = 1.0 if nn[i] == nn[j] else difflib.SequenceMatcher(None, nn[i], nn[j]).ratio()
        if sim < oc["min_name_similarity"]:
            continue
        d = float(np.hypot(*(xy[i] - xy[j])))
        cands.append((d, i, j, sim, diff))
    cands.sort()
    used, pairs = set(), []
    for d, i, j, sim, diff in cands:
        if i in used or j in used:
            continue
        used |= {i, j}
        pairs.append({"pair_id": f"P{len(pairs) + 1:05d}", "s1": i, "s2": j, "distance_m": round(d, 1),
                      "name_similarity": round(sim, 3), "heading_difference_deg": round(float(diff), 1)})
    return pd.DataFrame(pairs)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--candidates", required=True, help="Phase 1.2A output folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "reconcile_config.json"))
    ap.add_argument("--charts-day", default=None, help="unused; kept for symmetry")
    a = ap.parse_args()
    t0 = time.time()
    cfg = json.load(open(a.config))
    for d in (a.gtfs_dir, a.candidates):
        if os.path.abspath(a.out).startswith(os.path.abspath(d)):
            sys.exit("output folder must not be inside an input folder")
    os.makedirs(os.path.join(a.out, "charts"), exist_ok=True)
    mc = cfg["matching"]

    # ---- sources
    gfiles = sorted(f for f in os.listdir(a.gtfs_dir) if f.endswith(".txt"))
    src = {"gtfs": {f: {"sha256_16": sha(os.path.join(a.gtfs_dir, f))[:16], "bytes": os.path.getsize(os.path.join(a.gtfs_dir, f))} for f in gfiles}}
    fi = pd.read_csv(os.path.join(a.gtfs_dir, "feed_info.txt"), dtype=str) if "feed_info.txt" in gfiles else None
    if fi is not None:
        src["feed_info"] = fi.to_dict("records")
    for f in ("candidate_stops.csv", "events_assigned.parquet", "summary.json"):
        src[f] = {"sha256_16": sha(os.path.join(a.candidates, f))[:16]}
    log("loading GTFS")
    stops, routes, trips, stt = load_gtfs(a.gtfs_dir, cfg)
    audit = audit_official(stops, None, cfg)
    log("timetable directions and serving routes")
    sdir = served_directions(stops, trips, stt)
    stops["served_headings"] = [";".join(str(h) for h in sdir[s]["headings"]) for s in stops.stop_id]
    stops["n_static_routes"] = [len(sdir[s]["routes"]) for s in stops.stop_id]
    stops["n_static_trips"] = [sdir[s]["n_trips"] for s in stops.stop_id]
    log("distance to own route shapes")
    stops["own_shape_distance_m"] = np.round(shape_distance(stops, a.gtfs_dir, sdir, cfg["shape_densify_m"]), 1)
    stops["far_from_own_shapes"] = stops.own_shape_distance_m > cfg["shape_far_m"]
    audit["far_from_own_route_shapes"] = int(stops.far_from_own_shapes.sum())
    audit["stops_without_heading"] = int((stops.served_headings == "").sum())

    # close stops and duplicates
    xy = stops[["x", "y"]].to_numpy()
    t = cKDTree(xy)
    nnd = t.query(xy, k=2)[0][:, 1]
    stops["nearest_official_stop_m"] = np.round(nnd, 1)
    audit["stops_with_another_within_10m"] = int((nnd < 10).sum())
    audit["stops_with_another_within_30m"] = int((nnd < 30).sum())
    sids = stops.stop_id.to_numpy()
    dup_rows = []
    for i, j in t.query_pairs(cfg["duplicates"]["very_close_m"]):
        hi, hj = sdir[sids[i]]["headings"], sdir[sids[j]]["headings"]
        same_dir = (not hi or not hj) or any(angdiff(p, q) <= mc["heading_tolerance_deg"] for p in hi for q in hj)
        dup_rows.append({"s1": i, "s2": j, "distance_m": round(float(np.hypot(*(xy[i] - xy[j]))), 1), "same_direction": bool(same_dir),
                         "same_name": stops.norm_name.iat[i] == stops.norm_name.iat[j]})
    dups = pd.DataFrame(dup_rows, columns=["s1", "s2", "distance_m", "same_direction", "same_name"])
    sus = dups[dups.same_direction] if len(dups) else dups
    stops["suspected_duplicate_of"] = ""
    for r in sus.itertuples():
        stops.iat[r.s1, stops.columns.get_loc("suspected_duplicate_of")] += sids[r.s2] + " "
        stops.iat[r.s2, stops.columns.get_loc("suspected_duplicate_of")] += sids[r.s1] + " "
    stops["suspected_duplicate_of"] = stops.suspected_duplicate_of.str.strip()
    audit["very_close_pairs_under_10m"] = int(len(dups))
    audit["very_close_pairs_same_direction"] = int(len(sus))
    var_rows = []
    for i, j in t.query_pairs(cfg["duplicates"]["name_variant_m"]):
        if stops.norm_name.iat[i] == stops.norm_name.iat[j] and stops.stop_name.iat[i] != stops.stop_name.iat[j]:
            var_rows.append((i, j))
    stops["name_variant_nearby"] = False
    for i, j in var_rows:
        stops.iat[i, stops.columns.get_loc("name_variant_nearby")] = True
        stops.iat[j, stops.columns.get_loc("name_variant_nearby")] = True
    audit["name_variant_pairs_within_300m"] = len(var_rows)

    # ---- GPS candidates
    log("loading GPS candidates")
    cand = pd.read_csv(os.path.join(a.candidates, "candidate_stops.csv"))
    cand["x"], cand["y"] = to_xy(cand.lat.to_numpy(), cand.lon.to_numpy())
    ev = pd.read_parquet(os.path.join(a.candidates, "events_assigned.parquet"), columns=["route_id", "cand"])
    ev = ev[ev.cand >= 0]
    rc = ev.groupby(["cand", "route_id"], observed=True).size()
    rc = rc[rc >= mc["candidate_route_min_events"]].reset_index()
    cand_routes = {int(c): set(g.route_id.astype(str)) for c, g in rc.groupby("cand")}
    del ev

    log("matching")
    pr = reconcile(stops, sdir, cand, cand_routes, cfg)
    cs = candidate_side(pr, cand, cfg)
    cand = cand.join(cs)

    # stop side: candidates assigned to each stop
    asg = cand[cand.assigned_stop.notna()].copy()
    asg["s"] = asg.assigned_stop.astype(int)
    asg["d"] = asg.nearest_eligible_m
    best = asg.sort_values(["s", "d"]).groupby("s").head(1).set_index("s")
    agg = asg.groupby("s").agg(gps_candidates=("candidate_id", "size"), gps_events=("n_events", "sum"),
                                gps_buses_max=("n_buses", "max"), gps_days_max=("n_days", "max"))
    passenger = cfg["passenger_classes"]
    bp = asg[asg["class"].isin(passenger)].sort_values(["s", "d"]).groupby("s").head(1).set_index("s")
    n = len(stops)
    near_any = pr[pr.d <= mc["search_radius_m"]].sort_values(["s", "d"]).groupby("s").head(1).set_index("s")
    stops["nearest_any_candidate_m"] = np.round(near_any.d.reindex(range(n)).to_numpy(), 1)
    stops["candidates_within_search"] = pr[pr.d <= mc["search_radius_m"]].groupby("s").size().reindex(range(n)).fillna(0).astype(int).to_numpy()
    stops["eligible_candidates_within_plausible"] = pr[pr.eligible & (pr.d <= mc["plausible_m"])].groupby("s").size().reindex(range(n)).fillna(0).astype(int).to_numpy()
    for col, src_col in [("best_candidate_id", "candidate_id"), ("best_candidate_class", "class"), ("best_candidate_confidence", "confidence"),
                         ("best_candidate_m", "d"), ("best_candidate_route_overlap", "route_overlap"), ("best_candidate_events", "n_events"),
                         ("best_candidate_buses", "n_buses"), ("best_candidate_route_ids", "n_route_ids"), ("best_candidate_days", "n_days"),
                         ("best_candidate_spread_m", "spread_m"), ("best_candidate_heading", "approach_heading_deg"), ("best_candidate_competing", "competing")]:
        stops[col] = best[src_col].reindex(range(n)).to_numpy()
    stops["best_candidate_m"] = stops.best_candidate_m.round(1)
    stops["passenger_candidate_m"] = np.round(bp.d.reindex(range(n)).to_numpy(), 1)
    for col in ["gps_candidates", "gps_events", "gps_buses_max", "gps_days_max"]:
        stops[col] = agg[col].reindex(range(n)).fillna(0).astype(int).to_numpy()

    # evidence category
    unc = set(cfg["uncertain_classes"])
    has = stops.best_candidate_id.notna()
    strong = has & (stops.best_candidate_m <= mc["strong_m"]) & ~stops.best_candidate_class.isin(unc) & (stops.best_candidate_days >= mc["supported_min_days"])
    stops["gps_evidence"] = np.select([strong, has], ["supported", "weak"], "none")
    stops["gps_evidence_type"] = np.select(
        [~has, stops.best_candidate_class.isin(passenger), stops.best_candidate_class.isin(unc)],
        ["no assigned candidate", "passenger-type stopping (possible passenger stop)", "uncertain stopping evidence"],
        "other stopping behaviour (" + stops.best_candidate_class.fillna("").str.replace("likely ", "") + ")")
    stops["ambiguous_match"] = stops.best_candidate_competing.fillna(False).astype(bool)

    # misplaced: no evidence within plausible, and either far from own route shapes or a strong unclaimed candidate 60-200 m away
    mp = cfg["misplaced"]
    pool = pr.merge(cand[["candidate_id", "class", "n_days", "assigned_stop", "lat", "lon"]], left_on="c", right_index=True)
    pool = pool[pool.eligible & pool["class"].isin(mp["candidate_classes"]) & (pool.n_days >= mp["min_candidate_days"]) &
                pool.d.between(mp["min_shift_m"], mp["search_m"]) & pool.assigned_stop.isna()]
    reloc = pool.sort_values(["s", "d"]).groupby("s").head(1).set_index("s")
    no_ev = stops.gps_evidence == "none"
    stops["proposed_lat"] = np.where(no_ev, reloc.lat.reindex(range(n)).to_numpy(), np.nan)
    stops["proposed_lon"] = np.where(no_ev, reloc.lon.reindex(range(n)).to_numpy(), np.nan)
    stops["proposed_from_candidate"] = np.where(no_ev, reloc.candidate_id.reindex(range(n)).to_numpy(), None)
    stops["proposed_shift_m"] = np.where(no_ev, np.round(reloc.d.reindex(range(n)).to_numpy(), 1), np.nan)
    stops["potentially_misplaced"] = no_ev & (stops.proposed_lat.notna() | stops.far_from_own_shapes)
    stops["proposal_reason"] = np.where(stops.proposed_lat.notna(),
                                        "no GPS stopping within 60 m in the served direction; an unmatched passenger-type stopping place on the same routes lies "
                                        + stops.proposed_shift_m.astype(str) + " m away", "")
    stops.loc[stops.proposed_lat.isna(), ["proposed_lat", "proposed_lon"]] = np.nan

    # opposite-side pairs
    pairs = opposite_pairs(stops, sdir, cfg)
    stops["opposite_pair_id"] = ""
    stops["opposite_stop_id"] = ""
    rbase = routes.set_index("route_id").route_short_name.str.upper().str.replace(r"(UP|DOWN|DWON)\s*$", "", regex=True).str.strip()
    gps_opp, base_shared = [], []
    for r in pairs.itertuples():
        for p, q in ((r.s1, r.s2), (r.s2, r.s1)):
            stops.iat[p, stops.columns.get_loc("opposite_pair_id")] = r.pair_id
            stops.iat[p, stops.columns.get_loc("opposite_stop_id")] = sids[q]
        h1, h2 = stops.best_candidate_heading.iat[r.s1], stops.best_candidate_heading.iat[r.s2]
        gps_opp.append(bool(np.isfinite(h1) and np.isfinite(h2) and angdiff(h1, h2) >= cfg["opposite_pairs"]["min_heading_diff_deg"]))
        b1 = {rbase.get(x) for x in sdir[sids[r.s1]]["routes"]}
        b2 = {rbase.get(x) for x in sdir[sids[r.s2]]["routes"]}
        base_shared.append(len((b1 & b2) - {None}))
    if len(pairs):
        pairs["gps_directions_opposite"] = gps_opp
        pairs["shared_route_numbers"] = base_shared
        pairs["stop_id_1"], pairs["stop_id_2"] = sids[pairs.s1], sids[pairs.s2]
        pairs["name_1"], pairs["name_2"] = stops.stop_name.to_numpy()[pairs.s1], stops.stop_name.to_numpy()[pairs.s2]
        pairs["pair_confidence"] = np.where((pairs.name_similarity == 1) & (pairs.shared_route_numbers > 0), "high", "medium")
        stops["opposite_pair_confidence"] = pairs.set_index("pair_id").pair_confidence.reindex(stops.opposite_pair_id).fillna("").to_numpy()
    else:
        stops["opposite_pair_confidence"] = ""

    # primary category and review status
    dupflag = stops.suspected_duplicate_of != ""
    cat = np.select([stops.potentially_misplaced, stops.ambiguous_match | dupflag, stops.gps_evidence == "supported", stops.gps_evidence == "weak"],
                    ["6 potentially misplaced official stop", "7 ambiguous match requiring manual review", "1 official stop supported by GPS evidence",
                     "2 official stop with weak GPS evidence"], "3 official stop with no observed GPS evidence")
    stops["reconciliation_category"] = cat
    flags = []
    for r in stops.itertuples():
        f = []
        if r.outside_bbox: f.append("outside Delhi NCR box (interstate route?)")
        if r.low_precision: f.append(f"coordinate given to only {r.coord_decimals} decimals")
        if r.far_from_own_shapes: f.append(f"{r.own_shape_distance_m:.0f} m from its own routes' official paths")
        if r.suspected_duplicate_of: f.append(f"within {cfg['duplicates']['very_close_m']} m of stop(s) {r.suspected_duplicate_of} serving the same direction")
        if r.name_variant_nearby: f.append("a nearby stop has the same name spelled differently")
        if r.ambiguous_match: f.append("its GPS candidate is almost as close to another official stop")
        flags.append("; ".join(f))
    stops["flags"] = flags
    review = stops.reconciliation_category.str[0].isin(["6", "7"]) | stops.far_from_own_shapes | stops.low_precision
    stops["review_status"] = np.select([review, stops.gps_evidence == "supported", stops.gps_evidence == "weak"],
                                       ["pending manual review", "accepted automatically (GPS-supported, no flags)",
                                        "kept, weak GPS evidence (not reviewed)"], "kept, no GPS evidence observed (not invalid)")
    stops["canonical_stop_id"] = [f"BWS{k:05d}" for k in range(1, n + 1)]

    # ---- outputs
    keep = ["canonical_stop_id", "stop_id", "stop_code", "stop_name", "stop_lat", "stop_lon", "lat", "lon", "coord_decimals",
            "served_headings", "n_static_routes", "n_static_trips", "own_shape_distance_m", "nearest_official_stop_m",
            "opposite_pair_id", "opposite_stop_id", "opposite_pair_confidence",
            "reconciliation_category", "gps_evidence", "gps_evidence_type", "nearest_any_candidate_m", "candidates_within_search",
            "eligible_candidates_within_plausible", "best_candidate_id", "best_candidate_class", "best_candidate_confidence",
            "best_candidate_m", "best_candidate_route_overlap", "passenger_candidate_m", "gps_candidates", "gps_events",
            "gps_buses_max", "gps_days_max", "best_candidate_spread_m", "review_status", "flags",
            "proposed_lat", "proposed_lon", "proposed_shift_m", "proposed_from_candidate", "proposal_reason"]
    cl = stops[keep].rename(columns={"stop_id": "gtfs_stop_id", "stop_code": "gtfs_stop_code", "stop_lat": "gtfs_stop_lat_original",
                                     "stop_lon": "gtfs_stop_lon_original"})
    cl.insert(6, "parent_station", "")
    cl.insert(7, "location_type", "")
    cl["provenance"] = PROVENANCE
    cl["notes"] = np.where(cl.gps_evidence == "none",
                           "No GPS stopping place was assigned. Short stops (under about 45 s) are invisible at the 33 s reporting interval, so this does not mean the stop is unused.", "")
    cl.to_csv(os.path.join(a.out, "cleaned_stops.csv"), index=False)

    def clean(v):
        if isinstance(v, (bool, np.bool_)): return bool(v)
        if isinstance(v, np.integer): return int(v)
        if isinstance(v, (float, np.floating)): return None if np.isnan(v) else float(v)
        return v
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(r["lon"]), float(r["lat"])]},
         "properties": {k: clean(v) for k, v in r.items() if k not in ("lat", "lon")}} for r in cl.to_dict("records")]}
    json.dump(gj, open(os.path.join(a.out, "cleaned_stops.geojson"), "w"))

    # reconciliation table: official rows + candidate rows
    ccat = np.select([cand.assigned_stop.notna() & cand.competing, cand.assigned_stop.notna()],
                     ["7 ambiguous: two official stops compete", "4 GPS candidate matched to an official stop"], "5 GPS candidate with no official match")
    cand["reconciliation_category"] = ccat
    cand["candidate_group"] = np.select([cand["class"].isin(passenger), cand["class"].isin(unc)], ["passenger-type", "uncertain"], "other stopping behaviour")
    cand["nearest_any_stop_id"] = np.where(cand.nearest_any_stop.notna(), sids[cand.nearest_any_stop.fillna(0).astype(int)], "")
    cand["matched_stop_id"] = np.where(cand.assigned_stop.notna(), sids[cand.assigned_stop.fillna(0).astype(int)], "")
    cand["competing_stop_id"] = np.where(cand.competing.fillna(False), sids[cand.second_eligible_stop.fillna(0).astype(int)], "")
    cand["plausible"] = cand.nearest_eligible_m <= mc["plausible_m"]
    orows = cl[["gtfs_stop_id", "stop_name", "lat", "lon", "reconciliation_category", "gps_evidence", "gps_evidence_type", "nearest_any_candidate_m",
                "candidates_within_search", "best_candidate_id", "best_candidate_class", "best_candidate_m", "best_candidate_route_overlap",
                "gps_events", "gps_buses_max", "gps_days_max", "best_candidate_spread_m"]].copy()
    orows.insert(0, "record_type", "official_stop")
    crows = cand[["candidate_id", "class", "confidence", "lat", "lon", "reconciliation_category", "candidate_group", "nearest_any_stop_id",
                  "nearest_any_stop_m", "matched_stop_id", "nearest_eligible_m", "route_overlap", "plausible", "competing_stop_id",
                  "n_eligible_stops_plausible", "unmatched_reason", "n_events", "n_buses", "n_route_ids", "n_days", "spread_m"]].copy()
    crows.insert(0, "record_type", "gps_candidate")
    rec = pd.concat([orows, crows], ignore_index=True)
    rec.to_csv(os.path.join(a.out, "stop_reconciliation.csv"), index=False)

    # manual review list
    pw = cfg["review_priority"]
    wt = np.log10(1 + stops.n_static_trips.to_numpy())
    rv = []
    def add(kind, s_idx, extra, base):
        r = stops.iloc[s_idx]
        rv.append({"case_type": kind, "priority_score": round(base * (1 + wt[s_idx]), 2), "gtfs_stop_id": r.stop_id,
                   "canonical_stop_id": f"BWS{s_idx + 1:05d}", "stop_name": r.stop_name, "lat": r.lat, "lon": r.lon,
                   "n_static_trips": int(r.n_static_trips), "map_link": osm(r.lat, r.lon), **extra})
    for s in np.flatnonzero(stops.potentially_misplaced):
        r = stops.iloc[s]
        add("potentially misplaced official stop", s, {"related": r.proposed_from_candidate or "", "detail": (r.proposal_reason or r["flags"]),
            "proposed_lat": r.proposed_lat, "proposed_lon": r.proposed_lon}, pw["misplaced"])
    for s in np.flatnonzero(stops.ambiguous_match & ~stops.potentially_misplaced):
        r = stops.iloc[s]
        add("ambiguous match", s, {"related": r.best_candidate_id, "detail": r["flags"]}, pw["ambiguous"])
    for row in sus.itertuples() if len(sus) else []:
        add("suspected duplicate stop", row.s1, {"related": sids[row.s2], "detail": f"{row.distance_m} m apart, same served direction, "
            + ("same name" if row.same_name else "different names: " + stops.stop_name.iat[row.s1] + " / " + stops.stop_name.iat[row.s2])}, pw["suspected_duplicate"])
    for s in np.flatnonzero((stops.gps_evidence == "none") & ~stops.potentially_misplaced):
        add("official stop without observed GPS evidence", s, {"related": "", "detail": f"nearest candidate of any kind {stops.nearest_any_candidate_m.iat[s]} m"}, pw["no_gps_evidence"])
    for r in pairs.itertuples() if len(pairs) else []:
        add("possible opposite-direction pair", r.s1, {"related": r.stop_id_2, "detail": f"{r.distance_m} m apart, headings differ {r.heading_difference_deg} deg, names "
            + ("identical" if r.name_similarity == 1 else f"similar ({r.name_similarity})") + f", {r.shared_route_numbers} shared route numbers, GPS directions opposite: {r.gps_directions_opposite}"}, pw["opposite_pair"])
    um = cand[(cand.reconciliation_category.str.startswith("5")) & (cand.candidate_group == "passenger-type")]
    for r in um.itertuples():
        rv.append({"case_type": "GPS candidate without official match", "priority_score": round(pw["unmatched_candidate"] * (1 + np.log10(1 + r.n_events)), 2),
                   "gtfs_stop_id": "", "canonical_stop_id": "", "stop_name": "", "lat": r.lat, "lon": r.lon, "n_static_trips": 0,
                   "map_link": osm(r.lat, r.lon), "related": r.candidate_id,
                   "detail": f"{r.unmatched_reason}; {r.n_events} stop events, {r.n_buses} buses, {r.n_days} days; nearest official stop of any direction "
                             + (f"{r.nearest_any_stop_m:.0f} m" if np.isfinite(r.nearest_any_stop_m) else "over 100 m")})
    review_df = pd.DataFrame(rv).sort_values("priority_score", ascending=False).reset_index(drop=True)
    q = review_df.priority_score.rank(pct=True, ascending=False)
    review_df.insert(0, "priority", np.select([q <= 0.2, q <= 0.6], ["P1", "P2"], "P3"))
    review_df["review_status"] = "pending"
    review_df.to_csv(os.path.join(a.out, "manual_review_stops.csv"), index=False)
    if len(pairs):
        pairs.drop(columns=["s1", "s2"]).to_csv(os.path.join(a.out, "opposite_direction_pairs.csv"), index=False)

    # ---- validation
    gj2 = json.load(open(os.path.join(a.out, "cleaned_stops.geojson")))
    gj_ids = [f["properties"]["gtfs_stop_id"] for f in gj2["features"]]
    gj_xy = np.array([f["geometry"]["coordinates"] for f in gj2["features"]])
    src_stops = pd.read_csv(os.path.join(a.gtfs_dir, "stops.txt"), dtype=str)
    paired = cl[cl.opposite_pair_id != ""]
    val = {
        "canonical_ids_unique": bool(cl.canonical_stop_id.is_unique),
        "coordinates_valid": bool(cl.lat.between(-90, 90).all() and cl.lon.between(-180, 180).all() and cl[["lat", "lon"]].notna().all().all()),
        "every_gtfs_stop_traceable": bool(set(cl.gtfs_stop_id) == set(src_stops.stop_id) and cl.gtfs_stop_id.is_unique),
        "no_official_record_deleted": int(len(cl)) == int(len(src_stops)),
        "original_values_unchanged": bool((cl.set_index("gtfs_stop_id")[["stop_name", "gtfs_stop_lat_original", "gtfs_stop_lon_original"]]
                                           .values == src_stops.set_index("stop_id").loc[cl.gtfs_stop_id][["stop_name", "stop_lat", "stop_lon"]].values).all()),
        "opposite_pairs_kept_separate": bool(paired.gtfs_stop_id.is_unique and (paired.groupby("opposite_pair_id").size() == 2).all()),
        "every_proposal_explained": bool((cl.proposed_lat.isna() | (cl.proposal_reason.str.len() > 0)).all()),
        "every_ambiguous_case_in_review_list": bool(set(cl.gtfs_stop_id[cl.reconciliation_category.str.startswith("7")])
                                                    <= set(review_df.gtfs_stop_id) | set(review_df.related)),
        "csv_and_geojson_agree": bool(gj_ids == cl.gtfs_stop_id.tolist() and np.allclose(gj_xy, cl[["lon", "lat"]].to_numpy())),
        "source_files_unchanged": all(sha(os.path.join(a.gtfs_dir, f))[:16] == src["gtfs"][f]["sha256_16"] for f in gfiles),
    }
    json.dump(val, open(os.path.join(a.out, "validation.json"), "w"), indent=1)
    log(f"validation: {val}")

    # ---- summary
    by_class = cand.groupby("class").apply(lambda g: pd.Series({
        "candidates": len(g), "matched": int(g.assigned_stop.notna().sum()),
        "within_strong_m": int((g.nearest_eligible_m <= mc["strong_m"]).sum())}), include_groups=False)
    summary = {"sources": src, "official_stop_audit": audit,
               "official_categories": stops.reconciliation_category.value_counts().sort_index().to_dict(),
               "gps_evidence": stops.gps_evidence.value_counts().to_dict(),
               "gps_evidence_type": stops.gps_evidence_type.value_counts().to_dict(),
               "review_status": stops.review_status.value_counts().to_dict(),
               "candidate_categories": cand.reconciliation_category.value_counts().to_dict(),
               "unmatched_passenger_reasons": cand[cand.reconciliation_category.str.startswith("5") & cand["class"].isin(passenger)]
                   .unmatched_reason.value_counts().to_dict(),
               "official_misplaced_basis": {"far_from_own_shapes": int((stops.potentially_misplaced & stops.far_from_own_shapes).sum()),
                                            "relocation_candidate": int((stops.potentially_misplaced & stops.proposed_lat.notna()).sum())},
               "supported_by_passenger_type": int(((stops.gps_evidence == "supported") & stops.best_candidate_class.isin(passenger)).sum()),
               "candidate_match_by_class": by_class.reset_index().to_dict("records"),
               "opposite_pairs": int(len(pairs)), "opposite_pairs_high": int((pairs.pair_confidence == "high").sum()) if len(pairs) else 0,
               "opposite_pairs_gps_confirmed": int(pairs.gps_directions_opposite.sum()) if len(pairs) else 0,
               "review_cases": review_df.case_type.value_counts().to_dict(),
               "review_priority": review_df.priority.value_counts().to_dict(),
               "validation": val, "config_sha256_16": sha(a.config)[:16],
               "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "duration_s": round(time.time() - t0, 1),
               "command": " ".join(sys.argv)}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    json.dump(audit, open(os.path.join(a.out, "official_stop_audit.json"), "w"), indent=1, default=str)
    log("charts")
    import reconcile_charts
    reconcile_charts.draw(stops, cand, pairs, review_df, cfg, a.out)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
