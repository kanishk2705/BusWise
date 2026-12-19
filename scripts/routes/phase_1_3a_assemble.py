"""BusWise Phase 1.3A: assemble the deliverables from the reconstruction work folder.

Writes to --out: route_id_reconciliation.csv, reconstructed_route_paths.geojson, reconstructed_stop_sequences.csv,
route_reconstruction_metrics.csv, route_reconstruction_exceptions.csv, evidence/ (route_path_bins.parquet,
route_runs.parquet, segmentation_breaks.csv), charts/, phase_1_3a_checks.json, fingerprints.json
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stops"))
import phase_1_3a as P  # noqa: E402
from discover_stops import to_xy, to_latlon, log  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fingerprints(src):
    return {k: {os.path.relpath(p, d): sha(p) for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isfile(p)}
            for k, d in src.items()}


def rdp(xy, eps):
    """Ramer-Douglas-Peucker simplification (iterative)."""
    n = len(xy)
    if n < 3:
        return xy
    keep = np.zeros(n, bool)
    keep[[0, -1]] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = xy[a], xy[b]
        seg = q - p
        L = np.hypot(*seg)
        pts = xy[a + 1:b]
        d = np.abs(seg[0] * (pts[:, 1] - p[1]) - seg[1] * (pts[:, 0] - p[0])) / L if L > 0 else np.hypot(*(pts - p).T)
        i = int(np.argmax(d))
        if d[i] > eps:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return xy[keep]


def lonlat(xy):
    lat, lon = to_latlon(xy[:, 0], xy[:, 1])
    return [[round(float(o), 6), round(float(a), 6)] for o, a in zip(lon, lat)]


def base_name(n):
    return re.sub(r"(UP|DOWN|DWON|DN)\s*$", "", str(n).upper().replace(" ", ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "phase_1_3a_config.json"))
    ap.add_argument("--sources", required=True, help="JSON file mapping source name -> folder, fingerprinted before and after")
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    SRC = json.load(open(a.sources))
    fp_before = fingerprints(SRC)
    os.makedirs(os.path.join(a.out, "evidence"), exist_ok=True)
    rd = lambda pat: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.work, "buckets", pat)))], ignore_index=True)
    M, STP, BINS, RUNS = rd("metrics_b*.parquet"), rd("stops_b*.parquet"), rd("bins_b*.parquet"), rd("runs_b*.parquet")
    RS = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.work, "segments", "runs_*.parquet")))], ignore_index=True)
    inv = pd.read_csv(a.inventory, dtype={"gtfs_stop_id": str, "physical_stop_group_id": str, "excluded_pair_id": str}, float_precision="round_trip")
    routes, trips, pats, shapes = P.load_static(a.gtfs_dir, inv)
    R = routes.set_index("route_id")
    # live-only route IDs whose longest GPS run was too short to serve as a reference carry no confidence from the
    # reconstruct stage: they are insufficient evidence by definition
    M["confidence"] = M.confidence.fillna("insufficient_evidence")
    log(f"loaded: {len(M)} routes, {len(STP):,} stop rows, {len(BINS):,} bins, {len(RUNS):,} runs")

    # ---------------------------------------------------------------- route ID reconciliation
    live = RS.groupby("route_id").agg(live_points=("n", "sum"), live_buses=("vehicle_id", "nunique"), live_days=("date", "nunique"),
                                      first_date=("date", "min"), last_date=("date", "max"), live_trip_ids=("trip_id", "nunique"), live_runs=("run", "size"))
    trips["hhmm"] = trips.trip_id.str.extract(r"_(\d\d)_(\d\d)$").apply(lambda r: int(r[0]) * 60 + int(r[1]) if pd.notna(r[0]) else np.nan, axis=1)
    sched = {r: np.sort(g.dropna().to_numpy()) for r, g in trips.groupby("route_id").hhmm}
    lt = RS.drop_duplicates(["route_id", "trip_id"])[["route_id", "trip_id"]].copy()
    tm = lt.trip_id.str.extract(r"_(\d+)_(\d+)$").astype(float)
    lt["start_min"] = tm[0] * 60 + tm[1]
    keys = set(trips.route_id + "_" + (trips.hhmm // 60).astype("Int64").astype(str) + "_" + (trips.hhmm % 60).astype("Int64").astype(str))

    def off(row):
        s = sched.get(row.route_id)
        if s is None or not len(s) or np.isnan(row.start_min):
            return np.nan
        d = np.abs(s - row.start_min)
        return float(np.minimum(d, 1440 - d).min())
    lt["sched_offset_min"] = lt.apply(off, axis=1)
    lt["exact"] = lt.trip_id.isin(keys)
    tstats = lt.groupby("route_id").agg(live_trips_exact_static_start=("exact", "mean"), live_trip_median_offset_to_schedule_min=("sched_offset_min", "median"))
    # suggestions for live-only routes: share of their observed path bins within 50 m of each static route's shapes
    step = cfg["route_match"]["candidate_densify_m"]
    sv, sr = [], []
    shape_routes = trips.groupby("shape_id").route_id.agg(lambda s: sorted(set(s))).to_dict()
    for k, xy in shapes.items():
        d = P.densify(xy, step)
        sv.append(d)
        sr += [k] * len(d)
    sv = np.vstack(sv)
    sr = np.array(sr)
    gtree = cKDTree(sv)
    sugg = {}
    for rid in M.route_id[~M.has_static.astype(bool)]:
        b = BINS[(BINS.route_id == rid) & BINS.supported]
        if not len(b):
            continue
        hits = gtree.query_ball_point(np.column_stack([b.mx, b.my]), cfg["route_match"]["near_m"])
        tally = {}
        for h in hits:
            for r_ in {r for s in set(sr[h]) for r in shape_routes.get(s, [])}:
                tally[r_] = tally.get(r_, 0) + 1
        if tally:
            best = sorted(tally.items(), key=lambda z: (-z[1], len(z[0]), z[0]))       # deterministic tie-break
            sugg[rid] = (best[0][0], best[0][1] / len(b), sum(1 for _, c in best if c / len(b) >= 0.8))
    rows = []
    allids = sorted(set(live.index) | set(R.index), key=lambda s: (len(s), s))
    Mi = M.set_index("route_id")
    names = R.route_short_name.map(base_name)
    partners = {r: sorted(set(names[names == names[r]].index) - {r}) for r in R.index}
    for rid in allids:
        inl, ins = rid in live.index, rid in R.index
        m = Mi.loc[rid] if rid in Mi.index else None
        row = {"live_route_id": rid if inl else "", "static_route_id": rid if (inl and ins) or (not inl and ins) else ""}
        if inl and ins:
            share = m["share_within_50m_of_own_shapes"] if m is not None else np.nan
            dirc = m["direction_consistency"] if m is not None else np.nan
            conf = ("high" if share >= cfg["route_match"]["high_share"] and (pd.isna(dirc) or dirc >= 0.8) else
                    "medium" if share >= cfg["route_match"]["medium_share"] else "low")
            row.update({"match_status": "matched_exact_id", "match_confidence": conf,
                        "match_evidence": f"identical route_id; {share:.0%} of GPS points within 50 m of the route's GTFS shapes; direction consistency {dirc if pd.isna(dirc) else round(dirc, 2)}"})
        elif inl:
            s = sugg.get(rid)
            row.update({"match_status": "unmatched_live_only", "match_confidence": "none",
                        "match_evidence": "route_id not in GTFS v32 routes.txt; not forced onto a static route",
                        "suggested_static_candidate": s[0] if s else "", "suggested_candidate_path_share": round(s[1], 3) if s else np.nan,
                        "static_routes_covering_80pct": s[2] if s else 0,
                        "unmatched_reason": ("live ID appeared from 23 Nov onward and is absent from GTFS v32" if live.loc[rid, "first_date"] >= "2026-11-23"
                                             else "live ID absent from GTFS v32")})
        else:
            row.update({"match_status": "static_only_unobserved", "match_confidence": "none", "match_evidence": "in GTFS v32 but no GPS positions in the collected data"})
        if ins:
            row.update({"route_short_name": R.route_short_name[rid], "agency_id": R.agency_id[rid], "route_desc": R.route_desc.get(rid, ""),
                        "opposite_direction_route_ids": " ".join(partners.get(rid, [])),
                        "gtfs_shape_ids": " ".join(sorted(set(trips.shape_id[trips.route_id == rid]))),
                        "gtfs_patterns": int((pats.route_id == rid).sum()), "gtfs_trips": int((trips.route_id == rid).sum())})
        if inl:
            row.update(live.loc[rid].to_dict())
            if rid in tstats.index:
                row.update(tstats.loc[rid].to_dict())
        if m is not None:
            row.update({"reconstruction_confidence": m["confidence"], "reference_line": m.get("reference", "")})
        rows.append(row)
    REC = pd.DataFrame(rows)
    REC.to_csv(os.path.join(a.out, "route_id_reconciliation.csv"), index=False)

    # ---------------------------------------------------------------- metrics
    C = cfg["confidence"]
    def why_not(r):
        if r.confidence == "high":
            return ""
        nxt = {"medium": "high", "low": "medium", "insufficient_evidence": "low"}[r.confidence]
        if not r.has_static and nxt in ("high", "medium"):
            return "live-only route: no GTFS stop sequence to validate (capped at low)"
        t, fails = C[nxt], []
        chk = [("days", "days", ">="), ("buses", "buses", ">="), ("trips", "trips", ">="), ("coverage", "path_coverage", ">="),
               ("direction", "direction_consistency", ">="), ("stop_order", "stop_order_consistency", ">="), ("stops_on_path", "stops_on_path_share", ">="),
               ("shape_dev_median_m", "shape_dev_median_m", "<=")]
        for k, col, op in chk:
            if k in t:
                v = r.get(col)
                if pd.isna(v) or (v < t[k] if op == ">=" else v > t[k]):
                    fails.append(f"{col} {('n/a' if pd.isna(v) else round(float(v), 3))} vs {op}{t[k]}")
        return f"below {nxt}: " + "; ".join(fails)
    M["confidence_limiting_factors"] = M.apply(why_not, axis=1)
    M["route_short_name"] = M.route_id.map(R.route_short_name)
    M["match_status"] = M.route_id.map(REC.set_index(REC.live_route_id.where(REC.live_route_id != "", REC.static_route_id)).match_status)
    first = ["route_id", "route_short_name", "match_status", "confidence", "confidence_limiting_factors", "has_static", "reference", "reference_length_m",
             "n_points", "buses", "days", "runs", "trips", "full_trips", "partial_trips", "reverse_runs", "mixed_runs", "off_path_runs", "short_runs",
             "direction_consistency", "path_coverage", "projected_share", "off_reference_points", "shape_dev_median_m", "shape_dev_p90_m",
             "share_within_50m_of_own_shapes", "static_patterns", "scheduled_stops_primary", "scheduled_stop_rows_all", "stops_with_gps_passage",
             "stops_with_stopping_evidence", "stops_without_gps_support", "stop_order_consistency", "stops_on_path_share", "order_conflicts",
             "off_route_stops", "loop_or_repeat_pattern"]
    M = M[[c for c in first if c in M.columns] + [c for c in M.columns if c not in first]]
    M = M.sort_values("route_id", key=lambda s: s.str.len() * 10 ** 6 + pd.to_numeric(s, errors="coerce").fillna(0))
    M.to_csv(os.path.join(a.out, "route_reconstruction_metrics.csv"), index=False)

    # ---------------------------------------------------------------- stop sequences
    I = inv.set_index("gtfs_stop_id")
    keep_inv = ["canonical_stop_id", "stop_name", "working_lat", "working_lon", "working_coordinate_source", "coordinate_decision",
                "physical_stop_group_id", "excluded_pair_id", "review_flag_1_2d", "gps_evidence_1_2b", "served_headings"]
    S = STP.join(I[keep_inv], on="gtfs_stop_id")
    S["route_confidence"] = S.route_id.map(Mi.confidence)
    S["route_short_name"] = S.route_id.map(R.route_short_name)
    order = ["route_id", "route_short_name", "pattern_id", "shape_id", "pattern_trip_kinds", "pattern_n_trips", "scheduled_order", "stop_sequence",
             "gtfs_stop_id", "canonical_stop_id", "stop_name", "working_lat", "working_lon", "working_coordinate_source", "visit_occurrence", "is_terminal",
             "measure_on_reference_m", "observed_order_rank", "offset_to_reference_m", "offset_to_observed_path_m", "gps_points_near",
             "gps_buses_near_max", "stopping_events", "stop_support_status", "route_order_status", "heading_check", "route_confidence",
             "coordinate_decision", "physical_stop_group_id", "excluded_pair_id", "review_flag_1_2d", "gps_evidence_1_2b", "served_headings"]
    S = S[order].sort_values(["route_id", "pattern_id", "scheduled_order"], key=lambda s: s if s.name != "route_id" else s.str.len() * 10 ** 6 + pd.to_numeric(s, errors="coerce").fillna(0))
    S.to_csv(os.path.join(a.out, "reconstructed_stop_sequences.csv"), index=False)

    # ---------------------------------------------------------------- GeoJSON paths
    eps = cfg["path"]["output_simplify_m"]
    feats = []
    for rid, b in BINS.groupby("route_id", sort=False):
        b = b.sort_values("bin")
        m = Mi.loc[rid]
        props = {"route_id": rid, "route_short_name": R.route_short_name.get(rid, ""), "directional_pattern_id": f"{rid}|gps",
                 "gtfs_pattern_ids": " ".join(sorted(S.pattern_id[S.route_id == rid].unique())) if m.has_static else "",
                 "match_status": m.get("match_status", ""), "confidence": m.confidence, "reference": m.reference,
                 "path_coverage": round(float(m.path_coverage), 4), "trips": int(m.trips), "buses": int(m.buses), "days": int(m.days)}
        s = b[b.supported]
        parts = []
        if len(s):
            cut = np.flatnonzero(np.diff(s.bin.to_numpy()) > cfg["path"]["gap_bins_to_split"])
            for seg in np.split(np.arange(len(s)), cut + 1):
                if len(seg) >= 2:
                    parts.append(lonlat(rdp(s[["mx", "my"]].to_numpy()[seg], eps)))
        if parts:
            feats.append({"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": parts},
                          "properties": {**props, "layer": "observed_gps_path", "parts": len(parts)}})
        w = rdp(b[["work_x", "work_y"]].to_numpy(), eps)
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": lonlat(w)},
                      "properties": {**props, "layer": "reconciled_working_path", "share_of_bins_from_gps": round(float(b.supported.mean()), 4)}})
    json.dump({"type": "FeatureCollection", "name": "BusWise Phase 1.3A reconstructed route paths",
               "description": "observed_gps_path: median GPS position per 25 m slice where >=3 points from >=2 buses; reconciled_working_path: observed path, gaps filled from the reference line (flagged by share_of_bins_from_gps). Static GTFS shapes are not included; see shapes.txt.",
               "features": feats}, open(os.path.join(a.out, "reconstructed_route_paths.geojson"), "w"), separators=(",", ":"))

    # ---------------------------------------------------------------- exceptions
    ex = []
    def add(kind, sev, rid, ident, detail):
        ex.append({"exception_type": kind, "severity": sev, "route_id": rid, "item_id": ident, "detail": detail})
    for r in REC[REC.match_status == "unmatched_live_only"].itertuples():
        add("unmatched_live_route_id", "investigate", r.live_route_id, r.live_route_id,
            f"{r.unmatched_reason}; {int(r.live_points):,} points, {int(r.live_buses)} buses, {int(r.live_days)} days; best spatial candidate "
            f"{r.suggested_static_candidate or 'none'} ({r.suggested_candidate_path_share if pd.notna(r.suggested_candidate_path_share) else 0:.0%} of path), "
            f"{int(r.static_routes_covering_80pct)} static routes cover >=80% of its path (suggestion only)")
    for r in REC[REC.match_status == "static_only_unobserved"].itertuples():
        add("static_route_not_observed", "info", r.static_route_id, r.static_route_id, f"GTFS route {r.route_short_name} has no GPS positions; stops kept with status route_not_observed")
    for r in REC[(REC.match_status == "matched_exact_id") & (REC.match_confidence == "low")].itertuples():
        add("low_spatial_agreement", "investigate", r.live_route_id, r.live_route_id, r.match_evidence)
    for r in M[M.confidence == "insufficient_evidence"].itertuples():
        add("insufficient_evidence_route", "info", r.route_id, r.route_id, r.confidence_limiting_factors)
    for r in M[(M.off_path_runs.fillna(0) > 0) | (M.off_reference_points.fillna(0) > 0)].itertuples():
        add("unmatched_gps_segments", "info", r.route_id, r.route_id,
            f"{int(r.off_path_runs)} runs mostly away from the reference line; {int(r.off_reference_points):,} points ({1 - r.projected_share:.1%}) not projected within 100 m")
    for r in M[M.reverse_runs.fillna(0) > 0].itertuples():
        add("reverse_direction_runs", "investigate", r.route_id, r.route_id, f"{int(r.reverse_runs)} runs travel against the route's direction under this route_id")
    for st, kind, sev in [("order_conflict", "stop_order_conflict", "investigate"), ("off_route", "stop_off_route", "investigate")]:
        for r in S[S.route_order_status == st].itertuples():
            add(kind, sev, r.route_id, f"{r.pattern_id}#{r.scheduled_order}", f"stop {r.gtfs_stop_id} {r.stop_name}: {st}, {r.offset_to_reference_m} m from reference; coordinate {r.working_coordinate_source}")
    for r in S[S.stop_support_status == "off_observed_path"].itertuples():
        add("stop_off_observed_path", "investigate", r.route_id, f"{r.pattern_id}#{r.scheduled_order}",
            f"stop {r.gtfs_stop_id} {r.stop_name}: buses on this route pass the area but {r.offset_to_observed_path_m} m away (possible skip, diversion or misplaced stop)")
    for r in S[S.heading_check == "heading_mismatch"].itertuples():
        add("stop_heading_mismatch", "info", r.route_id, f"{r.pattern_id}#{r.scheduled_order}", f"stop {r.gtfs_stop_id}: timetable direction of the stop does not match the route path nearby")
    EX = pd.DataFrame(ex)
    EX.to_csv(os.path.join(a.out, "route_reconstruction_exceptions.csv"), index=False)

    # ---------------------------------------------------------------- evidence
    BINS.to_parquet(os.path.join(a.out, "evidence", "route_path_bins.parquet"), index=False)
    RU = RUNS.merge(RS[["run", "vehicle_id", "trip_id", "date", "t0", "t1", "start_reason"]], on="run", how="left")
    RU.to_parquet(os.path.join(a.out, "evidence", "route_runs.parquet"), index=False)
    brk = RS.groupby("start_reason").size().rename("runs_started").reset_index()
    brk.to_csv(os.path.join(a.out, "evidence", "segmentation_breaks.csv"), index=False)

    # ---------------------------------------------------------------- checks
    chk = {}
    chk["no_duplicate_pattern_order"] = bool(not S.duplicated(["pattern_id", "scheduled_order"]).any() and not S.duplicated(["pattern_id", "stop_sequence"]).any())
    chk["scheduled_order_contiguous"] = bool(S.groupby("pattern_id").scheduled_order.apply(lambda s: list(s) == list(range(1, len(s) + 1))).all())
    chk["all_stops_in_inventory"] = bool(S.gtfs_stop_id.isin(I.index).all())
    chk["working_coords_equal_inventory"] = bool((S.working_lat.to_numpy() == I.loc[S.gtfs_stop_id, "working_lat"].to_numpy()).all())
    chk["pattern_single_route"] = bool(S.groupby("pattern_id").route_id.nunique().max() == 1)
    gtfs_seq = pats.assign(pid=None)
    chk["patterns_equal_gtfs_count"] = int(S.pattern_id.nunique()) == int(len(pats))
    chk["stop_rows_equal_gtfs"] = int(len(S)) == int(pats.stops.map(len).sum())
    chk["unmatched_live_ids"] = int((REC.match_status == "unmatched_live_only").sum())
    chk["matched_live_ids"] = int((REC.match_status == "matched_exact_id").sum())
    chk["static_only"] = int((REC.match_status == "static_only_unobserved").sum())
    chk["confidence_counts"] = M.confidence.value_counts().to_dict()
    chk["confidence_counts_static"] = M[M.has_static.astype(bool)].confidence.value_counts().to_dict()
    chk["support_counts"] = S.stop_support_status.value_counts().to_dict()
    chk["order_counts"] = S.route_order_status.value_counts().to_dict()
    chk["run_classes"] = RUNS.run_class.value_counts().to_dict()
    chk["segmentation_breaks"] = brk.set_index("start_reason").runs_started.to_dict()
    chk["exceptions"] = EX.exception_type.value_counts().to_dict()
    fp_after = fingerprints(SRC)
    chk["sources_unchanged"] = fp_before == fp_after
    json.dump({"before": fp_before, "after": fp_after, "unchanged": fp_before == fp_after}, open(os.path.join(a.out, "fingerprints.json"), "w"), indent=1)
    json.dump(chk, open(os.path.join(a.out, "phase_1_3a_checks.json"), "w"), indent=1, default=str)
    log(json.dumps(chk, default=str)[:3000])
    if not a.no_charts:
        import phase_1_3a_charts
        phase_1_3a_charts.draw(a.work, a.out, M, S, BINS, RUNS, REC, shapes, trips, R, cfg)


if __name__ == "__main__":
    main()
