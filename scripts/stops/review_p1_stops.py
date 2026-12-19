"""BusWise Phase 1.2C: priority review of the P1 official-stop cases from Phase 1.2B.

Reads the Phase 1.2B outputs, the Phase 1.2A candidates and the official GTFS (all read only) and writes, to a new
folder:
  p1_priority_review.csv    one row per P1 official-stop case, with the evidence and the proposed decision
  stop_review_decisions.csv one row per official stop involved, with the original GTFS values, the decision and, only
                            for decision 3, a proposed coordinate (never applied)
  count_reconciliation.json the explanation of the count differences between the 1.2B outputs
  p1_review_map.html        interactive map of every case; charts/ overview and examples
Decisions (rules in review_config.json, applied in the order written below):
  1 Retain official stop unchanged
  2 Suspected duplicate - retain pending human confirmation
  3 Proposed coordinate correction - requires human confirmation
  4 Opposite-direction stop - retain as a separate stop
  5 Ambiguous - retain unchanged pending additional evidence
  6 Insufficient evidence - retain unchanged
Nothing in the cleaned stop inventory is changed.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from discover_stops import to_xy, angdiff, log  # noqa: E402
from reconcile_stops import norm_name, osm, sha  # noqa: E402

DEC = {1: "Retain official stop unchanged",
       2: "Suspected duplicate - retain pending human confirmation",
       3: "Proposed coordinate correction - requires human confirmation",
       4: "Opposite-direction stop - retain as a separate stop",
       5: "Ambiguous - retain unchanged pending additional evidence",
       6: "Insufficient evidence - retain unchanged"}
PRECEDENCE = [2, 3, 5, 4, 6, 1]
P1_TYPES = ["potentially misplaced official stop", "ambiguous match", "suspected duplicate stop"]


def heads(s):
    return [float(v) for v in str(s).split(";") if v not in ("", "nan")]


def min_hdiff(stop_heads, h):
    if not stop_heads or not np.isfinite(h):
        return np.nan
    return float(min(angdiff(x, h) for x in stop_heads))


def relation(h1, h2):
    if not h1 or not h2:
        return "unknown"
    d = min(angdiff(a, b) for a in h1 for b in h2)
    dmax = max(angdiff(a, b) for a in h1 for b in h2)
    if d <= 60:
        return "same direction"
    if dmax >= 120:
        return "opposite direction"
    return "crossing"


def seg_dist(px, py, xy):
    """distance from a point to a polyline"""
    a, b = xy[:-1], xy[1:]
    ab = b - a
    t = np.clip(((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
    q = a + ab * t[:, None]
    return float(np.hypot(px - q[:, 0], py - q[:, 1]).min())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reconcile", required=True, help="Phase 1.2B output folder")
    ap.add_argument("--candidates", required=True, help="Phase 1.2A output folder")
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "review_config.json"))
    ap.add_argument("--priorities", default="P1", help="comma list of review priorities to take (default P1, as in Phase 1.2C)")
    ap.add_argument("--case-types", default=",".join(P1_TYPES), help="comma list of case types to take (default: the three P1 official-stop types)")
    a = ap.parse_args()
    t0 = time.time()
    cfg = json.load(open(a.config))
    for d in (a.reconcile, a.candidates, a.gtfs_dir):
        if os.path.abspath(a.out).startswith(os.path.abspath(d)):
            sys.exit("output folder must not be inside an input folder")
    os.makedirs(os.path.join(a.out, "charts"), exist_ok=True)
    R = a.reconcile
    in_hash = {f: sha(os.path.join(R, f))[:16] for f in ["cleaned_stops.csv", "cleaned_stops.geojson", "stop_reconciliation.csv",
                                                          "manual_review_stops.csv", "opposite_direction_pairs.csv"]}

    # ---- inputs
    log("loading Phase 1.2B outputs")
    cl = pd.read_csv(os.path.join(R, "cleaned_stops.csv"), dtype={"gtfs_stop_id": str, "gtfs_stop_lat_original": str,
                                                                   "gtfs_stop_lon_original": str, "opposite_stop_id": str})
    cl["x"], cl["y"] = to_xy(cl.lat.to_numpy(), cl.lon.to_numpy())
    cl["h"] = cl.served_headings.map(heads)
    cl["nn"] = cl.stop_name.map(norm_name)
    S = cl.set_index("gtfs_stop_id", drop=False)
    rv = pd.read_csv(os.path.join(R, "manual_review_stops.csv"), dtype={"gtfs_stop_id": str, "related": str})
    pairs = pd.read_csv(os.path.join(R, "opposite_direction_pairs.csv"), dtype={"stop_id_1": str, "stop_id_2": str})
    rec = pd.read_csv(os.path.join(R, "stop_reconciliation.csv"), dtype=str, low_memory=False)
    rc = rec[rec.record_type == "gps_candidate"].set_index("candidate_id")
    log("loading Phase 1.2A candidates")
    cand = pd.read_csv(os.path.join(a.candidates, "candidate_stops.csv"))
    cand["x"], cand["y"] = to_xy(cand.lat.to_numpy(), cand.lon.to_numpy())
    cand["matched_stop_id"] = rc.matched_stop_id.reindex(cand.candidate_id).fillna("").to_numpy()
    cand["competing_stop_id"] = rc.competing_stop_id.reindex(cand.candidate_id).fillna("").to_numpy()
    C = cand.set_index("candidate_id", drop=False)
    ev = pd.read_parquet(os.path.join(a.candidates, "events_assigned.parquet"), columns=["route_id", "cand"])
    ev = ev[ev.cand >= 0]
    rcount = ev.groupby(["cand", "route_id"], observed=True).size()
    rcount = rcount[rcount >= cfg["eligible"]["candidate_route_min_events"]].reset_index()
    cand_routes = {int(c): set(g.route_id.astype(str)) for c, g in rcount.groupby("cand")}
    del ev
    log("loading GTFS")
    trips = pd.read_csv(os.path.join(a.gtfs_dir, "trips.txt"), dtype=str, usecols=["route_id", "trip_id", "shape_id"])
    routes = pd.read_csv(os.path.join(a.gtfs_dir, "routes.txt"), dtype=str)
    rname = routes.set_index("route_id").route_short_name
    stt = pd.read_csv(os.path.join(a.gtfs_dir, "stop_times.txt"), dtype=str, usecols=["trip_id", "stop_id"])
    stt = stt.merge(trips, on="trip_id")

    # ---- P1 scope
    p1 = rv[rv.priority.isin(a.priorities.split(",")) & rv.case_type.isin(a.case_types.split(","))].copy().reset_index(drop=True)
    p1.insert(0, "case_id", [f"R{i + 1:03d}" for i in range(len(p1))])
    involved = set(p1.gtfs_stop_id) | set(p1.related[p1.case_type == "suspected duplicate stop"])
    sub = stt[stt.stop_id.isin(involved)]
    stop_routes = sub.groupby("stop_id").route_id.agg(set).to_dict()
    stop_shapes = sub.groupby("stop_id").shape_id.agg(set).to_dict()
    sh = pd.read_csv(os.path.join(a.gtfs_dir, "shapes.txt"), dtype={"shape_id": str})
    need = set().union(*stop_shapes.values())
    sh = sh[sh.shape_id.isin(need)].sort_values(["shape_id", "shape_pt_sequence"])
    shape_xy = {}
    for k, g in sh.groupby("shape_id"):
        gx, gy = to_xy(g.shape_pt_lat.to_numpy(), g.shape_pt_lon.to_numpy())
        shape_xy[k] = (np.column_stack([gx, gy]), g[["shape_pt_lat", "shape_pt_lon"]].to_numpy())
    ctree = cKDTree(cand[["x", "y"]].to_numpy())
    stree = cKDTree(cl[["x", "y"]].to_numpy())
    E = cfg["eligible"]

    def cand_eval(sid, ci):
        s, c = S.loc[sid], cand.iloc[ci]
        d = float(np.hypot(s.x - c.x, s.y - c.y))
        hd = min_hdiff(s.h, c.approach_heading_deg)
        comp = (not s.h) or (not np.isfinite(c.approach_heading_deg)) or hd <= E["heading_tolerance_deg"]
        cr = cand_routes.get(ci, set())
        ov = len(stop_routes.get(sid, set()) & cr)
        return {"d": d, "hd": hd, "compatible": comp, "overlap": ov, "eligible": d <= E["search_m"] and comp and ov >= E["min_route_overlap"],
                "share_stop_routes_seen": ov / max(1, len(stop_routes.get(sid, set()))), "share_cand_routes_static": ov / max(1, len(cr))}

    def nearby_stops(sid, r):
        s = S.loc[sid]
        out = []
        for j in stree.query_ball_point([s.x, s.y], r):
            o = cl.iloc[j]
            if o.gtfs_stop_id == sid:
                continue
            out.append({"id": o.gtfs_stop_id, "name": o.stop_name, "d": float(np.hypot(s.x - o.x, s.y - o.y)),
                        "relation": relation(s.h, o.h), "same_name": o.nn == s.nn})
        return sorted(out, key=lambda z: z["d"])

    def own_path_distance(sid, x, y):
        ds = [seg_dist(x, y, shape_xy[k][0]) for k in stop_shapes.get(sid, ()) if k in shape_xy and len(shape_xy[k][0]) > 1]
        return round(min(ds), 1) if ds else np.nan

    def describe(sid):
        s = S.loc[sid]
        ns = nearby_stops(sid, cfg["nearby_stop_radius_m"])
        js = ctree.query_ball_point([s.x, s.y], cfg["context_radius_m"])
        ce = [(j, cand_eval(sid, j)) for j in js]
        rn = sorted({str(rname.get(r, r)) for r in stop_routes.get(sid, set())})
        return s, ns, ce, rn

    # ---- per case
    log(f"reviewing {len(p1)} cases")
    PC = cfg["proposal"]
    rows, stop_case = [], defaultdict(list)
    mapcases = []
    for case in p1.itertuples():
        sid = case.gtfs_stop_id
        s, ns, ce, rn = describe(sid)
        el60 = [(j, e) for j, e in ce if e["eligible"] and e["d"] <= cfg["shadow_m"]]
        opp_id = s.opposite_stop_id if isinstance(s.opposite_stop_id, str) else ""
        r = {"case_id": case.case_id, "case_type": case.case_type, "priority_score": case.priority_score, "gtfs_stop_id": sid,
             "canonical_stop_id": s.canonical_stop_id, "stop_name": s.stop_name,
             "gtfs_lat_original": s.gtfs_stop_lat_original, "gtfs_lon_original": s.gtfs_stop_lon_original,
             "coord_decimals": s.coord_decimals, "timetable_directions_deg": s.served_headings,
             "n_static_routes": s.n_static_routes, "static_route_names": " ".join(rn[:15]) + (" ..." if len(rn) > 15 else ""),
             "n_static_trips": s.n_static_trips, "distance_to_own_route_paths_m": s.own_shape_distance_m,
             "gps_evidence_1_2b": s.gps_evidence, "category_1_2b": s.reconciliation_category,
             "opposite_pair_id": s.opposite_pair_id if isinstance(s.opposite_pair_id, str) else "",
             "opposite_stop": f"{opp_id} {S.loc[opp_id].stop_name}" if opp_id else "",
             "opposite_stop_m": round(float(np.hypot(s.x - S.loc[opp_id].x, s.y - S.loc[opp_id].y)), 1) if opp_id else np.nan,
             "nearby_official_stops_150m": len(ns),
             "nearest_official_stops": "; ".join(f"{z['id']} {z['name']} ({z['d']:.0f} m, {z['relation']})" for z in ns[:4]),
             "gps_candidates_within_200m": len(ce),
             "eligible_gps_candidates_within_60m": len(el60),
             "map_link": osm(s.lat, s.lon)}
        ev_id = ""
        failed = []
        # evidence candidate and related stop for each case type
        if case.case_type == "potentially misplaced official stop":
            ev_id = s.proposed_from_candidate if isinstance(s.proposed_from_candidate, str) else ""
        elif case.case_type == "ambiguous match":
            ev_id = s.best_candidate_id
        rel = ""
        if case.case_type == "suspected duplicate stop":
            rel = case.related
        elif case.case_type == "ambiguous match" and ev_id:
            rel = C.loc[ev_id].competing_stop_id
            if rel == sid:
                rel = C.loc[ev_id].matched_stop_id
        if rel:
            o = S.loc[rel]
            r.update({"related_stop_id": rel, "related_stop_name": o.stop_name,
                      "related_stop_m": round(float(np.hypot(s.x - o.x, s.y - o.y)), 1),
                      "related_same_name": o.nn == s.nn, "related_direction": relation(s.h, o.h),
                      "related_is_opposite_partner": rel == opp_id,
                      "related_shared_static_routes": len(stop_routes.get(sid, set()) & stop_routes.get(rel, set())),
                      "related_n_static_trips": o.n_static_trips, "related_gps_evidence": o.gps_evidence})
        if ev_id:
            c = C.loc[ev_id]
            ci = int(ev_id[1:])
            e = cand_eval(sid, ci)
            r.update({"evidence_candidate_id": ev_id, "candidate_class": c["class"], "candidate_confidence": c.confidence,
                      "candidate_lat": c.lat, "candidate_lon": c.lon, "candidate_distance_m": round(e["d"], 1),
                      "candidate_events": c.n_events, "candidate_buses": c.n_buses, "candidate_route_ids": c.n_route_ids,
                      "candidate_days": c.n_days, "candidate_median_dwell_s": c.median_duration_s,
                      "candidate_approach_deg": c.approach_heading_deg, "approach_vs_timetable_deg": round(e["hd"], 1) if np.isfinite(e["hd"]) else np.nan,
                      "shared_route_ids": e["overlap"], "share_of_stop_routes_seen_at_candidate": round(e["share_stop_routes_seen"], 2),
                      "candidate_top_route_ids": c.top_route_ids, "candidate_map_link": osm(c.lat, c.lon)})

        # ---- decision rules
        if case.case_type == "suspected duplicate stop":
            dec = 2
            o = S.loc[rel]
            why = (f"{r['related_stop_m']} m from stop {rel} serving the same direction; names "
                   + ("identical" if r["related_same_name"] else f"differ ({s.stop_name} / {o.stop_name})")
                   + f"; {r['related_shared_static_routes']} shared static route IDs; "
                   + f"{s.n_static_trips} and {o.n_static_trips} timetable trips. Both kept until a person confirms.")
        elif case.case_type == "ambiguous match":
            own = [(j, e) for j, e in ce if e["eligible"] and e["d"] <= cfg["own_evidence_m"]
                   and cand.iloc[j].n_days >= cfg["own_evidence_min_days"] and not str(cand.iloc[j]["class"]).startswith("uncertain")
                   and cand.iloc[j].candidate_id != ev_id and cand.iloc[j].matched_stop_id == sid and cand.iloc[j].competing_stop_id == ""]
            r["own_unshared_gps_evidence_within_30m"] = len(own)
            if rel and r["related_is_opposite_partner"]:
                dec, why = 4, f"the competing stop {rel} is its opposite-direction partner; both kept as separate stops"
            elif rel and r["related_same_name"] and r["related_stop_m"] <= cfg["duplicate_same_name_max_m"] and r["related_direction"] == "same direction":
                dec, why = 2, f"the competing stop {rel} has the same name, is {r['related_stop_m']} m away and serves the same direction: possible duplicate"
            elif own:
                dec, why = 1, (f"GPS candidate {ev_id} is shared with stop {rel} ({r.get('related_stop_m', '?')} m away), but the stop has "
                               f"{len(own)} other GPS stopping place(s) of its own within {cfg['own_evidence_m']} m in its direction")
            else:
                dec, why = 5, (f"its only nearby GPS evidence ({ev_id}, {r.get('candidate_distance_m')} m) is almost equally close to stop {rel} "
                               f"({r.get('related_stop_name', '')}, {r.get('related_stop_m', '?')} m away); cannot tell which stop it supports")
        else:  # potentially misplaced
            px = py = np.nan
            if not ev_id:
                dec, why = 6, (f"flagged only because it lies {s.own_shape_distance_m} m from its routes' official paths; no GPS stopping place "
                               f"in its direction to propose a location from")
            else:
                c = C.loc[ev_id]
                px, py = c.x, c.y
                r["proposed_lat"], r["proposed_lon"], r["proposed_shift_m"] = c.lat, c.lon, round(r["candidate_distance_m"], 1)
                r["proposed_point_to_own_route_paths_m"] = own_path_distance(sid, px, py)
                at = []
                for j in stree.query_ball_point([px, py], cfg["conflicting_stop_at_proposal_m"]):
                    o = cl.iloc[j]
                    if o.gtfs_stop_id == sid:
                        continue
                    dd = float(np.hypot(px - o.x, py - o.y))
                    hd = min_hdiff(o.h, c.approach_heading_deg)
                    at.append((dd, o.gtfs_stop_id, o.stop_name, np.isfinite(hd) and hd <= E["heading_tolerance_deg"], o.gtfs_stop_id == opp_id))
                at.sort()
                same_dir_at = [z for z in at if z[3]]
                r["official_stops_within_60m_of_proposal"] = "; ".join(f"{z[1]} {z[2]} ({z[0]:.0f} m{', same direction' if z[3] else ''}{', opposite partner' if z[4] else ''})" for z in at[:4])
                alt = [(j, e) for j, e in ce if e["eligible"] and cand.iloc[j]["class"] == PC["candidate_class"] and cand.iloc[j].matched_stop_id == ""
                       and cand.iloc[j].n_days >= 10 and cand.iloc[j].candidate_id != ev_id and e["d"] >= cfg["shadow_m"]
                       and abs(e["d"] - r["candidate_distance_m"]) <= cfg["alternative_proposal_margin_m"]
                       and np.hypot(cand.iloc[j].x - px, cand.iloc[j].y - py) > cfg["alternative_proposal_separation_m"]]
                r["alternative_locations"] = "; ".join(f"{cand.iloc[j].candidate_id} ({e['d']:.0f} m)" for j, e in alt)
                if r["candidate_class"] != PC["candidate_class"]:
                    failed.append("candidate is not a possible passenger stop")
                if r["candidate_confidence"] not in PC["candidate_confidence"]:
                    failed.append(f"candidate confidence {r['candidate_confidence']}")
                if r["candidate_days"] < PC["min_days"]:
                    failed.append(f"seen on {r['candidate_days']} days (< {PC['min_days']})")
                if r["candidate_buses"] < PC["min_buses"]:
                    failed.append(f"{r['candidate_buses']} buses (< {PC['min_buses']})")
                if not (r["approach_vs_timetable_deg"] <= PC["max_heading_diff_deg"]):
                    failed.append(f"approach differs from timetable direction by {r['approach_vs_timetable_deg']} deg")
                if not (r["proposed_point_to_own_route_paths_m"] <= PC["max_distance_to_own_route_path_m"]):
                    failed.append(f"proposed point {r['proposed_point_to_own_route_paths_m']} m from the stop's own route paths")
                if r["share_of_stop_routes_seen_at_candidate"] < PC["min_share_of_stop_routes_seen"]:
                    failed.append(f"only {r['share_of_stop_routes_seen_at_candidate']:.0%} of the stop's routes seen there")
                if el60:
                    dec, why = 1, (f"buses do stop within {cfg['shadow_m']} m in its direction on its routes ({len(el60)} GPS place(s), "
                                   f"assigned in 1.2B to a closer neighbouring stop), so a move is not supported")
                elif same_dir_at:
                    z = same_dir_at[0]
                    dec, why = 5, f"the proposed location is {z[0]:.0f} m from another same-direction official stop ({z[1]} {z[2]}); the GPS place may belong to it"
                elif alt:
                    dec, why = 5, f"another unclaimed passenger-type GPS place is a similar distance away on the other side ({r['alternative_locations']}); cannot tell which is right"
                elif not failed:
                    dec = 3
                    why = (f"no GPS stopping within {cfg['shadow_m']} m in its direction; buses on {r['shared_route_ids']} of its route IDs "
                           f"({r['share_of_stop_routes_seen_at_candidate']:.0%} of them) stop {r['candidate_distance_m']} m away "
                           f"({r['candidate_events']} events, {r['candidate_buses']} buses, {r['candidate_days']} days, approach within "
                           f"{r['approach_vs_timetable_deg']} deg), on its own route path ({r['proposed_point_to_own_route_paths_m']} m)")
                    if at and at[0][4]:
                        why += f"; the proposed point is {at[0][0]:.0f} m from its opposite-direction partner, which stays a separate stop"
                    if s.coord_decimals <= 3:
                        why += f"; official coordinate has only {s.coord_decimals} decimals"
                else:
                    dec, why = 6, "a possible location exists but the evidence is not strong enough: " + "; ".join(failed)
        r["proposal_criteria_not_met"] = "; ".join(failed)
        r["decision_code"], r["decision"], r["reason"] = dec, DEC[dec], why
        rows.append(r)
        stop_case[sid].append((case.case_id, dec, why))
        if case.case_type == "suspected duplicate stop":
            stop_case[rel].append((case.case_id, dec, f"partner of {sid} in a suspected duplicate pair: " + why))
        # map data
        js = ctree.query_ball_point([s.x, s.y], cfg["context_radius_m"] + 60)
        nss = nearby_stops(sid, cfg["context_radius_m"] + 60)
        lines, seen = [], set()
        for k in sorted(stop_shapes.get(sid, ())):
            if k not in shape_xy:
                continue
            xy, ll = shape_xy[k]
            m = np.hypot(xy[:, 0] - s.x, xy[:, 1] - s.y) <= cfg["route_context_radius_m"]
            if m.sum() < 2:
                continue
            seg = np.round(ll[m].astype(float), 5)
            key = (seg[0, 0], seg[0, 1], seg[-1, 0], seg[-1, 1])
            if key in seen:
                continue
            seen.add(key)
            lines.append(seg.tolist())
            if len(lines) >= 8:
                break
        mapcases.append({"id": case.case_id, "type": case.case_type, "dec": dec, "decl": DEC[dec], "why": why, "p": case.priority_score,
                         "stop": [sid, s.stop_name, s.lat, s.lon, s.h, int(s.n_static_trips)],
                         "rel": rel,
                         "others": [[z["id"], S.loc[z["id"]].stop_name, S.loc[z["id"]].lat, S.loc[z["id"]].lon, S.loc[z["id"]].h,
                                     z["relation"], z["id"] == opp_id] for z in nss],
                         "cands": [[cand.iloc[j].candidate_id, round(cand.iloc[j].lat, 6), round(cand.iloc[j].lon, 6), cand.iloc[j]["class"],
                                    None if not np.isfinite(cand.iloc[j].approach_heading_deg) else round(float(cand.iloc[j].approach_heading_deg)),
                                    int(cand.iloc[j].n_days), int(cand.iloc[j].n_events), int(cand.iloc[j].n_buses),
                                    bool(cand_eval(sid, j)["eligible"]), cand.iloc[j].candidate_id == ev_id] for j in js],
                         "prop": [r["proposed_lat"], r["proposed_lon"]] if dec == 3 else None,
                         "lines": lines})

    rev = pd.DataFrame(rows)
    order = ["case_id", "case_type", "priority_score", "decision_code", "decision", "reason", "gtfs_stop_id", "canonical_stop_id", "stop_name",
             "gtfs_lat_original", "gtfs_lon_original", "proposed_lat", "proposed_lon", "proposed_shift_m", "proposal_criteria_not_met"]
    rev = rev[order + [c for c in rev.columns if c not in order]]
    rev.to_csv(os.path.join(a.out, "p1_priority_review.csv"), index=False)

    # ---- per-stop decisions
    drows = []
    for sid, lst in stop_case.items():
        codes = [d for _, d, _ in lst]
        dec = next(p for p in PRECEDENCE if p in codes)
        s = S.loc[sid]
        case_r = rev[rev.gtfs_stop_id == sid]
        prop = case_r[case_r.decision_code == 3]
        d = {"canonical_stop_id": s.canonical_stop_id, "gtfs_stop_id": sid, "gtfs_stop_code": s.gtfs_stop_code, "stop_name": s.stop_name,
             "gtfs_lat_original": s.gtfs_stop_lat_original, "gtfs_lon_original": s.gtfs_stop_lon_original,
             "cases": " ".join(c for c, _, _ in lst), "decision_code": dec, "decision": DEC[dec],
             "reason": " | ".join(w for _, dd, w in lst if dd == dec),
             "other_case_findings": " | ".join(f"{DEC[dd]}: {w}" for _, dd, w in lst if dd != dec),
             "n_static_trips": s.n_static_trips, "gps_evidence_1_2b": s.gps_evidence,
             "opposite_pair_id": s.opposite_pair_id if isinstance(s.opposite_pair_id, str) else "",
             "proposed_lat": np.nan, "proposed_lon": np.nan, "proposed_shift_m": np.nan, "proposal_source_candidate": "",
             "change_proposed": dec == 3, "requires_human_confirmation": dec in (2, 3, 5),
             "approval_status": "awaiting approval" if dec in (2, 3, 5) else "no change proposed",
             "map_link": osm(s.lat, s.lon)}
        if dec == 3 and len(prop):
            p = prop.iloc[0]
            d.update({"proposed_lat": p.proposed_lat, "proposed_lon": p.proposed_lon, "proposed_shift_m": p.proposed_shift_m,
                      "proposal_source_candidate": p.evidence_candidate_id})
        drows.append(d)
    dec_df = pd.DataFrame(drows).sort_values(["decision_code", "n_static_trips"], ascending=[True, False])
    dec_df.to_csv(os.path.join(a.out, "stop_review_decisions.csv"), index=False)

    # ---- count reconciliation (1.2B outputs, unchanged)
    cat = cl.reconciliation_category.str[0]
    fl = cl["flags"].fillna("")
    amb = set(cl.gtfs_stop_id[fl.str.contains("almost as close")])
    dc = rv[rv.case_type == "suspected duplicate stop"]
    dup = set(dc.gtfs_stop_id) | set(dc.related)
    mis = set(cl.gtfs_stop_id[cat == "6"])
    c7 = set(cl.gtfs_stop_id[cat == "7"])
    none = set(cl.gtfs_stop_id[cl.gps_evidence == "none"])
    recon = {
        "ambiguous_category_stops": len(c7),
        "ambiguous_match_review_rows (one per stop)": int((rv.case_type == "ambiguous match").sum()),
        "suspected_duplicate_review_rows (one per pair)": int(len(dc)),
        "stops_in_duplicate_pairs": len(dup), "duplicate_pair_stops_in_misplaced_category": len(dup & mis),
        "stops_both_ambiguous_match_and_duplicate": len((amb & dup) - mis),
        "check_94_plus_40_minus_20_equals_category_7": len(amb - mis) + len(dup - mis) - len((amb & dup) - mis) == len(c7),
        "category_3_no_evidence": int((cat == "3").sum()),
        "no_evidence_review_rows": int((rv.case_type == "official stop without observed GPS evidence").sum()),
        "no_evidence_stops_not_misplaced": len(none - mis), "no_evidence_stops_in_category_7": len(none & c7),
        "opposite_pairs_rows": int(len(pairs)), "opposite_pair_ids_unique": int(pairs.pair_id.nunique()),
        "stops_in_pairs": len(set(pairs.stop_id_1) | set(pairs.stop_id_2)),
        "stops_with_pair_id_in_cleaned_stops": int(cl.opposite_pair_id.notna().sum()),
        "p1_official_stop_cases": int(len(p1)), "p1_cases_by_type": p1.case_type.value_counts().to_dict(),
        "misplaced_cases_by_priority": rv[rv.case_type == P1_TYPES[0]].priority.value_counts().to_dict(),
    }
    json.dump(recon, open(os.path.join(a.out, "count_reconciliation.json"), "w"), indent=1)

    summary = {"inputs_sha256_16": in_hash, "inputs_unchanged": all(sha(os.path.join(R, f))[:16] == v for f, v in in_hash.items()),
               "cases": int(len(rev)), "stops": int(len(dec_df)),
               "case_decisions": rev.groupby(["case_type", "decision"]).size().rename("n").reset_index().to_dict("records"),
               "stop_decisions": dec_df.decision.value_counts().to_dict(),
               "config_sha256_16": sha(a.config)[:16], "duration_s": round(time.time() - t0, 1), "command": " ".join(sys.argv)}
    json.dump(summary, open(os.path.join(a.out, "review_run.json"), "w"), indent=1, default=str)
    log("map and charts")
    import review_map
    review_map.build(mapcases, rev, dec_df, cl, cand, a.out)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
