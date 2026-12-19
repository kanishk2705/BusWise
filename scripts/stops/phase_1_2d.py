"""BusWise Phase 1.2D: validate the proposed coordinate corrections, review the P2 misplaced stops, group suspected
duplicates and prepare a review-ready stop inventory for Phase 1.3.

Read only: GTFS v32, Phase 1.2A candidates, Phase 1.2B and Phase 1.2C outputs. SHA-256 fingerprints of every source
file are recorded before and after the run. Nothing is applied: proposed coordinates, groups and decisions are kept
beside the official values and wait for approval.

Outputs (new folder):
  coordinate_correction_validation.csv, coordinate_correction_spotcheck.csv, coordinate_correction_spotcheck_map.html,
  p2_misplaced_review.csv, physical_stop_groups.csv, stop_inventory_phase_1_3_proposed.csv, fingerprints.json,
  phase_1_2d_run.json
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from discover_stops import to_xy, angdiff, log  # noqa: E402
from reconcile_stops import sha  # noqa: E402
from review_p1_stops import heads, min_hdiff  # noqa: E402
import review_map  # noqa: E402

CFG = {
    "caution": {"order_conflict_major_share": 0.5, "partner_near_proposal_m": 25, "terminal_like_share": 0.2,
                "same_dir_stop_near_proposal_m": 100, "route_share_low": 0.6, "buses_low": 40, "days_low": 18,
                "shift_large_m": 150, "heading_diff_high_deg": 20},
    "spotcheck": {"size": 17, "top_trips": 6, "largest_shift": 2, "lowest_route_share": 2, "lowest_buses": 2, "near_other_stops": 2},
}
P2_LABEL = {1: "Retain official coordinates", 3: "Potential correction requiring human confirmation",
            5: "Ambiguous", 6: "Insufficient evidence"}


def fingerprints(dirs):
    out = {}
    for k, d in dirs.items():
        files = sorted(p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True) if os.path.isfile(p))
        out[k] = {os.path.relpath(p, d): sha(p) for p in files}
    return out


def project(xy, cum, px, py):
    """measure along a polyline of the point nearest to (px, py), and the offset from it"""
    a, b = xy[:-1], xy[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-9)
    t = np.clip(((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / L2, 0, 1)
    q = a + ab * t[:, None]
    d = np.hypot(px - q[:, 0], py - q[:, 1])
    i = int(np.argmin(d))
    return cum[i] + t[i] * np.sqrt(L2[i]), float(d[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--candidates", required=True, help="Phase 1.2A output folder")
    ap.add_argument("--reconcile", required=True, help="Phase 1.2B output folder")
    ap.add_argument("--review", required=True, help="Phase 1.2C output folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="scratch folder for the P2 review run")
    a = ap.parse_args()
    t0 = time.time()
    srcdirs = {"gtfs": a.gtfs_dir, "phase_1_2b": a.reconcile, "phase_1_2c": a.review}
    fp_before = fingerprints(srcdirs)
    fp_before["phase_1_2a"] = {f: sha(os.path.join(a.candidates, f)) for f in ["candidate_stops.csv", "events_assigned.parquet"]}
    os.makedirs(a.out, exist_ok=True)
    C = CFG["caution"]

    # ---- inputs
    log("loading inputs")
    cl = pd.read_csv(os.path.join(a.reconcile, "cleaned_stops.csv"), dtype={"gtfs_stop_id": str, "gtfs_stop_lat_original": str,
                                                                          "gtfs_stop_lon_original": str, "opposite_stop_id": str})
    cl["x"], cl["y"] = to_xy(cl.lat.to_numpy(), cl.lon.to_numpy())
    cl["h"] = cl.served_headings.map(heads)
    S = cl.set_index("gtfs_stop_id", drop=False)
    rev = pd.read_csv(os.path.join(a.review, "p1_priority_review.csv"), dtype={"gtfs_stop_id": str, "related_stop_id": str})
    dd = pd.read_csv(os.path.join(a.review, "stop_review_decisions.csv"), dtype={"gtfs_stop_id": str})
    cand = pd.read_csv(os.path.join(a.candidates, "candidate_stops.csv")).set_index("candidate_id", drop=False)
    stree = cKDTree(cl[["x", "y"]].to_numpy())

    # ---- P2 misplaced: same rules, run by the Phase 1.2C script into a scratch folder
    log("P2 misplaced review (Phase 1.2C rules, unchanged)")
    p2dir = os.path.join(a.work, "p2_run")
    r = subprocess.run([sys.executable, os.path.join(HERE, "review_p1_stops.py"), "--reconcile", a.reconcile, "--candidates", a.candidates,
                        "--gtfs-dir", a.gtfs_dir, "--out", p2dir, "--priorities", "P2", "--case-types", "potentially misplaced official stop"],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    p2 = pd.read_csv(os.path.join(p2dir, "p1_priority_review.csv"), dtype={"gtfs_stop_id": str})
    p2["case_id"] = p2.case_id.str.replace("R", "P2-", regex=False)

    # ---- timetable patterns for order checks
    log("timetable patterns")
    props = rev[rev.decision_code == 3].copy()
    props["phase"] = "1.2C (P1)"
    p2p = p2[p2.decision_code == 3].copy()
    p2p["phase"] = "1.2D (P2)"
    allp = pd.concat([props, p2p], ignore_index=True)
    targets = set(allp.gtfs_stop_id)
    stt = pd.read_csv(os.path.join(a.gtfs_dir, "stop_times.txt"), dtype={"trip_id": str, "stop_id": str},
                      usecols=["trip_id", "stop_id", "stop_sequence"]).sort_values(["trip_id", "stop_sequence"], kind="stable")
    t = stt.trip_id.to_numpy()
    sid_arr = stt.stop_id.to_numpy()
    stt["prev"] = np.where(np.r_[False, t[1:] == t[:-1]], np.r_[[""], sid_arr[:-1]], "")
    stt["next"] = np.where(np.r_[t[:-1] == t[1:], False], np.r_[sid_arr[1:], [""]], "")
    sub = stt[stt.stop_id.isin(targets)]
    trips = pd.read_csv(os.path.join(a.gtfs_dir, "trips.txt"), dtype=str, usecols=["trip_id", "shape_id"])
    sub = sub.merge(trips, on="trip_id")
    pat = sub.groupby(["stop_id", "shape_id", "prev", "next"]).size().rename("trips").reset_index()
    sh = pd.read_csv(os.path.join(a.gtfs_dir, "shapes.txt"), dtype={"shape_id": str})
    sh = sh[sh.shape_id.isin(set(pat.shape_id))].sort_values(["shape_id", "shape_pt_sequence"])
    shapes = {}
    for k, g in sh.groupby("shape_id"):
        gx, gy = to_xy(g.shape_pt_lat.to_numpy(), g.shape_pt_lon.to_numpy())
        xy = np.column_stack([gx, gy])
        shapes[k] = (xy, np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])

    # ---- validation of each proposal
    log(f"validating {len(allp)} proposals")
    vrows = []
    for p in allp.itertuples():
        s = S.loc[p.gtfs_stop_id]
        c = cand.loc[p.evidence_candidate_id]
        cx, cy = to_xy(np.array([p.proposed_lat]), np.array([p.proposed_lon]))
        cx, cy = float(cx[0]), float(cy[0])
        # route order along each timetable pattern
        tot = conf = 0
        along, lateral = [], []
        detail = []
        for q in pat[pat.stop_id == p.gtfs_stop_id].itertuples():
            if q.shape_id not in shapes:
                continue
            xy, cum = shapes[q.shape_id]
            mo, _ = project(xy, cum, s.x, s.y)
            mp, off = project(xy, cum, cx, cy)
            lo = -np.inf if not q.prev else project(xy, cum, S.loc[q.prev].x, S.loc[q.prev].y)[0]
            hi = np.inf if not q.next else project(xy, cum, S.loc[q.next].x, S.loc[q.next].y)[0]
            ok = lo < mp < hi
            tot += q.trips
            if not ok:
                conf += q.trips
                detail.append(f"passes {'previous' if mp <= lo else 'next'} stop {q.prev if mp <= lo else q.next} on shape {q.shape_id}")
            along.append((q.trips, mp - mo))
            lateral.append((q.trips, off))
        w = np.array([z[0] for z in along], float)
        along_m = float(np.average([z[1] for z in along], weights=w)) if len(w) else np.nan
        lat_m = float(np.average([z[1] for z in lateral], weights=w)) if len(w) else np.nan
        conflict_share = conf / tot if tot else np.nan
        # official stops near the proposed point
        near = []
        for j in stree.query_ball_point([cx, cy], 200):
            o = cl.iloc[j]
            if o.gtfs_stop_id == p.gtfs_stop_id:
                continue
            hd = min_hdiff(o.h, c.approach_heading_deg)
            near.append((float(np.hypot(cx - o.x, cy - o.y)), o.gtfs_stop_id, o.stop_name, bool(np.isfinite(hd) and hd <= 60),
                         o.gtfs_stop_id == s.opposite_stop_id))
        near.sort()
        same_dir = [z for z in near if z[3]]
        partner_d = next((z[0] for z in near if z[4]), np.nan)
        if not np.isfinite(partner_d) and isinstance(s.opposite_stop_id, str):
            o = S.loc[s.opposite_stop_id]
            partner_d = float(np.hypot(cx - o.x, cy - o.y))
        terminal_share = float(max(c.share_trip_change, c.share_night_parked))
        major, minor = [], []
        if conflict_share > C["order_conflict_major_share"]:
            major.append(f"moves past a neighbouring stop on {conflict_share:.0%} of the stop's timetable trips ({'; '.join(sorted(set(detail))[:2])})")
        elif conflict_share > 0:
            minor.append(f"moves past a neighbouring stop on {conflict_share:.0%} of trips")
        if np.isfinite(partner_d) and partner_d <= C["partner_near_proposal_m"]:
            major.append(f"proposed point is {partner_d:.0f} m from the stop's opposite-direction partner")
        if terminal_share >= C["terminal_like_share"]:
            major.append(f"GPS place looks like a terminal or layover (trip changes or overnight parking in {terminal_share:.0%} of stops)")
        if same_dir and same_dir[0][0] <= C["same_dir_stop_near_proposal_m"]:
            minor.append(f"another same-direction official stop {same_dir[0][1]} {same_dir[0][2]} is {same_dir[0][0]:.0f} m from the proposed point")
        if p.share_of_stop_routes_seen_at_candidate < C["route_share_low"]:
            minor.append(f"only {p.share_of_stop_routes_seen_at_candidate:.0%} of the stop's routes seen there")
        if p.candidate_buses < C["buses_low"]:
            minor.append(f"{int(p.candidate_buses)} buses")
        if p.candidate_days < C["days_low"]:
            minor.append(f"{int(p.candidate_days)} days")
        if p.proposed_shift_m > C["shift_large_m"]:
            minor.append(f"large shift ({p.proposed_shift_m:.0f} m)")
        if p.approach_vs_timetable_deg > C["heading_diff_high_deg"]:
            minor.append(f"approach {p.approach_vs_timetable_deg:.0f} deg off timetable direction")
        level = "major" if major else ("minor" if minor else "none")
        vrows.append({
            "proposal_id": p.case_id, "source_phase": p.phase, "gtfs_stop_id": p.gtfs_stop_id, "canonical_stop_id": s.canonical_stop_id,
            "stop_name": s.stop_name, "official_lat_gtfs": s.gtfs_stop_lat_original, "official_lon_gtfs": s.gtfs_stop_lon_original,
            "official_coord_decimals": int(s.coord_decimals), "proposed_lat": p.proposed_lat, "proposed_lon": p.proposed_lon,
            "gps_candidate_id": p.evidence_candidate_id, "distance_moved_m": p.proposed_shift_m,
            "shift_along_route_m": round(along_m, 1), "proposed_offset_from_route_path_m": p.proposed_point_to_own_route_paths_m,
            "candidate_class": p.candidate_class, "candidate_confidence": p.candidate_confidence,
            "candidate_days": int(p.candidate_days), "candidate_buses": int(p.candidate_buses), "candidate_events": int(p.candidate_events),
            "candidate_median_dwell_s": p.candidate_median_dwell_s, "candidate_terminal_like_share": round(terminal_share, 2),
            "stop_static_route_ids": int(s.n_static_routes), "share_of_stop_routes_seen": p.share_of_stop_routes_seen_at_candidate,
            "approach_vs_timetable_deg": p.approach_vs_timetable_deg, "timetable_trips_affected": int(s.n_static_trips),
            "route_order_conflict_share": round(conflict_share, 3) if np.isfinite(conflict_share) else np.nan,
            "opposite_pair_id": s.opposite_pair_id if isinstance(s.opposite_pair_id, str) else "",
            "opposite_partner": f"{s.opposite_stop_id} {S.loc[s.opposite_stop_id].stop_name}" if isinstance(s.opposite_stop_id, str) else "",
            "opposite_partner_to_proposed_m": round(partner_d, 1) if np.isfinite(partner_d) else np.nan,
            "nearby_official_stops_at_original": p.nearest_official_stops,
            "official_stops_within_200m_of_proposed": "; ".join(f"{z[1]} {z[2]} ({z[0]:.0f} m{', same direction' if z[3] else ''}{', opposite partner' if z[4] else ''})" for z in near[:4]),
            "competing_gps_candidates": p.alternative_locations if isinstance(p.alternative_locations, str) else "",
            "caution_level": level, "major_cautions": "; ".join(major), "minor_cautions": "; ".join(minor),
            "phase_1_2c_reason": p.reason,
            "validation_outcome": {"none": "passes validation; still needs your approval",
                                   "minor": "passes with minor cautions; check on the map before approving",
                                   "major": "do not apply without a closer look (major caution)"}[level],
            "map_link_official": f"https://www.openstreetmap.org/?mlat={s.lat:.6f}&mlon={s.lon:.6f}#map=19/{s.lat:.6f}/{s.lon:.6f}",
            "map_link_proposed": f"https://www.openstreetmap.org/?mlat={p.proposed_lat:.6f}&mlon={p.proposed_lon:.6f}#map=19/{p.proposed_lat:.6f}/{p.proposed_lon:.6f}",
            "applied": False, "approval_status": "awaiting approval",
        })
    val = pd.DataFrame(vrows)
    vp1 = val[val.source_phase == "1.2C (P1)"].sort_values("timetable_trips_affected", ascending=False)
    vp1.to_csv(os.path.join(a.out, "coordinate_correction_validation.csv"), index=False)
    val.to_csv(os.path.join(a.work, "validation_all_proposals.csv"), index=False)  # P1 and P2 together, scratch copy (added for Phase 1.2E)

    # ---- spot-check sample of the 72
    log("spot-check selection")
    SC = CFG["spotcheck"]
    chosen, why = [], defaultdict(list)

    def pick(df, n, reason):
        k = 0
        for pid in df.proposal_id:
            if k >= n:
                break
            if pid in chosen:
                if reason not in why[pid]:
                    why[pid].append(reason + " (also)")
                continue
            chosen.append(pid)
            why[pid].append(reason)
            k += 1

    pick(vp1.sort_values("timetable_trips_affected", ascending=False), SC["top_trips"], "top-6 by timetable trips")
    pick(vp1.sort_values("distance_moved_m", ascending=False), SC["largest_shift"], "largest shift")
    pick(vp1.sort_values("share_of_stop_routes_seen"), SC["lowest_route_share"], "lowest route coverage")
    pick(vp1.sort_values("candidate_buses"), SC["lowest_buses"], "lowest bus count")
    near_df = vp1[(vp1.opposite_partner_to_proposed_m <= 60) | vp1.official_stops_within_200m_of_proposed.str.contains(r"\((?:[0-5]?\d) m", regex=True)]
    near_df = near_df.assign(_d=near_df.opposite_partner_to_proposed_m.fillna(999)).sort_values("_d")
    pick(near_df, SC["near_other_stops"], "near opposite-direction or other official stop")
    pick(vp1[vp1.caution_level == "major"].sort_values("timetable_trips_affected", ascending=False), 1, "major caution")
    # geographic spread: add the proposals farthest from those already chosen
    xy = dict(zip(vp1.proposal_id, zip(*to_xy(vp1.proposed_lat.to_numpy(), vp1.proposed_lon.to_numpy()))))
    while len(chosen) < SC["size"]:
        rest = [pid for pid in vp1.proposal_id if pid not in chosen]
        best = max(rest, key=lambda r_: min(np.hypot(xy[r_][0] - xy[c_][0], xy[r_][1] - xy[c_][1]) for c_ in chosen))
        chosen.append(best)
        why[best].append("geographic spread")
    spot = vp1.set_index("proposal_id").loc[chosen].reset_index()
    spot.insert(1, "selection_reason", [", ".join(why[c_]) for c_ in chosen])
    spot.insert(2, "spotcheck_order", range(1, len(spot) + 1))
    spot_cols = ["proposal_id", "spotcheck_order", "selection_reason", "gtfs_stop_id", "canonical_stop_id", "stop_name",
                 "official_lat_gtfs", "official_lon_gtfs", "proposed_lat", "proposed_lon", "distance_moved_m", "shift_along_route_m",
                 "timetable_trips_affected", "candidate_days", "candidate_buses", "share_of_stop_routes_seen", "approach_vs_timetable_deg",
                 "route_order_conflict_share", "opposite_partner", "opposite_partner_to_proposed_m", "caution_level", "major_cautions",
                 "minor_cautions", "validation_outcome", "map_link_official", "map_link_proposed"]
    spot[spot_cols].assign(
        your_decision="", your_notes="").to_csv(os.path.join(a.out, "coordinate_correction_spotcheck.csv"), index=False)

    # spot-check map: the Phase 1.2C map data of these cases, with the validation shown
    html = open(os.path.join(a.review, "p1_review_map.html")).read()
    D = json.loads(re.search(r"const D=(.*?), COL=", html, re.S).group(1).replace("NaN", "null"))
    byid = {c_["id"]: c_ for c_ in D}
    sc_cases = []
    for z in spot.itertuples():
        c_ = dict(byid[z.proposal_id])
        c_["type"] = f"spot-check {z.spotcheck_order}: {z.selection_reason}"
        c_["dec"] = {"none": 1, "minor": 2, "major": 3}[z.caution_level]
        c_["why"] = (f"<b>Official (GTFS, kept):</b> {z.official_lat_gtfs}, {z.official_lon_gtfs}<br>"
                     f"<b>Proposed (not applied):</b> {z.proposed_lat:.6f}, {z.proposed_lon:.6f}<br>"
                     f"moved {z.distance_moved_m:.0f} m ({z.shift_along_route_m:+.0f} m along the route); {z.candidate_days} days, "
                     f"{z.candidate_buses} buses, {z.share_of_stop_routes_seen:.0%} of routes; approach {z.approach_vs_timetable_deg:.0f} deg off<br>"
                     f"<b>Caution: {z.caution_level}</b> {z.major_cautions} {z.minor_cautions}")
        c_["p"] = int(z.timetable_trips_affected)
        sc_cases.append(c_)
    col = {1: "#2A6F97", 2: "#E09F3E", 3: "#9E2A2B"}
    short = {1: "no caution", 2: "minor caution", 3: "major caution"}
    opts = "".join(f'<option value="{k}">{v}</option>' for k, v in short.items())
    out_html = (review_map.HTML.replace("__DATA__", json.dumps(sc_cases, separators=(",", ":")))
                .replace("__COL__", json.dumps(col)).replace("__SHORT__", json.dumps(short))
                .replace("__N__", str(len(sc_cases))).replace("__OPTS__", opts)
                .replace("P1 official-stop review (Phase 1.2C)", "Coordinate-correction spot-check (Phase 1.2D)")
                .replace("BusWise Phase 1.2C: P1 stop review map", "BusWise Phase 1.2D: coordinate-correction spot-check")
                .replace("Proposed decisions only: nothing has been changed in the stop inventory.",
                         "Black &#10005; = official GTFS coordinate (kept). Red ring = proposed coordinate (NOT applied). "
                         "Colour of the list tag = validation caution."))
    open(os.path.join(a.out, "coordinate_correction_spotcheck_map.html"), "w").write(out_html)

    # ---- P2 review file
    p2v = val[val.source_phase == "1.2D (P2)"].set_index("gtfs_stop_id")
    p2o = p2.assign(p2_decision=p2.decision_code.map(P2_LABEL))
    keep = ["case_id", "gtfs_stop_id", "canonical_stop_id", "stop_name", "gtfs_lat_original", "gtfs_lon_original", "n_static_trips",
            "n_static_routes", "p2_decision", "reason", "proposal_criteria_not_met", "proposed_lat", "proposed_lon", "proposed_shift_m",
            "evidence_candidate_id", "candidate_class", "candidate_confidence", "candidate_days", "candidate_buses", "candidate_events",
            "share_of_stop_routes_seen_at_candidate", "approach_vs_timetable_deg", "proposed_point_to_own_route_paths_m",
            "eligible_gps_candidates_within_60m", "official_stops_within_60m_of_proposal", "alternative_locations", "opposite_stop",
            "nearest_official_stops", "distance_to_own_route_paths_m", "map_link"]
    p2o = p2o[[k for k in keep if k in p2o.columns]].copy()
    p2o["validation_caution_level"] = p2o.gtfs_stop_id.map(p2v.caution_level).fillna("")
    p2o["validation_cautions"] = p2o.gtfs_stop_id.map((p2v.major_cautions + " " + p2v.minor_cautions).str.strip()).fillna("")
    p2o["review_rules"] = "Phase 1.2C rules and thresholds unchanged (review_config.json)"
    p2o["approval_status"] = np.where(p2o.p2_decision == P2_LABEL[3], "awaiting approval", "no change proposed")
    p2o.to_csv(os.path.join(a.out, "p2_misplaced_review.csv"), index=False)

    # ---- physical stop groups
    log("physical stop groups")
    links = []
    for z in rev[rev.decision_code == 2].itertuples():
        links.append((z.gtfs_stop_id, z.related_stop_id, z.case_id, z.case_type, z.related_stop_m, z.related_same_name))
    parent = {}

    def find(u):
        parent.setdefault(u, u)
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    excluded = []
    for u, v, cid, ctype, d, same in links:
        if isinstance(S.loc[u].opposite_stop_id, str) and S.loc[u].opposite_stop_id == v:
            excluded.append((u, v, cid, "opposite-direction partners: kept in separate groups"))
            continue
        parent[find(u)] = find(v)
    groups = defaultdict(set)
    for u in list(parent):
        groups[find(u)].add(u)
    # stop -> static routes, for the evidence column
    stt2 = stt[stt.stop_id.isin(set(parent))].merge(pd.read_csv(os.path.join(a.gtfs_dir, "trips.txt"), dtype=str, usecols=["trip_id", "route_id"]), on="trip_id")
    sroutes = stt2.groupby("stop_id").route_id.agg(set).to_dict()
    grows = []
    order = sorted(groups.values(), key=lambda g: -max(S.loc[m].n_static_trips for m in g))
    for gi, mem in enumerate(order, 1):
        gid = f"PSG{gi:04d}"
        mem = sorted(mem, key=lambda m: -S.loc[m].n_static_trips)
        pts = np.array([[S.loc[m].x, S.loc[m].y] for m in mem])
        span = float(max(np.hypot(*(pts[i] - pts[j])) for i in range(len(pts)) for j in range(len(pts)))) if len(pts) > 1 else 0.0
        src = [(u, v, cid, ctype, d, same) for u, v, cid, ctype, d, same in links if u in mem and v in mem]
        inter = set.intersection(*[sroutes.get(m, set()) for m in mem])
        partners = [m for m in mem if isinstance(S.loc[m].opposite_stop_id, str) and S.loc[m].opposite_stop_id in mem]
        names_same = len({re.sub(r"[^a-z0-9]", "", S.loc[m].stop_name.lower()) for m in mem}) == 1
        for m in mem:
            grows.append({"physical_stop_group_id": gid, "gtfs_stop_id": m, "canonical_stop_id": S.loc[m].canonical_stop_id,
                          "stop_name": S.loc[m].stop_name, "gtfs_lat_original": S.loc[m].gtfs_stop_lat_original,
                          "gtfs_lon_original": S.loc[m].gtfs_stop_lon_original, "n_static_trips": int(S.loc[m].n_static_trips),
                          "n_static_routes": len(sroutes.get(m, set())), "group_size": len(mem), "group_max_spacing_m": round(span, 1),
                          "routes_shared_by_all_members": len(inter), "member_names_identical": names_same,
                          "phase_1_2c_decision_for_stop": dd.set_index("gtfs_stop_id").decision.get(m, "not in the 1.2C decision list (partner of a reviewed stop)"),
                          "source_pairs": "; ".join(f"{u}-{v} ({cid}, {ctype}, {d:.1f} m)" for u, v, cid, ctype, d, same in src),
                          "reason": (f"{len(mem)} stops within {span:.1f} m serving the same direction"
                                     + (", same name" if names_same else ", name variants")
                                     + (f"; no route uses more than one of them (each route references one ID)" if not inter else f"; {len(inter)} routes use all of them")),
                          "opposite_partner_in_group": bool(partners), "status": "proposed - awaiting approval",
                          "note": "derived mapping only: GTFS stop IDs, stop_times and coordinates unchanged"})
    groups_df = pd.DataFrame(grows)
    groups_df.to_csv(os.path.join(a.out, "physical_stop_groups.csv"), index=False)

    # ---- review-ready inventory (nothing applied)
    log("proposed inventory")
    inv = cl[["canonical_stop_id", "gtfs_stop_id", "gtfs_stop_code", "stop_name", "gtfs_stop_lat_original", "gtfs_stop_lon_original",
              "lat", "lon", "parent_station", "location_type", "served_headings", "n_static_routes", "n_static_trips",
              "opposite_pair_id", "opposite_stop_id", "reconciliation_category", "gps_evidence", "review_status"]].copy()
    inv = inv.rename(columns={"lat": "official_lat", "lon": "official_lon", "reconciliation_category": "category_1_2b",
                              "gps_evidence": "gps_evidence_1_2b", "review_status": "review_status_1_2b"})
    D2 = dd.set_index("gtfs_stop_id")
    inv["review_1_2c_decision_code"] = inv.gtfs_stop_id.map(D2.decision_code).astype("Int64")
    inv["review_1_2c_decision"] = inv.gtfs_stop_id.map(D2.decision).fillna("")
    inv["review_1_2c_reason"] = inv.gtfs_stop_id.map(D2.reason).fillna("")
    P2D = p2o.set_index("gtfs_stop_id")
    inv["review_1_2d_p2_decision"] = inv.gtfs_stop_id.map(P2D.p2_decision).fillna("")
    inv["review_1_2d_p2_reason"] = inv.gtfs_stop_id.map(P2D.reason).fillna("")
    G = groups_df.set_index("gtfs_stop_id")
    inv["physical_stop_group_id"] = inv.gtfs_stop_id.map(G.physical_stop_group_id).fillna("")
    V = val.set_index("gtfs_stop_id")
    inv["proposed_lat"] = inv.gtfs_stop_id.map(V.proposed_lat)
    inv["proposed_lon"] = inv.gtfs_stop_id.map(V.proposed_lon)
    inv["proposed_shift_m"] = inv.gtfs_stop_id.map(V.distance_moved_m)
    inv["proposal_source"] = inv.gtfs_stop_id.map(V.source_phase + " " + V.proposal_id + ", GPS " + V.gps_candidate_id).fillna("")
    inv["proposal_validation_caution"] = inv.gtfs_stop_id.map(V.caution_level).fillna("")
    inv["proposal_applied"] = False
    code = inv.review_1_2c_decision_code.fillna(0).astype(int)
    flag = np.select(
        [code == 3, inv.review_1_2d_p2_decision == P2_LABEL[3], (code == 2) & (inv.physical_stop_group_id != ""),
         (code == 2) & (inv.physical_stop_group_id == ""), code == 5, inv.review_1_2d_p2_decision == P2_LABEL[5],
         code == 6, inv.review_1_2d_p2_decision == P2_LABEL[6], code.isin([1, 4]), inv.review_1_2d_p2_decision == P2_LABEL[1]],
        ["coordinate correction proposed - awaiting approval", "coordinate correction proposed - awaiting approval",
         "suspected duplicate - grouped, awaiting confirmation",
         "suspected duplicate - not grouped (pair is also an opposite-direction pair), awaiting confirmation",
         "ambiguous - retained pending evidence",
         "ambiguous - retained pending evidence", "insufficient evidence - retained", "insufficient evidence - retained",
         "reviewed - retained unchanged", "reviewed - retained unchanged"],
        "not individually reviewed - official values")
    inv["review_flag"] = flag
    inv["phase_1_3_lat"] = inv.official_lat
    inv["phase_1_3_lon"] = inv.official_lon
    inv["phase_1_3_coordinate_source"] = "official GTFS v32 (no correction applied)"
    inv.to_csv(os.path.join(a.out, "stop_inventory_phase_1_3_proposed.csv"), index=False)

    # ---- checks and fingerprints after
    fp_after = fingerprints(srcdirs)
    fp_after["phase_1_2a"] = {f: sha(os.path.join(a.candidates, f)) for f in ["candidate_stops.csv", "events_assigned.parquet"]}
    unchanged = fp_before == fp_after
    src_stops = pd.read_csv(os.path.join(a.gtfs_dir, "stops.txt"), dtype=str)
    checks = {
        "sources_unchanged": unchanged,
        "inventory_has_all_6862_stops_once": bool(len(inv) == len(src_stops) and inv.gtfs_stop_id.is_unique and set(inv.gtfs_stop_id) == set(src_stops.stop_id)),
        "official_coordinates_unchanged": bool((inv.set_index("gtfs_stop_id")[["gtfs_stop_lat_original", "gtfs_stop_lon_original"]].values
                                                == src_stops.set_index("stop_id").loc[inv.gtfs_stop_id][["stop_lat", "stop_lon"]].values).all()),
        "no_correction_applied": bool((inv.phase_1_3_lat == inv.official_lat).all() and (inv.phase_1_3_lon == inv.official_lon).all() and not inv.proposal_applied.any()),
        "every_proposal_has_reason_and_source": bool(val.phase_1_2c_reason.notna().all() and val.gps_candidate_id.notna().all()),
        "validation_rows_p1": int(len(vp1)), "spotcheck_rows": int(len(spot)), "spotcheck_unique": bool(spot.proposal_id.is_unique),
        "p2_rows": int(len(p2o)), "group_members": int(len(groups_df)), "groups": int(groups_df.physical_stop_group_id.nunique()),
        "groups_with_opposite_partners": int(groups_df.groupby("physical_stop_group_id").opposite_partner_in_group.any().sum()),
        "decision2_stops_in_groups": int(len(set(dd.gtfs_stop_id[dd.decision_code == 2]) & set(groups_df.gtfs_stop_id))),
        "decision2_stops": int((dd.decision_code == 2).sum()),
        "links_excluded_as_opposite": excluded,
    }
    json.dump({"before": fp_before, "after": fp_after, "unchanged": unchanged}, open(os.path.join(a.out, "fingerprints.json"), "w"), indent=1)
    run = {"checks": checks, "caution_counts_p1": vp1.caution_level.value_counts().to_dict(),
           "p2_decisions": p2o.p2_decision.value_counts().to_dict(), "inventory_flags": inv.review_flag.value_counts().to_dict(),
           "config": CFG, "duration_s": round(time.time() - t0, 1), "command": " ".join(sys.argv)}
    json.dump(run, open(os.path.join(a.out, "phase_1_2d_run.json"), "w"), indent=1, default=str)
    log(json.dumps(checks, default=str))
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
