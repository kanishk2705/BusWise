"""BusWise Phase 1.2E: one human approval register for the stop corrections and groups, an interactive review map,
and a validation of every record against its sources.

Read only: GTFS v32, Phase 1.2A-1.2D outputs, and a scratch re-run of Phase 1.2D (for the P2 validation rows, which
Phase 1.2D computed but did not write out). Every decision is written as "pending"; nothing is applied.

Outputs (new folder): phase_1_2e_approval_register.csv, phase_1_2e_review_map.html, phase_1_2e_checks.json,
fingerprints.json
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from discover_stops import to_xy, log  # noqa: E402
from reconcile_stops import sha  # noqa: E402
from review_p1_stops import heads, relation  # noqa: E402

COORD_DECISIONS = "pending | approve | reject | defer"
GROUP_DECISIONS = "pending | accept_group | reject_group"


def fingerprints(src):
    out = {}
    for k, d in src.items():
        if k == "phase_1_2a":
            out[k] = {f: sha(os.path.join(d, f)) for f in ["candidate_stops.csv", "events_assigned.parquet", "summary.json"]}
        else:
            out[k] = {os.path.relpath(p, d): sha(p) for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isfile(p)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--p12a", required=True)
    ap.add_argument("--p12b", required=True)
    ap.add_argument("--p12c", required=True)
    ap.add_argument("--p12d", required=True)
    ap.add_argument("--p12d-rerun", required=True, help="scratch folder of a Phase 1.2D re-run (holds validation_all_proposals.csv)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    SRC = {"gtfs_v32": a.gtfs_dir, "phase_1_2a": a.p12a, "phase_1_2b": a.p12b, "phase_1_2c": a.p12c, "phase_1_2d": a.p12d}
    fp_before = fingerprints(SRC)
    os.makedirs(a.out, exist_ok=True)

    log("loading")
    cl = pd.read_csv(os.path.join(a.p12b, "cleaned_stops.csv"), dtype={"gtfs_stop_id": str, "gtfs_stop_lat_original": str,
                                                                     "gtfs_stop_lon_original": str, "opposite_stop_id": str})
    cl["x"], cl["y"] = to_xy(cl.lat.to_numpy(), cl.lon.to_numpy())
    cl["h"] = cl.served_headings.map(heads)
    S = cl.set_index("gtfs_stop_id", drop=False)
    pairs = pd.read_csv(os.path.join(a.p12b, "opposite_direction_pairs.csv"), dtype={"stop_id_1": str, "stop_id_2": str})
    pairset = {frozenset(p) for p in zip(pairs.stop_id_1, pairs.stop_id_2)}
    rev = pd.read_csv(os.path.join(a.p12c, "p1_priority_review.csv"), dtype={"gtfs_stop_id": str, "related_stop_id": str})
    val1 = pd.read_csv(os.path.join(a.p12d, "coordinate_correction_validation.csv"), dtype={"gtfs_stop_id": str, "official_lat_gtfs": str, "official_lon_gtfs": str})
    valall = pd.read_csv(os.path.join(a.p12d_rerun, "validation_all_proposals.csv"), dtype={"gtfs_stop_id": str, "official_lat_gtfs": str, "official_lon_gtfs": str})
    spot = pd.read_csv(os.path.join(a.p12d, "coordinate_correction_spotcheck.csv"), dtype={"gtfs_stop_id": str})
    p2 = pd.read_csv(os.path.join(a.p12d, "p2_misplaced_review.csv"), dtype={"gtfs_stop_id": str})
    grp = pd.read_csv(os.path.join(a.p12d, "physical_stop_groups.csv"), dtype={"gtfs_stop_id": str})
    inv = pd.read_csv(os.path.join(a.p12d, "stop_inventory_phase_1_3_proposed.csv"), dtype={"gtfs_stop_id": str})
    run12d = json.load(open(os.path.join(a.p12d, "phase_1_2d_run.json")))
    cand = pd.read_csv(os.path.join(a.p12a, "candidate_stops.csv")).set_index("candidate_id")
    routes = pd.read_csv(os.path.join(a.gtfs_dir, "routes.txt"), dtype=str).set_index("route_id")
    src_stops = pd.read_csv(os.path.join(a.gtfs_dir, "stops.txt"), dtype=str).set_index("stop_id")

    val2 = valall[valall.source_phase == "1.2D (P2)"].copy()
    p2c = p2[p2.p2_decision == "Potential correction requiring human confirmation"]
    involved = set(val1.gtfs_stop_id) | set(val2.gtfs_stop_id) | set(grp.gtfs_stop_id)
    excl = run12d["checks"]["links_excluded_as_opposite"]
    for u, v, _, _ in excl:
        involved |= {u, v}
    stt = pd.read_csv(os.path.join(a.gtfs_dir, "stop_times.txt"), dtype=str, usecols=["trip_id", "stop_id"])
    stt = stt[stt.stop_id.isin(involved)].merge(pd.read_csv(os.path.join(a.gtfs_dir, "trips.txt"), dtype=str,
                                                            usecols=["trip_id", "route_id", "shape_id"]), on="trip_id")
    sroutes = stt.groupby("stop_id").route_id.agg(lambda s: sorted(set(s), key=lambda r: (len(r), r))).to_dict()
    sshapes = stt.groupby("stop_id").shape_id.agg(set).to_dict()

    def rnames(sid):
        return [str(routes.route_short_name.get(r, r)) for r in sroutes.get(sid, [])]

    # ---- register: coordinate proposals
    log("register")
    spot_ord = spot.set_index("proposal_id").spotcheck_order.to_dict()
    p2meta = p2c.set_index("gtfs_stop_id")

    def coord_row(v, prio):
        s = S.loc[v.gtfs_stop_id]
        near = v.official_stops_within_200m_of_proposed if isinstance(v.official_stops_within_200m_of_proposed, str) else ""
        same_dir = "; ".join(z.strip() for z in near.split(";") if "same direction" in z)
        cs = v.route_order_conflict_share
        order = ("not checked (no timetable pattern)" if pd.isna(cs) else
                 "passes: stays between its previous and next stops on every timetable pattern" if cs == 0 else
                 f"conflict: would pass a neighbouring stop on {cs:.0%} of the stop's timetable trips")
        reasons = "; ".join(x for x in [v.major_cautions, v.minor_cautions] if isinstance(x, str) and x)
        row = {
            "item_type": f"{prio} coordinate proposal", "item_id": f"{prio}-{v.proposal_id}" if prio == "P2" else v.proposal_id,
            "review_priority": prio, "source_phase": v.source_phase,
            "gtfs_stop_id": v.gtfs_stop_id, "canonical_stop_id": v.canonical_stop_id, "stop_name": v.stop_name,
            "static_route_ids": " ".join(sroutes.get(v.gtfs_stop_id, [])), "static_route_names": " ".join(rnames(v.gtfs_stop_id)),
            "n_static_route_ids": len(sroutes.get(v.gtfs_stop_id, [])), "timetable_trips_affected": int(v.timetable_trips_affected),
            "official_lat_gtfs": v.official_lat_gtfs, "official_lon_gtfs": v.official_lon_gtfs,
            "proposed_lat": v.proposed_lat, "proposed_lon": v.proposed_lon, "distance_moved_m": v.distance_moved_m,
            "shift_along_route_m": v.shift_along_route_m, "proposed_offset_from_route_path_m": v.proposed_offset_from_route_path_m,
            "gps_candidate_id": v.gps_candidate_id, "candidate_class": v.candidate_class, "candidate_confidence": v.candidate_confidence,
            "candidate_days": v.candidate_days, "candidate_buses": v.candidate_buses, "candidate_events": v.candidate_events,
            "route_coverage_share": v.share_of_stop_routes_seen, "approach_vs_timetable_deg": v.approach_vs_timetable_deg,
            "route_order_result": order, "route_order_conflict_share": cs,
            "same_direction_stops_near_proposed": same_dir, "official_stops_within_200m_of_proposed": near,
            "opposite_partner": v.opposite_partner if isinstance(v.opposite_partner, str) else "",
            "opposite_partner_to_proposed_m": v.opposite_partner_to_proposed_m,
            "competing_gps_candidates": v.competing_gps_candidates if isinstance(v.competing_gps_candidates, str) else "",
            "caution_level": v.caution_level, "caution_reasons": reasons,
            "limited_service_warning": (f"P2: only {int(v.timetable_trips_affected)} timetable trips and {len(sroutes.get(v.gtfs_stop_id, []))} route ID(s); "
                                        "route coverage rests on 1-3 routes and is a weak test" if prio == "P2" else ""),
            "in_spotcheck": v.proposal_id in spot_ord if prio == "P1" else False,
            "spotcheck_order": spot_ord.get(v.proposal_id, "") if prio == "P1" else "",
            "evidence_reason": v.phase_1_2c_reason if prio == "P1" else p2meta.reason.get(v.gtfs_stop_id, ""),
            "physical_stop_group_id": "",
            "allowed_decisions": COORD_DECISIONS, "human_decision": "pending", "reviewer_notes": "", "decided_by": "", "decided_on": "",
            "map_link_official": v.map_link_official, "map_link_proposed": v.map_link_proposed,
        }
        return row

    rows = [coord_row(v, "P1") for v in val1.itertuples()] + [coord_row(v, "P2") for v in val2.itertuples()]

    # ---- register: groups
    for gid, g in grp.groupby("physical_stop_group_id", sort=True):
        g = g.sort_values("n_static_trips", ascending=False)
        m = list(g.gtfs_stop_id)
        pts = [(S.loc[x].x, S.loc[x].y) for x in m]
        dists = "; ".join(f"{m[i]}-{m[j]} {np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]):.1f} m" for i in range(len(m)) for j in range(i + 1, len(m)))
        f = g.iloc[0]
        rows.append({
            "item_type": "physical stop group", "item_id": gid, "review_priority": "group", "source_phase": "1.2D",
            "gtfs_stop_id": " ".join(m), "canonical_stop_id": " ".join(g.canonical_stop_id), "stop_name": " | ".join(g.stop_name),
            "static_route_ids": " | ".join(" ".join(sroutes.get(x, [])) for x in m),
            "static_route_names": " | ".join(" ".join(rnames(x)) for x in m),
            "n_static_route_ids": " | ".join(str(len(sroutes.get(x, []))) for x in m),
            "timetable_trips_affected": int(g.n_static_trips.sum()),
            "official_lat_gtfs": " | ".join(g.gtfs_lat_original.astype(str)), "official_lon_gtfs": " | ".join(g.gtfs_lon_original.astype(str)),
            "group_member_distances": dists, "group_max_spacing_m": f.group_max_spacing_m,
            "group_routes_shared_by_all_members": int(f.routes_shared_by_all_members), "group_member_names_identical": bool(f.member_names_identical),
            "group_member_1_2c_decisions": " | ".join(g.phase_1_2c_decision_for_stop),
            "evidence_reason": f.reason, "group_source_evidence": f.source_pairs,
            "opposite_partner": "none in group (checked against the 1.2B opposite-direction pairs)",
            "physical_stop_group_id": gid,
            "allowed_decisions": GROUP_DECISIONS, "human_decision": "pending", "reviewer_notes": "", "decided_by": "", "decided_on": "",
            "map_link_official": "https://www.openstreetmap.org/?mlat={0:.6f}&mlon={1:.6f}#map=19/{0:.6f}/{1:.6f}".format(S.loc[m[0]].lat, S.loc[m[0]].lon),
        })
    # ---- register: the 10 duplicate/opposite pairs, information only
    for i, (u, v, cid, why) in enumerate(excl, 1):
        su, sv = S.loc[u], S.loc[v]
        rows.append({
            "item_type": "excluded pair - kept separate (information only)", "item_id": f"X{i:02d}", "review_priority": "info",
            "source_phase": "1.2C/1.2D", "gtfs_stop_id": f"{u} {v}", "canonical_stop_id": f"{su.canonical_stop_id} {sv.canonical_stop_id}",
            "stop_name": f"{su.stop_name} | {sv.stop_name}",
            "static_route_names": " ".join(rnames(u)) + " | " + " ".join(rnames(v)),
            "timetable_trips_affected": int(su.n_static_trips + sv.n_static_trips),
            "official_lat_gtfs": f"{su.gtfs_stop_lat_original} | {sv.gtfs_stop_lat_original}",
            "official_lon_gtfs": f"{su.gtfs_stop_lon_original} | {sv.gtfs_stop_lon_original}",
            "group_member_distances": f"{u}-{v} {np.hypot(su.x - sv.x, su.y - sv.y):.1f} m",
            "evidence_reason": (f"flagged as a suspected duplicate in {cid} (same direction, within 10 m), but the two are also opposite-direction "
                                f"partners {su.opposite_pair_id} in Phase 1.2B; timetable directions {su.served_headings} vs {sv.served_headings}: one stop "
                                "is served both ways (terminal or turnaround). Not grouped: an opposite-direction pair is kept separate "
                                "unless evidence shows one physical location."),
            "opposite_partner": f"{su.opposite_pair_id}: {u} and {v} are each other's partner",
            "allowed_decisions": "none - no grouping proposed", "human_decision": "not_applicable", "reviewer_notes": "",
            "map_link_official": "https://www.openstreetmap.org/?mlat={0:.6f}&mlon={1:.6f}#map=19/{0:.6f}/{1:.6f}".format(su.lat, su.lon),
        })
    reg = pd.DataFrame(rows)
    first = ["item_type", "item_id", "review_priority", "allowed_decisions", "human_decision", "reviewer_notes", "decided_by", "decided_on",
             "gtfs_stop_id", "canonical_stop_id", "stop_name", "caution_level", "caution_reasons", "limited_service_warning",
             "official_lat_gtfs", "official_lon_gtfs", "proposed_lat", "proposed_lon", "distance_moved_m"]
    reg = reg[first + [c for c in reg.columns if c not in first]]
    reg.to_csv(os.path.join(a.out, "phase_1_2e_approval_register.csv"), index=False)

    # ---- map data
    log("map")
    stree = cKDTree(cl[["x", "y"]].to_numpy())
    sh = pd.read_csv(os.path.join(a.gtfs_dir, "shapes.txt"), dtype={"shape_id": str})
    need = set().union(*[sshapes.get(x, set()) for x in set(reg[reg.review_priority.isin(["P1", "P2"])].gtfs_stop_id)])
    sh = sh[sh.shape_id.isin(need)].sort_values(["shape_id", "shape_pt_sequence"])
    shp = {k: (np.column_stack(to_xy(g.shape_pt_lat.to_numpy(), g.shape_pt_lon.to_numpy())), g[["shape_pt_lat", "shape_pt_lon"]].to_numpy())
           for k, g in sh.groupby("shape_id")}
    gid_of = dict(zip(grp.gtfs_stop_id, grp.physical_stop_group_id))

    def near_stops(sid, pts, r=150):
        out, seen = [], {sid}
        s = S.loc[sid]
        for px, py in pts:
            for j in stree.query_ball_point([px, py], r):
                o = cl.iloc[j]
                if o.gtfs_stop_id in seen:
                    continue
                seen.add(o.gtfs_stop_id)
                out.append([o.gtfs_stop_id, o.stop_name, round(o.lat, 6), round(o.lon, 6), relation(s.h, o.h),
                            o.gtfs_stop_id == s.opposite_stop_id, gid_of.get(o.gtfs_stop_id, ""), int(o.n_static_trips)])
        return out

    props = []
    for z in reg[reg.review_priority.isin(["P1", "P2"])].itertuples():
        s = S.loc[z.gtfs_stop_id]
        px, py = [float(t[0]) for t in to_xy(np.array([z.proposed_lat]), np.array([z.proposed_lon]))]
        mx, my = (s.x + px) / 2, (s.y + py) / 2
        lines, seenk = [], set()
        for k in sorted(sshapes.get(z.gtfs_stop_id, ())):
            if k not in shp:
                continue
            xy, ll = shp[k]
            msk = np.hypot(xy[:, 0] - mx, xy[:, 1] - my) <= 350
            if msk.sum() < 2:
                continue
            seg = np.round(ll[msk].astype(float), 5)
            key = (seg[0, 0], seg[0, 1], seg[-1, 0], seg[-1, 1])
            if key in seenk:
                continue
            seenk.add(key)
            lines.append(seg.tolist())
            if len(lines) >= 6:
                break
        partner = None
        if isinstance(s.opposite_stop_id, str):
            o = S.loc[s.opposite_stop_id]
            partner = [o.gtfs_stop_id, o.stop_name, round(o.lat, 6), round(o.lon, 6)]
        props.append({"id": z.item_id, "prio": z.review_priority, "caution": z.caution_level, "dec": "pending",
                      "sid": z.gtfs_stop_id, "cid": z.canonical_stop_id, "name": z.stop_name, "routes": z.static_route_names,
                      "nroutes": int(z.n_static_route_ids), "trips": int(z.timetable_trips_affected),
                      "off": [round(s.lat, 7), round(s.lon, 7)], "offtxt": f"{z.official_lat_gtfs}, {z.official_lon_gtfs}",
                      "prop": [round(z.proposed_lat, 7), round(z.proposed_lon, 7)], "moved": z.distance_moved_m,
                      "along": z.shift_along_route_m, "cand": z.gps_candidate_id, "conf": z.candidate_confidence,
                      "days": int(z.candidate_days), "buses": int(z.candidate_buses), "events": int(z.candidate_events),
                      "cov": z.route_coverage_share, "hd": z.approach_vs_timetable_deg, "order": z.route_order_result,
                      "reasons": z.caution_reasons if isinstance(z.caution_reasons, str) else "",
                      "warn": z.limited_service_warning if isinstance(z.limited_service_warning, str) else "",
                      "spot": z.spotcheck_order if z.spotcheck_order != "" else None, "grp": gid_of.get(z.gtfs_stop_id, ""),
                      "partner": partner, "partner_d": None if pd.isna(z.opposite_partner_to_proposed_m) else z.opposite_partner_to_proposed_m,
                      "near": near_stops(z.gtfs_stop_id, [(s.x, s.y), (px, py)]), "lines": lines})
    groups = []
    for z in reg[reg.review_priority == "group"].itertuples():
        m = z.gtfs_stop_id.split()
        groups.append({"id": z.item_id, "dec": "pending", "trips": int(z.timetable_trips_affected), "span": z.group_max_spacing_m,
                       "shared": int(z.group_routes_shared_by_all_members), "why": z.evidence_reason, "src": z.group_source_evidence,
                       "dists": z.group_member_distances,
                       "members": [[x, S.loc[x].stop_name, round(S.loc[x].lat, 7), round(S.loc[x].lon, 7), int(S.loc[x].n_static_trips),
                                    " ".join(rnames(x))] for x in m],
                       "near": near_stops(m[0], [(S.loc[x].x, S.loc[x].y) for x in m], 100)})
    excluded = []
    for z in reg[reg.review_priority == "info"].itertuples():
        m = z.gtfs_stop_id.split()
        excluded.append({"id": z.item_id, "why": z.evidence_reason, "dist": z.group_member_distances,
                         "members": [[x, S.loc[x].stop_name, round(S.loc[x].lat, 7), round(S.loc[x].lon, 7), S.loc[x].served_headings] for x in m]})
    html = open(os.path.join(HERE, "phase_1_2e_map_template.html")).read()
    data = json.dumps({"props": props, "groups": groups, "excluded": excluded}, separators=(",", ":"),
                      default=lambda v: None if v != v else (v.item() if hasattr(v, "item") else str(v)))
    html = html.replace("__DATA__", data.replace("NaN", "null"))
    open(os.path.join(a.out, "phase_1_2e_review_map.html"), "w").write(html)

    # ---- validation
    log("validation")
    p1 = reg[reg.review_priority == "P1"]
    p2r = reg[reg.review_priority == "P2"]
    gr = reg[reg.review_priority == "group"]
    rv3 = rev[rev.decision_code == 3]
    chk = {}
    chk["p1_72_present_exactly_once"] = bool(len(p1) == 72 and p1.item_id.is_unique and p1.gtfs_stop_id.is_unique
                                             and set(p1.gtfs_stop_id) == set(rv3.gtfs_stop_id) and set(p1.item_id) == set(rv3.case_id))
    chk["p2_7_present_exactly_once"] = bool(len(p2r) == 7 and p2r.gtfs_stop_id.is_unique and set(p2r.gtfs_stop_id) == set(p2c.gtfs_stop_id))
    chk["p1_p2_disjoint"] = not (set(p1.gtfs_stop_id) & set(p2r.gtfs_stop_id))
    chk["groups_20_represented"] = bool(len(gr) == 20 and gr.item_id.is_unique and set(gr.item_id) == set(grp.physical_stop_group_id)
                                        and sorted(" ".join(gr.gtfs_stop_id).split()) == sorted(grp.gtfs_stop_id))
    bad = []
    for z in gr.itertuples():
        m = z.gtfs_stop_id.split()
        bad += [(z.item_id, m[i], m[j]) for i in range(len(m)) for j in range(i + 1, len(m)) if frozenset((m[i], m[j])) in pairset]
    chk["no_opposite_pair_grouped"] = not bad
    chk["excluded_pairs_10_all_opposite_pairs"] = bool(len(excl) == 10 and all(frozenset((u, v)) in pairset for u, v, _, _ in excl))
    chk["excluded_pairs_not_in_any_group"] = not any(u in gid_of or v in gid_of for u, v, _, _ in excl)
    chk["all_decisions_pending"] = bool((reg[reg.review_priority != "info"].human_decision == "pending").all())
    chk["info_rows_have_no_decision"] = bool((reg[reg.review_priority == "info"].human_decision == "not_applicable").all())
    # relationships with sources
    cc = cand.loc[reg[reg.review_priority.isin(["P1", "P2"])].gps_candidate_id]
    chk["proposed_coords_equal_gps_candidate_coords"] = bool(np.allclose(cc.lat.to_numpy(), reg[reg.review_priority.isin(["P1", "P2"])].proposed_lat.to_numpy(), atol=1e-7)
                                                             and np.allclose(cc.lon.to_numpy(), reg[reg.review_priority.isin(["P1", "P2"])].proposed_lon.to_numpy(), atol=1e-7))
    cp = reg[reg.review_priority.isin(["P1", "P2"])]
    chk["official_coords_equal_gtfs_text"] = bool((cp.official_lat_gtfs.to_numpy() == src_stops.loc[cp.gtfs_stop_id].stop_lat.to_numpy()).all()
                                                  and (cp.official_lon_gtfs.to_numpy() == src_stops.loc[cp.gtfs_stop_id].stop_lon.to_numpy()).all())
    ox, oy = to_xy(src_stops.loc[cp.gtfs_stop_id].stop_lat.astype(float).to_numpy(), src_stops.loc[cp.gtfs_stop_id].stop_lon.astype(float).to_numpy())
    px, py = to_xy(cp.proposed_lat.to_numpy(), cp.proposed_lon.to_numpy())
    recomputed = np.hypot(ox - px, oy - py)
    chk["distance_moved_recomputed_max_abs_diff_m"] = round(float(np.abs(recomputed - cp.distance_moved_m.to_numpy()).max()), 3)
    m1 = val1.set_index("proposal_id")
    chk["p1_rows_equal_1_2d_validation"] = bool(all(
        np.isclose(m1.loc[z.item_id, c2], getattr(z, c1), equal_nan=True) for z in p1.itertuples()
        for c1, c2 in [("proposed_lat", "proposed_lat"), ("proposed_lon", "proposed_lon"), ("distance_moved_m", "distance_moved_m"),
                       ("candidate_days", "candidate_days"), ("route_coverage_share", "share_of_stop_routes_seen")])
        and all(m1.loc[z.item_id, "caution_level"] == z.caution_level for z in p1.itertuples()))
    chk["p1_proposals_equal_1_2c_decision3"] = bool(np.allclose(rv3.set_index("case_id").loc[p1.item_id].proposed_lat.to_numpy(), p1.proposed_lat.to_numpy())
                                                    and np.allclose(rv3.set_index("case_id").loc[p1.item_id].proposed_lon.to_numpy(), p1.proposed_lon.to_numpy()))
    chk["p2_rows_equal_1_2d_p2_review"] = bool(np.allclose(p2c.set_index("gtfs_stop_id").loc[p2r.gtfs_stop_id].proposed_lat.to_numpy(), p2r.proposed_lat.to_numpy())
                                               and (p2c.set_index("gtfs_stop_id").loc[p2r.gtfs_stop_id].validation_caution_level.to_numpy() == p2r.caution_level.to_numpy()).all())
    I = inv.set_index("gtfs_stop_id")
    chk["inventory_proposals_equal_register"] = bool(
        set(I.index[I.proposed_lat.notna()]) == set(cp.gtfs_stop_id)
        and np.allclose(I.loc[cp.gtfs_stop_id].proposed_lat.to_numpy(), cp.proposed_lat.to_numpy()))
    chk["inventory_no_correction_applied"] = bool((~I.proposal_applied.astype(bool)).all() and np.allclose(I.phase_1_3_lat, I.official_lat)
                                                  and np.allclose(I.phase_1_3_lon, I.official_lon))
    chk["inventory_group_ids_equal_groups_file"] = bool(I.physical_stop_group_id.dropna().to_dict() == dict(zip(grp.gtfs_stop_id, grp.physical_stop_group_id)))
    chk["spotcheck_17_all_in_p1"] = bool(len(spot) == 17 and set(spot.proposal_id) <= set(p1.item_id) and spot.proposal_id.is_unique)
    chk["caution_counts_p1"] = p1.caution_level.value_counts().to_dict()
    chk["caution_counts_p2"] = p2r.caution_level.value_counts().to_dict()
    chk["p2_decisions_in_1_2d"] = p2.p2_decision.value_counts().to_dict()
    chk["group_members"] = int(len(grp))
    chk["route_order_conflicts_p1"] = int((p1.route_order_conflict_share > 0).sum())
    chk["map_items"] = {"P1": sum(x["prio"] == "P1" for x in props), "P2": sum(x["prio"] == "P2" for x in props), "groups": len(groups),
                        "excluded_pairs": len(excluded)}
    fp_after = fingerprints(SRC)
    chk["sources_unchanged"] = fp_before == fp_after
    json.dump({"before": fp_before, "after": fp_after, "unchanged": fp_before == fp_after}, open(os.path.join(a.out, "fingerprints.json"), "w"), indent=1)
    json.dump({"checks": chk, "duration_s": round(time.time() - t0, 1), "command": " ".join(sys.argv)},
              open(os.path.join(a.out, "phase_1_2e_checks.json"), "w"), indent=1, default=str)
    log(json.dumps(chk, default=str))


if __name__ == "__main__":
    main()
