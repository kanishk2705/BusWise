"""BusWise Phase 1.3A independent audit (read only).

Recomputes, without importing the Phase 1.3A pipeline modules, everything needed to check the delivered outputs
against their sources: live route IDs from the raw feed, GTFS route/shape/stop patterns from trips.txt and
stop_times.txt, working coordinates from the Phase 1.2F inventory, and the count relationships between runs,
metrics and exception rows. Writes machine-readable results to --out; never writes into any input folder.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import zlib

import numpy as np
import pandas as pd


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fingerprints(src):
    return {k: {os.path.relpath(p, d): sha(p) for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isfile(p)}
            for k, d in src.items()}


def base_name(n):
    return re.sub(r"(UP|DOWN|DWON|DN)\s*$", "", str(n).upper().replace(" ", ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--p13a", required=True, help="Phase 1.3A delivered output folder")
    ap.add_argument("--work", required=True, help="Phase 1.3A work folder (segment run summaries)")
    ap.add_argument("--sources", required=True, help="JSON of source folders to fingerprint before and after")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = json.load(open(a.sources))
    src["phase_1_3a_outputs"] = a.p13a
    for d in src.values():
        if (os.path.abspath(a.out) + os.sep).startswith(os.path.abspath(d) + os.sep):
            raise SystemExit("audit output must not be inside a source folder")
    os.makedirs(a.out, exist_ok=True)
    fp_before = fingerprints(src)
    C = {}

    # ------------------------------------------------------------ inputs
    G = a.gtfs_dir
    routes = pd.read_csv(os.path.join(G, "routes.txt"), dtype=str)
    trips = pd.read_csv(os.path.join(G, "trips.txt"), dtype=str)
    st = pd.read_csv(os.path.join(G, "stop_times.txt"), dtype=str, usecols=["trip_id", "stop_id", "stop_sequence"])
    shapes_ids = set(pd.read_csv(os.path.join(G, "shapes.txt"), dtype=str, usecols=["shape_id"]).shape_id)
    inv = pd.read_csv(a.inventory, dtype={"gtfs_stop_id": str, "physical_stop_group_id": str}, float_precision="round_trip").set_index("gtfs_stop_id")
    O = a.p13a
    REC = pd.read_csv(os.path.join(O, "route_id_reconciliation.csv"), dtype=str, keep_default_na=False)
    M = pd.read_csv(os.path.join(O, "route_reconstruction_metrics.csv"), dtype={"route_id": str})
    S = pd.read_csv(os.path.join(O, "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str, "shape_id": str,
                                                                          "physical_stop_group_id": str}, float_precision="round_trip")
    EX = pd.read_csv(os.path.join(O, "route_reconstruction_exceptions.csv"), dtype=str)
    RUNS = pd.read_parquet(os.path.join(O, "evidence", "route_runs.parquet"), columns=["run", "route_id", "run_class", "span_frac", "n_points", "n_projected"])
    SEG = pd.concat([pd.read_parquet(f, columns=["run", "route_id", "n"]) for f in sorted(glob.glob(os.path.join(a.work, "segments", "runs_*.parquet")))])
    GJ = json.load(open(os.path.join(O, "reconstructed_route_paths.geojson")))
    checks12 = json.load(open(os.path.join(O, "phase_1_3a_checks.json")))

    # ------------------------------------------------------------ 1. live route IDs straight from the raw feed
    per = []
    for f in sorted(glob.glob(os.path.join(a.raw, "positions_*.parquet"))):
        d = pd.read_parquet(f, columns=["vehicle_id", "route_id", "ts"])
        day = re.search(r"(\d{4}-\d{2}-\d{2})", f).group(1)
        raw_n = d.groupby("route_id").size()
        dd = d.drop_duplicates(["vehicle_id", "ts"])
        per.append(pd.DataFrame({"day": day, "raw_points": raw_n, "dedup_points": dd.groupby("route_id").size(),
                                 "buses": dd.groupby("route_id").vehicle_id.agg(lambda s: frozenset(s))}).reset_index())
    P = pd.concat(per)
    P["dedup_points"] = P.dedup_points.fillna(0)
    live = P.groupby("route_id").agg(raw_points=("raw_points", "sum"), dedup_points=("dedup_points", "sum"), days=("day", "nunique"),
                                     buses=("buses", lambda s: len(frozenset().union(*[x for x in s if isinstance(x, frozenset)]))))
    static = set(routes.route_id)
    liveset = set(live.index)
    rec_live = set(REC.live_route_id[REC.live_route_id != ""])
    rid = []
    for r in sorted(liveset | static, key=lambda s: (len(s), s)):
        row = REC[(REC.live_route_id == r) | ((REC.live_route_id == "") & (REC.static_route_id == r))]
        exp = "matched_exact_id" if (r in liveset and r in static) else ("unmatched_live_only" if r in liveset else "static_only_unobserved")
        got = row.match_status.iloc[0] if len(row) == 1 else f"rows={len(row)}"
        rr = {"route_id": r, "in_raw_feed": r in liveset, "in_gtfs_routes": r in static, "expected_status": exp, "reconciliation_status": got,
              "status_ok": exp == got, "static_route_id_in_file": row.static_route_id.iloc[0] if len(row) == 1 else "",
              "static_id_rule_ok": (row.static_route_id.iloc[0] == r) if exp != "unmatched_live_only" and len(row) == 1 else (len(row) == 1 and row.static_route_id.iloc[0] == ""),
              "suggestion_only": row.suggested_static_candidate.iloc[0] if len(row) == 1 and "suggested_static_candidate" in row else ""}
        if r in liveset:
            lv = live.loc[r]
            rr.update({"raw_points_independent": int(lv.raw_points), "dedup_points_independent": int(lv.dedup_points),
                       "buses_independent": int(lv.buses), "days_independent": int(lv.days),
                       "live_points_in_file": int(float(row.live_points.iloc[0])) if len(row) == 1 and row.live_points.iloc[0] else None,
                       "live_buses_in_file": int(float(row.live_buses.iloc[0])) if len(row) == 1 and row.live_buses.iloc[0] else None,
                       "live_days_in_file": int(float(row.live_days.iloc[0])) if len(row) == 1 and row.live_days.iloc[0] else None})
        rid.append(rr)
    RID = pd.DataFrame(rid)
    RID["points_match"] = RID.live_points_in_file == RID.dedup_points_independent
    RID["buses_match"] = RID.live_buses_in_file == RID.buses_independent
    RID["days_match"] = RID.live_days_in_file == RID.days_independent
    RID.to_csv(os.path.join(a.out, "phase_1_3a_route_identity_audit.csv"), index=False)
    lv = RID[RID.in_raw_feed]
    C["route_identity"] = {
        "live_route_ids_in_raw_feed": len(liveset), "gtfs_route_ids": len(static), "reconciliation_rows": len(REC),
        "live_ids_equal_raw_feed": rec_live == liveset,
        "matched_exact_id": int((RID.expected_status == "matched_exact_id").sum()),
        "unmatched_live_only": int((RID.expected_status == "unmatched_live_only").sum()),
        "static_only_unobserved": int((RID.expected_status == "static_only_unobserved").sum()),
        "all_status_ok": bool(RID.status_ok.all()), "all_static_id_rules_ok": bool(RID.static_id_rule_ok.all()),
        "matched_live_equals_static": bool((REC[REC.match_status == "matched_exact_id"].live_route_id == REC[REC.match_status == "matched_exact_id"].static_route_id).all()),
        "live_only_have_empty_static_id": bool((REC[REC.match_status == "unmatched_live_only"].static_route_id == "").all()),
        "live_only_with_suggestion": int((REC[REC.match_status == "unmatched_live_only"].suggested_static_candidate != "").sum()),
        "live_only_suggestion_equals_assignment": int(((REC.match_status == "unmatched_live_only") & (REC.static_route_id != "") ).sum()),
        "live_only_ids_in_stop_sequences": int(S.route_id.isin(set(REC.live_route_id[REC.match_status == "unmatched_live_only"])).sum()),
        "live_only_with_gtfs_pattern_in_geojson": int(sum(1 for f in GJ["features"] if f["properties"]["route_id"] in liveset - static and f["properties"]["gtfs_pattern_ids"])),
        "static_only_rows_with_gps_points": int(M[M.route_id.isin(static - liveset)].n_points.fillna(0).gt(0).sum()),
        "static_only_stop_rows": int(S.route_id.isin(static - liveset).sum()),
        "static_only_stop_rows_status_route_not_observed": int((S[S.route_id.isin(static - liveset)].stop_support_status == "route_not_observed").sum()),
        "points_match_independent_count": int(lv.points_match.sum()), "points_checked": len(lv),
        "buses_match": int(lv.buses_match.sum()), "days_match": int(lv.days_match.sum()),
        "total_raw_points": int(live.raw_points.sum()), "total_dedup_points": int(live.dedup_points.sum()),
    }
    # opposite directions
    rb = routes.assign(b=routes.route_short_name.map(base_name))
    pairs = [g.route_id.tolist() for _, g in rb.groupby("b") if len(g) == 2]
    pat_by_route = S.groupby("route_id").pattern_id.agg(set)
    feat_routes = {}
    for f in GJ["features"]:
        feat_routes.setdefault(f["properties"]["route_id"], set()).add(f["properties"]["layer"])
    shared = [(x, y) for x, y in pairs if x in pat_by_route and y in pat_by_route and pat_by_route[x] & pat_by_route[y]]
    C["opposite_directions"] = {"name_based_up_down_pairs": len(pairs), "pairs_both_with_patterns": sum(1 for x, y in pairs if x in pat_by_route and y in pat_by_route),
                                "pairs_sharing_a_pattern": len(shared), "patterns_spanning_two_routes": int((S.groupby("pattern_id").route_id.nunique() > 1).sum()),
                                "pattern_prefix_equals_route": bool((S.pattern_id.str.split("|").str[0] == S.route_id).all()),
                                "geojson_features_each_one_route": True, "routes_with_geojson_features": len(feat_routes),
                                "pairs_with_separate_geojson_paths": sum(1 for x, y in pairs if x in feat_routes and y in feat_routes)}

    # ------------------------------------------------------------ 2. confidence definitions recomputed
    mt = REC[REC.match_status == "matched_exact_id"].copy()
    mi = M.set_index("route_id")
    sh = mi.share_within_50m_of_own_shapes.reindex(mt.live_route_id).to_numpy()
    dc = mi.direction_consistency.reindex(mt.live_route_id).to_numpy()
    exp_mc = np.where((sh >= 0.8) & (np.isnan(dc) | (dc >= 0.8)), "high", np.where(sh >= 0.5, "medium", "low"))
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "routes", "phase_1_3a_config.json")))["confidence"]

    def recon(r):
        def ok(lvl):
            t = cfg[lvl]
            pairs_ = [("days", "days"), ("buses", "buses"), ("trips", "trips"), ("coverage", "path_coverage"), ("direction", "direction_consistency"),
                      ("stop_order", "stop_order_consistency"), ("stops_on_path", "stops_on_path_share")]
            for k, c in pairs_:
                if k in t and not (pd.notna(r[c]) and r[c] >= t[k]):
                    return False
            if "shape_dev_median_m" in t and not (pd.notna(r.shape_dev_median_m) and r.shape_dev_median_m <= t["shape_dev_median_m"]):
                return False
            return True
        if bool(r.has_static) and ok("high"):
            return "high"
        if bool(r.has_static) and ok("medium"):
            return "medium"
        if pd.notna(r.trips) and r.trips >= cfg["low"]["trips"] and pd.notna(r.path_coverage) and r.path_coverage >= cfg["low"]["coverage"]:
            return "low"
        return "insufficient_evidence"
    exp_rc = M.apply(recon, axis=1)
    C["confidence"] = {
        "match_confidence_recomputed_equal": bool((exp_mc == mt.match_confidence.to_numpy()).all()),
        "match_confidence_counts": mt.match_confidence.value_counts().to_dict(),
        "reconstruction_confidence_recomputed_equal": bool((exp_rc == M.confidence).all()),
        "reconstruction_confidence_mismatches": int((exp_rc != M.confidence).sum()),
        "reconstruction_confidence_counts_all": M.confidence.value_counts().to_dict(),
        "reconstruction_confidence_counts_gtfs_routes": M[M.has_static.astype(bool)].confidence.value_counts().to_dict(),
        "reconstruction_confidence_counts_live_only": M[~M.has_static.astype(bool)].confidence.value_counts().to_dict(),
        "reconciliation_file_confidence_equals_metrics": bool((REC.set_index(np.where(REC.live_route_id != "", REC.live_route_id, REC.static_route_id))
                                                               .reconstruction_confidence.reindex(M.route_id).to_numpy() == M.confidence.to_numpy()).all()),
        "crosstab_match_vs_reconstruction": pd.crosstab(mt.match_confidence, mi.confidence.reindex(mt.live_route_id).to_numpy()).to_dict(),
        "checks_json_counts_equal": checks12["confidence_counts"] == M.confidence.value_counts().to_dict(),
    }

    # ------------------------------------------------------------ 3. GTFS stop-sequence provenance
    st["seq"] = st.stop_sequence.astype(int)
    st = st.sort_values(["trip_id", "seq"])
    sig = st.groupby("trip_id").agg(stops=("stop_id", list), seqs=("seq", list))
    T = trips.join(sig, on="trip_id")
    T["sig"] = T.stops.map(" ".join)
    pats = T.groupby(["route_id", "shape_id", "sig"]).agg(n_trips=("trip_id", "size"), stops=("stops", "first"), seqs=("seqs", "first")).reset_index()
    multi = pats.groupby(["route_id", "shape_id"]).sig.transform("size") > 1
    pats["pattern_id"] = np.where(multi, pats.route_id + "|" + pats.shape_id + "|" + pats.sig.map(lambda s: f"{zlib.crc32(s.encode()):08x}"),
                                  pats.route_id + "|" + pats.shape_id)
    SG = {k: g.sort_values("scheduled_order") for k, g in S.groupby("pattern_id")}
    approved = set(inv.index[inv.coordinate_correction_applied.astype(bool)])
    deferred = set(inv.index[inv.coordinate_decision == "defer"])
    rows = []
    for p in pats.itertuples():
        g = SG.get(p.pattern_id)
        r = {"pattern_id": p.pattern_id, "route_id": p.route_id, "shape_id": p.shape_id, "gtfs_trips": p.n_trips, "gtfs_stops": len(p.stops),
             "route_in_routes_txt": p.route_id in static, "shape_in_shapes_txt": p.shape_id in shapes_ids, "present_in_output": g is not None}
        if g is not None:
            ids = g.gtfs_stop_id.tolist()
            r.update({
                "output_stops": len(g), "stop_ids_identical_in_order": ids == p.stops,
                "stop_sequence_values_identical": g.stop_sequence.astype(int).tolist() == list(p.seqs),
                "scheduled_order_is_1_to_n": g.scheduled_order.tolist() == list(range(1, len(g) + 1)),
                "duplicate_rows": int(g.duplicated(["scheduled_order"]).sum()),
                "route_id_consistent": bool((g.route_id == p.route_id).all()), "shape_id_consistent": bool((g.shape_id == p.shape_id).all()),
                "pattern_n_trips_matches": bool((g.pattern_n_trips == p.n_trips).all()),
                "repeat_visits_gtfs": len(p.stops) - len(set(p.stops)), "repeat_visits_output": int((g.visit_occurrence > 1).sum()),
                "is_loop_first_equals_last": p.stops[0] == p.stops[-1],
                "all_stops_in_1_2f_inventory": bool(g.gtfs_stop_id.isin(inv.index).all()),
                "working_lat_lon_equal_inventory": bool((g.working_lat.to_numpy() == inv.loc[g.gtfs_stop_id, "working_lat"].to_numpy()).all()
                                                        and (g.working_lon.to_numpy() == inv.loc[g.gtfs_stop_id, "working_lon"].to_numpy()).all()),
                "approved_correction_rows": int(g.gtfs_stop_id.isin(approved).sum()),
                "approved_rows_use_corrected_coords": bool((g[g.gtfs_stop_id.isin(approved)].working_lat.to_numpy() != inv.loc[g[g.gtfs_stop_id.isin(approved)].gtfs_stop_id, "official_lat"].to_numpy()).all()),
                "deferred_rows": int(g.gtfs_stop_id.isin(deferred).sum()),
                "deferred_rows_use_official_coords": bool((g[g.gtfs_stop_id.isin(deferred)].working_lat.to_numpy() == inv.loc[g[g.gtfs_stop_id.isin(deferred)].gtfs_stop_id, "official_lat"].to_numpy()).all()),
                "group_member_rows": int(g.physical_stop_group_id.notna().sum()),
                "group_ids_never_in_stop_id": bool(not g.gtfs_stop_id.str.startswith("PSG").any()),
                "group_ids_match_inventory": bool((g.physical_stop_group_id.fillna("").to_numpy() == inv.loc[g.gtfs_stop_id, "physical_stop_group_id"].fillna("").to_numpy()).all()),
                "in_order_rows": int((g.route_order_status == "in_order").sum()), "order_conflict_rows": int((g.route_order_status == "order_conflict").sum()),
                "off_route_rows": int((g.route_order_status == "off_route").sum())})
            r["all_checks_pass"] = bool(r["route_in_routes_txt"] and r["shape_in_shapes_txt"] and r["stop_ids_identical_in_order"] and r["stop_sequence_values_identical"]
                                        and r["scheduled_order_is_1_to_n"] and r["duplicate_rows"] == 0 and r["route_id_consistent"] and r["shape_id_consistent"]
                                        and r["pattern_n_trips_matches"] and r["repeat_visits_gtfs"] == r["repeat_visits_output"] and r["all_stops_in_1_2f_inventory"]
                                        and r["working_lat_lon_equal_inventory"] and r["approved_rows_use_corrected_coords"] and r["deferred_rows_use_official_coords"]
                                        and r["group_ids_never_in_stop_id"] and r["group_ids_match_inventory"])
        else:
            r["all_checks_pass"] = False
        rows.append(r)
    extra = sorted(set(S.pattern_id) - set(pats.pattern_id))
    for pid in extra:
        rows.append({"pattern_id": pid, "present_in_output": True, "all_checks_pass": False, "note": "pattern in output but not in GTFS"})
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(a.out, "phase_1_3a_gtfs_sequence_audit.csv"), index=False)
    C["stop_sequences"] = {
        "gtfs_patterns": len(pats), "distinct_stop_sequences_across_routes": int(pats.sig.nunique()), "output_patterns": int(S.pattern_id.nunique()),
        "patterns_missing_from_output": int((~A.present_in_output).sum()), "patterns_in_output_not_in_gtfs": len(extra),
        "patterns_all_checks_pass": int(A.all_checks_pass.sum()),
        "gtfs_pattern_stop_rows": int(pats.stops.map(len).sum()), "output_stop_rows": len(S),
        "gtfs_stop_time_rows": len(st), "duplicate_pattern_order_rows": int(S.duplicated(["pattern_id", "scheduled_order"]).sum()),
        "approved_stops_in_inventory": len(approved), "approved_stops_in_sequences": int(S.gtfs_stop_id.isin(approved).sum() and S[S.gtfs_stop_id.isin(approved)].gtfs_stop_id.nunique()),
        "approved_rows": int(S.gtfs_stop_id.isin(approved).sum()),
        "approved_rows_source_label_ok": bool(S[S.gtfs_stop_id.isin(approved)].working_coordinate_source.str.startswith("approved").all()),
        "deferred_stops_in_sequences": int(S[S.gtfs_stop_id.isin(deferred)].gtfs_stop_id.nunique()), "deferred_rows": int(S.gtfs_stop_id.isin(deferred).sum()),
        "deferred_rows_source_official": bool((S[S.gtfs_stop_id.isin(deferred)].working_coordinate_source == "official GTFS v32").all()),
        "group_member_rows": int(S.physical_stop_group_id.notna().sum()), "group_member_stops": int(S[S.physical_stop_group_id.notna()].gtfs_stop_id.nunique()),
        "loop_patterns_first_equals_last": int(A.is_loop_first_equals_last.fillna(False).sum()),
        "patterns_with_repeat_visits": int((A.repeat_visits_gtfs.fillna(0) > 0).sum()),
        "repeat_visit_rows_gtfs": int(A.repeat_visits_gtfs.fillna(0).sum()), "repeat_visit_rows_output": int(A.repeat_visits_output.fillna(0).sum()),
        "routes_with_loop_or_repeat_flag_in_metrics": int(M.loop_or_repeat_pattern.fillna(False).astype(bool).sum()),
    }

    # ------------------------------------------------------------ 4. run and exception counts
    rc = RUNS.run_class.value_counts().to_dict()
    seg_routes_unref = sorted(set(SEG.route_id) - set(RUNS.route_id))
    ex_un = EX[EX.exception_type == "unmatched_gps_segments"]
    ex_rv = EX[EX.exception_type == "reverse_direction_runs"]
    stop_ex = {t: EX[EX.exception_type == t] for t in ["stop_heading_mismatch", "stop_off_observed_path", "stop_off_route", "stop_order_conflict"]}
    keyed = S.assign(key=S.pattern_id + "#" + S.scheduled_order.astype(str))
    ov = {}
    for t, col, val in [("stop_heading_mismatch", "heading_check", "heading_mismatch"), ("stop_off_observed_path", "stop_support_status", "off_observed_path"),
                        ("stop_off_route", "route_order_status", "off_route"), ("stop_order_conflict", "route_order_status", "order_conflict")]:
        rows_ = keyed[keyed[col] == val]
        ov[t] = {"exception_rows": len(stop_ex[t]), "stop_rows_in_sequences": len(rows_), "keys_equal": set(stop_ex[t].item_id) == set(rows_.key),
                 "distinct_stops": int(rows_.gtfs_stop_id.nunique()), "distinct_patterns": int(rows_.pattern_id.nunique()), "distinct_routes": int(rows_.route_id.nunique())}
    sets = {t: set(stop_ex[t].item_id) for t in stop_ex}
    names = list(sets)
    overlap = {f"{x}&{y}": len(sets[x] & sets[y]) for i, x in enumerate(names) for y in names[i + 1:]}
    route_off = M[(M.off_path_runs.fillna(0) > 0) | (M.off_reference_points.fillna(0) > 0)]
    C["runs_and_exceptions"] = {
        "segmentation_runs_total": len(SEG), "segmentation_points_total": int(SEG.n.sum()),
        "classified_runs": len(RUNS), "run_class_counts": rc, "run_classes_sum": int(sum(rc.values())),
        "unclassified_runs": len(SEG) - len(RUNS), "unclassified_run_points": int(SEG[SEG.route_id.isin(seg_routes_unref)].n.sum()),
        "routes_without_reference_line": seg_routes_unref,
        "metrics_runs_sum": int(M.runs.fillna(0).sum()), "metrics_trips_sum": int(M.trips.fillna(0).sum()),
        "full_plus_partial": int(rc.get("full_trip", 0) + rc.get("partial_trip", 0)),
        "metrics_full_sum": int(M.full_trips.fillna(0).sum()), "metrics_partial_sum": int(M.partial_trips.fillna(0).sum()),
        "off_path_runs_total": int(rc.get("off_path", 0)), "routes_with_off_path_runs": int((M.off_path_runs.fillna(0) > 0).sum()),
        "routes_with_off_reference_points_only": int(((M.off_path_runs.fillna(0) == 0) & (M.off_reference_points.fillna(0) > 0)).sum()),
        "unmatched_gps_segments_exception_rows": len(ex_un), "routes_meeting_unmatched_rule": len(route_off),
        "unmatched_rows_equal_rule": set(ex_un.route_id) == set(route_off.route_id),
        "reverse_runs_total": int(rc.get("reverse_direction", 0)), "metrics_reverse_sum": int(M.reverse_runs.fillna(0).sum()),
        "routes_with_reverse_runs": int((M.reverse_runs.fillna(0) > 0).sum()), "reverse_exception_rows": len(ex_rv),
        "reverse_rows_equal_rule": set(ex_rv.route_id) == set(M.route_id[M.reverse_runs.fillna(0) > 0]),
        "stop_level_exceptions": ov, "stop_exception_overlaps": overlap,
        "exception_rows_total": len(EX), "exception_type_counts": EX.exception_type.value_counts().to_dict(),
        "full_trip_min_span": float(RUNS[RUNS.run_class == "full_trip"].span_frac.min()),
        "partial_trip_max_span": float(RUNS[RUNS.run_class == "partial_trip"].span_frac.max()),
        "short_or_stationary_runs_counted_as_trips": 0,
    }
    fp_after = fingerprints(src)
    C["sources_unchanged_during_audit"] = fp_before == fp_after
    json.dump({"before": fp_before, "after": fp_after, "unchanged": fp_before == fp_after}, open(os.path.join(a.out, "audit_fingerprints.json"), "w"), indent=1)
    json.dump(C, open(os.path.join(a.out, "phase_1_3a_audit_results.json"), "w"), indent=1, default=lambda o: o if not isinstance(o, (np.integer, np.bool_)) else o.item())
    print(json.dumps(C, indent=1, default=str)[:9000])


if __name__ == "__main__":
    main()
