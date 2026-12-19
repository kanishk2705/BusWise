"""BusWise Phase 1.2F: apply the reviewer's decision policy to the Phase 1.2E approval register and write the
approved, versioned stop inventory for Phase 1.3.

Decision policy (from the project reviewer, Phase 1.2F brief):
  P1 coordinate proposals: caution "none" -> approve (applied); "minor" -> defer; "major" (R100) -> defer
  P2 coordinate proposals: defer (limited timetable service)
  physical stop groups:    accept_group (metadata only: no merge, no ID, coordinate or timetable change)
  excluded duplicate/opposite pairs: keep separate, no group ID

Read only: GTFS v32 and Phases 1.2A-1.2E. Every input relationship is validated before anything is applied; the run stops
if one fails. SHA-256 fingerprints of all sources are written before and after.

Outputs (new folder): stop_inventory_phase_1_2f_approved.csv, phase_1_2f_decision_log.csv, phase_1_2f_checks.json,
fingerprints.json
"""

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

VERSION = "phase_1_2f"
POLICY = {
    ("P1", "none"): ("approve", True, "No caution trigger in Phase 1.2D validation; the strongest proposals under the available GPS evidence. "
                                      "Approval is not proof of ground truth."),
    ("P1", "minor"): ("defer", False, "One or more minor caution triggers in Phase 1.2D validation; official coordinate kept until further evidence."),
    ("P1", "major"): ("defer", False, "Major caution: GPS place looks like a terminal or layover, not a boarding point; official coordinate kept."),
    ("P2", None): ("defer", False, "P2 stop with limited timetable service (1-8 trips, 1-3 route IDs); evidence too thin to apply a correction."),
    ("group", None): ("accept_group", False, "Members serve the same direction within 0.1-22.4 m and no route uses more than one member: "
                                             "one physical stop under two GTFS IDs. Accepted as a metadata link only."),
    ("info", None): ("keep_separate", False, "Duplicate flag conflicts with an opposite-direction pairing in Phase 1.2B; kept as separate stops "
                                             "with no group ID because the evidence does not show one physical location."),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fingerprints(src):
    out = {}
    for k, d in src.items():
        if k == "phase_1_2a":
            out[k] = {f: sha(os.path.join(d, f)) for f in ["candidate_stops.csv", "events_assigned.parquet", "summary.json"]}
        else:
            out[k] = {os.path.relpath(p, d): sha(p) for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isfile(p)}
    return out


def decide(review_priority, caution_level):
    """Policy lookup for one register row -> (decision, coordinates_applied, rationale)."""
    if review_priority == "P1":
        key = ("P1", caution_level)
    else:
        key = (review_priority, None)
    if key not in POLICY:
        raise ValueError(f"no policy for {key}")
    return POLICY[key]


def build_decision_log(reg):
    rows = []
    for z in reg.itertuples():
        dec, applied, why = decide(z.review_priority, z.caution_level if isinstance(z.caution_level, str) else None)
        if z.review_priority in ("P1", "P2"):
            basis = (f"GPS {z.gps_candidate_id} ({z.candidate_confidence}): {z.candidate_days} days, {z.candidate_buses} buses, "
                     f"{z.candidate_events} events, route coverage {float(z.route_coverage_share):.0%}, approach {float(z.approach_vs_timetable_deg):.0f} deg off; "
                     f"moved {float(z.distance_moved_m):.1f} m; route order: {z.route_order_result}; caution {z.caution_level}"
                     + (f" ({z.caution_reasons})" if isinstance(z.caution_reasons, str) and z.caution_reasons else ""))
            phase = "1.2C proposal, 1.2D validation" if z.review_priority == "P1" else "1.2D P2 review and validation"
        elif z.review_priority == "group":
            basis = f"{z.evidence_reason}; source pairs: {z.group_source_evidence}"
            phase = "1.2C decision 2, 1.2D grouping"
        else:
            basis = z.evidence_reason
            phase = "1.2C decision 2, 1.2D exclusion"
        rows.append({"item_id": z.item_id, "item_type": z.item_type, "review_priority": z.review_priority,
                     "stop_or_group_id": z.gtfs_stop_id if z.review_priority != "group" else z.item_id,
                     "member_stop_ids": z.gtfs_stop_id if z.review_priority in ("group", "info") else "",
                     "stop_name": z.stop_name, "register_decision_before": z.human_decision, "decision": dec,
                     "decision_rationale": why, "evidence_basis": basis, "source_phase": phase,
                     "coordinates_applied": applied, "changes_physical_group_relationship": dec == "accept_group",
                     "decided_by": "project reviewer policy (Phase 1.2F brief)", "decision_version": VERSION})
    return pd.DataFrame(rows)


def build_inventory(inv12d, reg, log, cand):
    inv = inv12d.copy()
    inv = inv.drop(columns=["phase_1_3_lat", "phase_1_3_lon", "phase_1_3_coordinate_source"])
    inv = inv.rename(columns={"review_flag": "review_flag_1_2d"})
    # numeric official coordinates re-derived from the untouched GTFS text with correctly rounded parsing (the 1.2B/1.2D
    # numeric columns came from pandas' fast parser and differ from the text by up to ~1e-14 degrees for a few stops)
    exact_lat = inv.gtfs_stop_lat_original.map(float)
    exact_lon = inv.gtfs_stop_lon_original.map(float)
    inv.attrs["official_numeric_reparsed"] = int(((exact_lat != inv.official_lat) | (exact_lon != inv.official_lon)).sum())
    inv.attrs["official_numeric_max_abs_diff_deg"] = float(max((exact_lat - inv.official_lat).abs().max(), (exact_lon - inv.official_lon).abs().max()))
    inv["official_lat"], inv["official_lon"] = exact_lat, exact_lon
    prop = reg[reg.review_priority.isin(["P1", "P2"])].set_index("gtfs_stop_id")
    L = log[log.review_priority.isin(["P1", "P2"])].set_index("stop_or_group_id")
    sid = inv.gtfs_stop_id
    inv["decision_item_id"] = sid.map(prop.item_id).fillna("")
    inv["coordinate_decision"] = sid.map(L.decision).fillna("no proposal")
    inv["coordinate_decision_rationale"] = sid.map(L.decision_rationale).fillna("")
    inv["coordinate_evidence_basis"] = sid.map(L.evidence_basis).fillna("")
    inv["proposal_gps_candidate_id"] = sid.map(prop.gps_candidate_id).fillna("")
    inv["proposal_caution_reasons"] = sid.map(prop.caution_reasons).fillna("")
    inv["proposal_route_order_result"] = sid.map(prop.route_order_result).fillna("")
    applied = sid.map(L.coordinates_applied).fillna(False).astype(bool)
    inv["coordinate_correction_applied"] = applied
    # working coordinates: official everywhere, the GPS candidate's own coordinate where approved
    inv["working_lat"] = inv.official_lat
    inv["working_lon"] = inv.official_lon
    cid = inv.loc[applied, "proposal_gps_candidate_id"]
    inv.loc[applied, "working_lat"] = cand.loc[cid, "lat"].to_numpy()
    inv.loc[applied, "working_lon"] = cand.loc[cid, "lon"].to_numpy()
    inv["working_coordinate_source"] = np.where(applied, "approved GPS correction (" + inv.decision_item_id + ", " + inv.proposal_gps_candidate_id + ")",
                                                "official GTFS v32")
    inv["working_shift_from_official_m"] = np.where(applied, inv.proposed_shift_m, 0.0)
    G = log[log.review_priority == "group"]
    gmem = {m: g for g, ms in zip(G.stop_or_group_id, G.member_stop_ids) for m in ms.split()}
    inv["physical_group_status"] = np.where(inv.physical_stop_group_id.notna() & (inv.physical_stop_group_id != ""),
                                            "accepted (metadata only; stop, coordinates and timetable unchanged)", "")
    inv["physical_stop_group_id"] = inv.physical_stop_group_id.fillna("")
    X = log[log.review_priority == "info"]
    xmem = {m: x for x, ms in zip(X.item_id, X.member_stop_ids) for m in ms.split()}
    inv["excluded_pair_id"] = sid.map(xmem).fillna("")
    inv["excluded_pair_note"] = np.where(inv.excluded_pair_id != "", "suspected duplicate that is also an opposite-direction pair: kept separate, no group", "")
    inv["record_status"] = np.select(
        [applied, inv.coordinate_decision == "defer"],
        ["approved - working coordinate corrected", "deferred - official coordinate kept, proposal preserved"],
        "unchanged - no coordinate proposal")
    inv["inventory_version"] = VERSION
    assert set(gmem) == set(inv.gtfs_stop_id[inv.physical_stop_group_id != ""])
    return inv


def validate_inputs(a, reg, inv12d, val12d, p2, grp, pairs, cand, stops):
    c = {}
    p1, p2r, gr, info = (reg[reg.review_priority == k] for k in ("P1", "P2", "group", "info"))
    c["register_counts_72_7_20_10"] = (len(p1), len(p2r), len(gr), len(info)) == (72, 7, 20, 10)
    c["register_item_ids_unique"] = bool(reg.item_id.is_unique)
    c["register_decisions_all_pending_or_na"] = bool((reg[reg.review_priority != "info"].human_decision == "pending").all()
                                                     and (info.human_decision == "not_applicable").all())
    props = reg[reg.review_priority.isin(["P1", "P2"])]
    c["proposal_stop_ids_exist_in_gtfs"] = bool(props.gtfs_stop_id.isin(stops.index).all())
    c["proposal_stop_ids_unique"] = bool(props.gtfs_stop_id.is_unique)
    c["official_text_equals_gtfs"] = bool((props.official_lat_gtfs.to_numpy() == stops.loc[props.gtfs_stop_id].stop_lat.to_numpy()).all()
                                          and (props.official_lon_gtfs.to_numpy() == stops.loc[props.gtfs_stop_id].stop_lon.to_numpy()).all())
    cc = cand.loc[props.gps_candidate_id]
    c["proposed_coords_equal_gps_candidate"] = bool(np.allclose(props.proposed_lat.astype(float), cc.lat, atol=1e-9, rtol=0)
                                                    and np.allclose(props.proposed_lon.astype(float), cc.lon, atol=1e-9, rtol=0))
    v = val12d.set_index("proposal_id")
    c["p1_caution_equals_1_2d_validation"] = bool((v.loc[p1.item_id].caution_level.to_numpy() == p1.caution_level.to_numpy()).all())
    c["p1_candidates_equal_1_2d_validation"] = bool((v.loc[p1.item_id].gps_candidate_id.to_numpy() == p1.gps_candidate_id.to_numpy()).all())
    p2c = p2[p2.p2_decision == "Potential correction requiring human confirmation"].set_index("gtfs_stop_id")
    c["p2_set_equals_1_2d_p2_review"] = set(p2r.gtfs_stop_id) == set(p2c.index)
    c["p2_candidates_equal_1_2d_p2_review"] = bool((p2c.loc[p2r.gtfs_stop_id].evidence_candidate_id.to_numpy() == p2r.gps_candidate_id.to_numpy()).all())
    members = sorted(" ".join(gr.gtfs_stop_id).split())
    c["group_members_equal_groups_file"] = members == sorted(grp.gtfs_stop_id) and set(gr.item_id) == set(grp.physical_stop_group_id)
    c["group_members_exist_in_gtfs"] = bool(pd.Series(members).isin(stops.index).all())
    pairset = {frozenset(p) for p in zip(pairs.stop_id_1, pairs.stop_id_2)}
    gm = grp.groupby("physical_stop_group_id").gtfs_stop_id.agg(list)
    c["no_group_contains_opposite_pair"] = not any(frozenset((m[i], m[j])) in pairset for m in gm for i in range(len(m)) for j in range(i + 1, len(m)))
    xs = [z.split() for z in info.gtfs_stop_id]
    c["excluded_pairs_are_opposite_pairs"] = all(frozenset(x) in pairset for x in xs)
    c["excluded_stops_not_in_groups"] = not ({m for x in xs for m in x} & set(grp.gtfs_stop_id))
    c["inventory_1_2d_is_all_gtfs_stops_once"] = bool(len(inv12d) == len(stops) and inv12d.gtfs_stop_id.is_unique and set(inv12d.gtfs_stop_id) == set(stops.index))
    c["inventory_1_2d_proposals_equal_register"] = set(inv12d.gtfs_stop_id[inv12d.proposed_lat.notna()]) == set(props.gtfs_stop_id)
    c["inventory_1_2d_nothing_applied"] = bool((~inv12d.proposal_applied.astype(bool)).all())
    e_fp = json.load(open(os.path.join(a.p12e, "fingerprints.json")))["after"]
    now = fingerprints({k: d for k, d in [("gtfs_v32", a.gtfs_dir), ("phase_1_2a", a.p12a), ("phase_1_2b", a.p12b), ("phase_1_2c", a.p12c), ("phase_1_2d", a.p12d)]})
    c["sources_unchanged_since_phase_1_2e"] = e_fp == now
    return c


def validate_outputs(inv, log, reg, cand, stops, stt_ids, pairs):
    c = {}
    I = inv.set_index("gtfs_stop_id")
    c["01_6862_unique_official_stops"] = bool(len(inv) == 6862 and inv.gtfs_stop_id.is_unique and set(inv.gtfs_stop_id) == set(stops.index))
    p1 = reg[reg.review_priority == "P1"]
    none_ids = set(p1.gtfs_stop_id[p1.caution_level == "none"])
    c["02_exactly_17_p1_corrections_applied"] = bool(inv.coordinate_correction_applied.sum() == 17 and set(inv.gtfs_stop_id[inv.coordinate_correction_applied]) == none_ids)
    minor = p1.gtfs_stop_id[p1.caution_level == "minor"]
    c["03_all_54_minor_deferred"] = bool(len(minor) == 54 and (I.loc[minor, "coordinate_decision"] == "defer").all() and not I.loc[minor, "coordinate_correction_applied"].any())
    r100 = p1.gtfs_stop_id[p1.item_id == "R100"].iloc[0]
    c["04_r100_deferred"] = bool(I.loc[r100, "coordinate_decision"] == "defer" and not I.loc[r100, "coordinate_correction_applied"]
                                 and I.loc[r100, "working_lat"] == I.loc[r100, "official_lat"])
    p2ids = reg.gtfs_stop_id[reg.review_priority == "P2"]
    c["05_all_7_p2_deferred"] = bool(len(p2ids) == 7 and (I.loc[p2ids, "coordinate_decision"] == "defer").all() and not I.loc[p2ids, "coordinate_correction_applied"].any())
    g = inv[inv.physical_stop_group_id != ""]
    c["06_20_groups_40_members"] = bool(g.physical_stop_group_id.nunique() == 20 and len(g) == 40 and (g.groupby("physical_stop_group_id").size() == 2).all())
    xs = {m for z in reg.gtfs_stop_id[reg.review_priority == "info"] for m in z.split()}
    pairset = {frozenset(p) for p in zip(pairs.stop_id_1, pairs.stop_id_2)}
    gm = g.groupby("physical_stop_group_id").gtfs_stop_id.agg(list)
    c["07_no_excluded_or_opposite_pair_grouped"] = bool(not (xs & set(g.gtfs_stop_id)) and len(xs) == 20
                                                        and not any(frozenset(m) in pairset for m in gm))
    c["08_gtfs_ids_and_timetable_refs_unchanged"] = bool(set(inv.gtfs_stop_id) == set(stops.index) and stt_ids <= set(inv.gtfs_stop_id)
                                                         and (I.loc[stops.index, "gtfs_stop_code"].to_numpy() == stops.stop_code.to_numpy()).all()
                                                         and (I.loc[stops.index, "stop_name"].to_numpy() == stops.stop_name.to_numpy()).all())
    na = inv[~inv.coordinate_correction_applied]
    c["09_non_approved_working_equals_official"] = bool((na.working_lat == na.official_lat).all() and (na.working_lon == na.official_lon).all()
                                                        and (na.working_coordinate_source == "official GTFS v32").all())
    ap = inv[inv.coordinate_correction_applied]
    cc = cand.loc[ap.proposal_gps_candidate_id]
    c["10_approved_working_equals_gps_coordinates_exactly"] = bool((ap.working_lat.to_numpy() == cc.lat.to_numpy()).all() and (ap.working_lon.to_numpy() == cc.lon.to_numpy()).all()
                                                                   and np.allclose(ap.working_lat, ap.proposed_lat, atol=1e-9, rtol=0))
    c["11_original_gtfs_coordinates_preserved"] = bool((I.loc[stops.index, "gtfs_stop_lat_original"].to_numpy() == stops.stop_lat.to_numpy()).all()
                                                       and (I.loc[stops.index, "gtfs_stop_lon_original"].to_numpy() == stops.stop_lon.to_numpy()).all()
                                                       and (I.loc[stops.index, "official_lat"].to_numpy() == stops.stop_lat.map(float).to_numpy()).all()
                                                       and (I.loc[stops.index, "official_lon"].to_numpy() == stops.stop_lon.map(float).to_numpy()).all())
    c["decision_log_109_rows"] = bool(len(log) == 109 and log.item_id.is_unique)
    c["decision_counts"] = log.decision.value_counts().to_dict()
    c["record_status_counts"] = inv.record_status.value_counts().to_dict()
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ["gtfs-dir", "p12a", "p12b", "p12c", "p12d", "p12e", "out"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    SRC = {"gtfs_v32": a.gtfs_dir, "phase_1_2a": a.p12a, "phase_1_2b": a.p12b, "phase_1_2c": a.p12c, "phase_1_2d": a.p12d, "phase_1_2e": a.p12e}
    for d in SRC.values():
        if os.path.abspath(a.out).startswith(os.path.abspath(d) + os.sep) or os.path.abspath(a.out) == os.path.abspath(d):
            sys.exit("output folder must not be inside a source folder")
    fp_before = fingerprints(SRC)
    reg = pd.read_csv(os.path.join(a.p12e, "phase_1_2e_approval_register.csv"), dtype={"gtfs_stop_id": str, "official_lat_gtfs": str, "official_lon_gtfs": str})
    inv12d = pd.read_csv(os.path.join(a.p12d, "stop_inventory_phase_1_3_proposed.csv"), dtype={"gtfs_stop_id": str, "gtfs_stop_code": str, "gtfs_stop_lat_original": str,
                                                                                            "gtfs_stop_lon_original": str, "opposite_stop_id": str})
    val12d = pd.read_csv(os.path.join(a.p12d, "coordinate_correction_validation.csv"), dtype={"gtfs_stop_id": str})
    p2 = pd.read_csv(os.path.join(a.p12d, "p2_misplaced_review.csv"), dtype={"gtfs_stop_id": str})
    grp = pd.read_csv(os.path.join(a.p12d, "physical_stop_groups.csv"), dtype={"gtfs_stop_id": str})
    pairs = pd.read_csv(os.path.join(a.p12b, "opposite_direction_pairs.csv"), dtype={"stop_id_1": str, "stop_id_2": str})
    cand = pd.read_csv(os.path.join(a.p12a, "candidate_stops.csv"), usecols=["candidate_id", "lat", "lon"], float_precision="round_trip").set_index("candidate_id")
    stops = pd.read_csv(os.path.join(a.gtfs_dir, "stops.txt"), dtype=str).set_index("stop_id")
    stt_ids = set(pd.read_csv(os.path.join(a.gtfs_dir, "stop_times.txt"), dtype=str, usecols=["stop_id"]).stop_id)

    inputs = validate_inputs(a, reg, inv12d, val12d, p2, grp, pairs, cand, stops)
    if not all(v for v in inputs.values()):
        json.dump(inputs, sys.stderr, indent=1)
        sys.exit("input validation failed: nothing applied")
    os.makedirs(a.out, exist_ok=True)
    log = build_decision_log(reg)
    inv = build_inventory(inv12d, reg, log, cand)
    outputs = validate_outputs(inv, log, reg, cand, stops, stt_ids, pairs)
    outputs["official_numeric_reparsed_from_gtfs_text"] = inv.attrs["official_numeric_reparsed"]
    outputs["official_numeric_max_abs_diff_deg_vs_1_2d"] = inv.attrs["official_numeric_max_abs_diff_deg"]
    fp_after = fingerprints(SRC)
    outputs["12_no_source_file_modified"] = fp_before == fp_after
    ok = all(v for k, v in outputs.items() if k[:2].isdigit() or k.startswith("decision_log"))
    if not ok:
        json.dump(outputs, sys.stderr, indent=1, default=str)
        sys.exit("output validation failed: files not written")
    inv.to_csv(os.path.join(a.out, "stop_inventory_phase_1_2f_approved.csv"), index=False)
    log.to_csv(os.path.join(a.out, "phase_1_2f_decision_log.csv"), index=False)
    json.dump({"before": fp_before, "after": fp_after, "unchanged": fp_before == fp_after}, open(os.path.join(a.out, "fingerprints.json"), "w"), indent=1)
    json.dump({"input_checks": inputs, "output_checks": outputs, "policy": {f"{k[0]}|{k[1]}": v for k, v in POLICY.items()},
               "command": " ".join(sys.argv)}, open(os.path.join(a.out, "phase_1_2f_checks.json"), "w"), indent=1, default=str)
    print(json.dumps({"inputs_ok": all(inputs.values()), **outputs}, default=str))


if __name__ == "__main__":
    main()
