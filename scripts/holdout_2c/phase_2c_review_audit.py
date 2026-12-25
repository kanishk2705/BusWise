"""Phase 2C independent-review audit. Reads the existing Phase 2C outputs (never rewrites them) and the frozen
references, and writes the review deliverables:
  phase_2c_status_reconciliation.csv, phase_2c_ambiguous_partial_audit.csv, phase_2c_nonpositive_geometry_audit.csv,
  phase_2c_feature_schema_audit.json, phase_2c_feature_join_audit.json, phase_2c_batch_audit.json
No model is loaded: the frozen model interface is read from the freeze record, from phase_2b_train.BASE_FEATURES and from
the text header line `feature_names=` of the frozen model file (read as text; LightGBM is never imported)."""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
LABEL_STATUSES = ["strong_attachment", "acceptable_with_caution", "partial_run", "ambiguous_attachment"]
ALL_STATUSES = LABEL_STATUSES + ["unmatched_run", "insufficient_gps_evidence", "rejected_data_quality"]

# Canonical decision rules, exactly as implemented in phase_2c_holdout.attachment_status (first match wins).
RULES = [
    ("R01", "rejected_data_quality", "route_id missing, or every point an invalid coordinate",
     lambda r: r.route_id.isna() | (r.route_id.astype(str) == "") | (r.invalid_points == r.n_points)),
    ("R02", "unmatched_run", "live route_id has no frozen reference line with a GTFS stop sequence",
     lambda r: r.run_class == "route_not_in_frozen_reference"),
    ("R03", "unmatched_run", "frozen run class reverse_direction", lambda r: r.run_class == "reverse_direction"),
    ("R04", "unmatched_run", "frozen run class off_path", lambda r: r.run_class == "off_path"),
    ("R05", "rejected_data_quality", "frozen run class mixed_direction", lambda r: r.run_class == "mixed_direction"),
    ("R06", "insufficient_gps_evidence", "frozen run class short_or_stationary", lambda r: r.run_class == "short_or_stationary"),
    ("R07", "unmatched_run", "frozen 1.3B association no_pattern_match", lambda r: r.pattern_association == "no_pattern_match"),
    ("R08", "ambiguous_attachment", "frozen 1.3B association tied", lambda r: r.pattern_association == "tied"),
    ("R09", "partial_run", "unique association and frozen run class partial_trip",
     lambda r: (r.pattern_association == "unique") & (r.run_class == "partial_trip")),
    ("R10", "strong_attachment", "unique, full_trip, best share >= 0.95, frozen route confidence high or medium",
     lambda r: (r.pattern_association == "unique") & (r.run_class == "full_trip") & (r.best_pattern_share >= 0.95) & r.route_confidence_frozen.isin(["high", "medium"])),
    ("R11", "acceptable_with_caution", "unique, full_trip, otherwise",
     lambda r: (r.pattern_association == "unique") & (r.run_class == "full_trip")),
]
REASON_PREFIX = {"R01": "route_id missing", "R02": "live route_id has no frozen", "R03": "moves against", "R04": "fewer than half", "R05": "moves both ways",
                 "R06": "fewer than 10 projected", "R07": "no frozen pattern within", "R08": "tied frozen patterns", "R09": "unique frozen pattern; covers",
                 "R10": "unique frozen pattern, full trip, share >= 0.95", "R11": "unique frozen pattern, full trip; share"}


def assign(RA):
    """Re-derive each run's status from its recorded evidence; returns first-matching rule and the number of rules matched."""
    M = np.column_stack([f(RA).fillna(False).to_numpy(bool) for *_, f in RULES])
    first = np.where(M.any(axis=1), M.argmax(axis=1), -1)
    rule = np.array([RULES[i][0] if i >= 0 else "" for i in first], dtype=object)
    status = np.array([RULES[i][1] if i >= 0 else "" for i in first], dtype=object)
    return rule, status, M


def status_reconciliation(RA, L, out):
    rule, status, M = assign(RA)
    RA = RA.assign(rule_id=rule, status_rederived=status)
    rows = []
    earlier = np.zeros(len(RA), bool)
    for i, (rid, st, cond, _) in enumerate(RULES):
        sel = rule == rid
        rows.append({"record": "rule", "rule_id": rid, "final_status": st, "condition": cond, "runs_condition_true": int(M[:, i].sum()),
                     "runs_assigned_by_this_rule": int(sel.sum()), "condition_true_but_earlier_rule_won": int((M[:, i] & earlier).sum()),
                     "produces_labels": st in LABEL_STATUSES, "passage_labels": int(RA.passage_labels[sel].sum()), "arrival_labels": int(RA.arrival_labels[sel].sum()),
                     "reason_text_matches_rule": int(RA.status_reason[sel].astype(str).str.startswith(REASON_PREFIX[rid]).sum())})
        earlier |= M[:, i]
    for st in ALL_STATUSES:
        sel = RA.attachment_status == st
        rows.append({"record": "status", "final_status": st, "rules": ";".join(r for r, s, *_ in RULES if s == st), "runs_assigned_by_this_rule": int(sel.sum()),
                     "produces_labels": st in LABEL_STATUSES, "passage_labels": int(RA.passage_labels[sel].sum()),
                     "passage_labels_in_label_file": int((L.attachment_status == st).sum()), "arrival_labels": int(RA.arrival_labels[sel].sum())})
    for (d, st), n in RA.groupby(["service_date", "attachment_status"]).size().items():
        rows.append({"record": "status_by_date", "service_date": d, "final_status": st, "runs_assigned_by_this_rule": int(n),
                     "passage_labels": int(RA.passage_labels[(RA.service_date == d) & (RA.attachment_status == st)].sum())})
    lab = RA.produces_labels
    checks = {
        "candidate_runs": int(len(RA)), "unique_run_ids": bool(RA.run.is_unique), "distinct_final_statuses": int(RA.attachment_status.nunique()),
        "decision_rules": len(RULES),
        "every_run_has_one_status": bool(RA.attachment_status.isin(ALL_STATUSES).all()),
        "every_run_has_a_reason": bool((RA.status_reason.astype(str).str.len() > 0).all()),
        "every_run_matches_a_rule": bool((rule != "").all()),
        "rederived_equals_recorded": int((status == RA.attachment_status.to_numpy()).sum()),
        "reason_text_matches_first_rule": int(sum(str(t).startswith(REASON_PREFIX[r]) for t, r in zip(RA.status_reason, rule))),
        "status_counts_sum": int(RA.attachment_status.value_counts().sum()),
        "label_producing_runs": int(lab.sum()), "label_producing_runs_rederived": int(np.isin(status, LABEL_STATUSES).sum()),
        "runs_appearing_in_label_file": int(L.run.nunique()), "label_runs_all_label_producing": bool(L.run.isin(RA.run[lab]).all()),
        "ambiguous_runs": int((RA.attachment_status == "ambiguous_attachment").sum()),
        "ambiguous_runs_with_labels": int(L.run[L.attachment_status == "ambiguous_attachment"].nunique()),
        "ambiguous_labels": int((L.attachment_status == "ambiguous_attachment").sum()),
        "non_label_runs_with_any_label": int((~lab & ((RA.passage_labels > 0) | (RA.arrival_labels > 0))).sum()),
        "non_label_runs_in_label_file": int(L.run.isin(RA.run[~lab]).sum()),
        "association_present_for_mixed_or_short_runs": int((RA.pattern_association.notna() & RA.run_class.isin(["mixed_direction", "short_or_stationary"])).sum()),
        "association_present_for_non_full_partial_runs": int((RA.pattern_association.notna() & ~RA.run_class.isin(["full_trip", "partial_trip"])).sum()),
    }
    for k, v in checks.items():
        rows.append({"record": "check", "condition": k, "runs_assigned_by_this_rule": v if not isinstance(v, bool) else int(v)})
    pd.DataFrame(rows).to_csv(os.path.join(out, "phase_2c_status_reconciliation.csv"), index=False)
    return checks


def ambiguous_partial(L, RA, S, cfgB, out):
    rows = []
    g = L.groupby(["attachment_status", "route_confidence", "service_date", "quality_tier"]).size()
    for (st, rc, d, q), n in g.items():
        rows.append({"record": "count", "attachment_status": st, "route_confidence": rc, "service_date": d, "quality_tier": q, "labels": int(n)})
    for st, n in L.attachment_status.value_counts().items():
        rows.append({"record": "count_total", "attachment_status": st, "labels": int(n), "runs": int(L.run[L.attachment_status == st].nunique())})
    j = L[["run", "attachment_status", "run_class", "pattern_association", "pattern_id"]].merge(
        RA[["run", "attachment_status", "run_class", "pattern_association", "pattern_candidates", "matched_pattern_id"]], on="run", how="left", suffixes=("", "_run"))
    amb = j.attachment_status == "ambiguous_attachment"
    par = j.attachment_status == "partial_run"
    checks = {
        "labels_status_equals_run_status": int((j.attachment_status == j.attachment_status_run).sum()), "labels": int(len(j)),
        "ambiguous_labels": int(amb.sum()), "ambiguous_labels_flagged_tied": int((j.pattern_association[amb] == "tied").sum()),
        "ambiguous_labels_with_two_or_more_candidates": int((j.pattern_candidates[amb].astype(str).str.count(";") >= 1).sum()),
        "ambiguous_labels_on_first_candidate": int((j.pattern_id[amb].astype(str) == j.pattern_candidates[amb].astype(str).str.split(";").str[0]).sum()),
        "tied_labels_not_ambiguous": int(((j.pattern_association == "tied") & ~amb).sum()),
        "partial_labels": int(par.sum()), "partial_labels_run_class_partial": int((j.run_class[par] == "partial_trip").sum()),
        "partial_trip_labels_not_partial_or_ambiguous": int(((j.run_class == "partial_trip") & ~(par | amb)).sum()),
        "full_trip_labels_with_partial_status": int(((j.run_class == "full_trip") & par).sum()),
        "strong_or_caution_labels_not_unique_full": int((j.attachment_status.isin(["strong_attachment", "acceptable_with_caution"]) &
                                                          ~((j.pattern_association == "unique") & (j.run_class == "full_trip"))).sum()),
        "pairs_not_consecutive": int((L.to_scheduled_order - L.from_scheduled_order != 1).sum()),
    }
    # common-stop evidence: both endpoints of every ambiguous label are slots of EVERY tied pattern (same stop ID, same
    # visit occurrence, measure within the frozen common_stop_tolerance_m of the representative's measure), as common_slots requires
    tol = cfgB["pattern_association"]["common_stop_tolerance_m"]
    A = L[L.attachment_status == "ambiguous_attachment"][["pair_id", "run", "pattern_id", "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id",
                                                          "to_gtfs_stop_id", "from_visit_occurrence", "to_visit_occurrence"]].merge(RA[["run", "pattern_candidates"]], on="run")
    io = S[S.route_order_status == "in_order"][["pattern_id", "scheduled_order", "gtfs_stop_id", "visit_occurrence", "measure_on_reference_m"]].copy()
    io["pattern_id"] = io.pattern_id.astype(str)
    rep = io.set_index(["pattern_id", "scheduled_order"]).measure_on_reference_m
    bad = 0
    checked = 0
    for end in ("from", "to"):
        a = A[["pair_id", "pattern_id", f"{end}_scheduled_order", f"{end}_gtfs_stop_id", f"{end}_visit_occurrence", "pattern_candidates"]].copy()
        a["m_rep"] = rep.reindex(pd.MultiIndex.from_arrays([a.pattern_id.astype(str), a[f"{end}_scheduled_order"].astype(int)])).to_numpy()
        a["cand"] = a.pattern_candidates.astype(str).str.split(";")
        a = a.explode("cand")
        m = a.merge(io.rename(columns={"pattern_id": "cand", "gtfs_stop_id": f"{end}_gtfs_stop_id", "visit_occurrence": f"{end}_visit_occurrence"}),
                    on=["cand", f"{end}_gtfs_stop_id", f"{end}_visit_occurrence"], how="left")
        m["ok"] = (m.measure_on_reference_m - m.m_rep).abs() <= tol
        okc = m.groupby(["pair_id", "cand"]).ok.any()
        checked += len(okc)
        bad += int((~okc).sum())
    checks["ambiguous_endpoint_candidate_checks"] = int(checked)
    checks["ambiguous_endpoints_not_common_to_all_tied_patterns"] = int(bad)
    for k, v in checks.items():
        rows.append({"record": "check", "attachment_status": k, "labels": v})
    sub = L.assign(nonpos_geom=L.flag_nonpositive_segment_length, unseen=L.segment_unseen_in_frozen_rows)
    for name, mask in (("all", np.ones(len(L), bool)), ("non_positive_geometry", sub.nonpos_geom), ("unseen_segment_history", sub.unseen),
                       ("upper_bound_le_0", L.travel_time_upper_s <= 0), ("non_positive_lower", L.non_positive_lower)):
        for st, n in L[mask].attachment_status.value_counts().items():
            rows.append({"record": "subgroup_by_status", "subgroup": name, "attachment_status": st, "labels": int(n)})
    pd.DataFrame(rows).to_csv(os.path.join(out, "phase_2c_ambiguous_partial_audit.csv"), index=False)
    return checks


def nonpositive(L, RA, S, frows, out):
    s = S.sort_values(["pattern_id", "scheduled_order"])[["pattern_id", "scheduled_order", "gtfs_stop_id", "measure_on_reference_m", "route_order_status", "visit_occurrence"]].copy()
    s["pattern_id"] = s.pattern_id.astype(str)
    N = L[L.flag_nonpositive_segment_length]
    seg = N.groupby(["pattern_id", "from_scheduled_order", "to_scheduled_order"]).agg(
        route_id=("route_id", "first"), from_gtfs_stop_id=("from_gtfs_stop_id", "first"), to_gtfs_stop_id=("to_gtfs_stop_id", "first"),
        label_segment_length_m=("segment_length_m", "first"), label_segment_length_distinct=("segment_length_m", "nunique"),
        holdout_labels=("pair_id", "size"), runs=("run", "nunique"), dates=("service_date", "nunique"),
        statuses=("attachment_status", lambda x: ";".join(f"{k}:{v}" for k, v in x.value_counts().items())),
        lower_min_s=("travel_time_lower_s", "min"), lower_median_s=("travel_time_lower_s", "median"), lower_max_s=("travel_time_lower_s", "max"),
        upper_min_s=("travel_time_upper_s", "min"), upper_median_s=("travel_time_upper_s", "median"), upper_max_s=("travel_time_upper_s", "max"),
        upper_le_0_labels=("travel_time_upper_s", lambda x: int((x <= 0).sum())), non_positive_lower_labels=("non_positive_lower", "sum")).reset_index()
    seg["pattern_id"] = seg.pattern_id.astype(str)
    f = s.rename(columns={"scheduled_order": "from_scheduled_order", "gtfs_stop_id": "frozen_from_stop_id", "measure_on_reference_m": "frozen_from_measure_m",
                          "route_order_status": "frozen_from_order_status", "visit_occurrence": "from_occ"})
    t = s.rename(columns={"scheduled_order": "to_scheduled_order", "gtfs_stop_id": "frozen_to_stop_id", "measure_on_reference_m": "frozen_to_measure_m",
                          "route_order_status": "frozen_to_order_status", "visit_occurrence": "to_occ"})
    seg = seg.merge(f.drop(columns="from_occ"), on=["pattern_id", "from_scheduled_order"], how="left").merge(t.drop(columns="to_occ"), on=["pattern_id", "to_scheduled_order"], how="left")
    seg["frozen_segment_length_m"] = seg.frozen_to_measure_m - seg.frozen_from_measure_m
    seg["length_equals_frozen"] = np.isclose(seg.label_segment_length_m, seg.frozen_segment_length_m, atol=1e-6) & (seg.label_segment_length_distinct == 1)
    seg["stops_equal_frozen"] = (seg.from_gtfs_stop_id.astype(str) == seg.frozen_from_stop_id.astype(str)) & (seg.to_gtfs_stop_id.astype(str) == seg.frozen_to_stop_id.astype(str))
    seg["geometry_class"] = np.where(seg.frozen_segment_length_m < 0, "negative_length", "zero_length")
    fr = frows.groupby(["pattern_id", "from_scheduled_order"]).agg(frozen_period_labels=("upper", "size"), frozen_period_upper_le_0=("upper", lambda x: int((x <= 0).sum())))
    seg = seg.join(fr, on=["pattern_id", "from_scheduled_order"])
    seg[["frozen_period_labels", "frozen_period_upper_le_0"]] = seg[["frozen_period_labels", "frozen_period_upper_le_0"]].fillna(0).astype(int)
    seg.insert(0, "record", "segment")
    U = L[L.travel_time_upper_s <= 0][["pair_id", "run", "vehicle_id", "service_date", "route_id", "pattern_id", "from_scheduled_order", "to_scheduled_order",
                                       "from_gtfs_stop_id", "to_gtfs_stop_id", "segment_length_m", "travel_time_lower_s", "travel_time_upper_s", "from_lower_ts",
                                       "from_upper_ts", "to_lower_ts", "to_upper_ts", "attachment_status", "quality_tier", "flag_nonpositive_segment_length"]].copy()
    U.insert(0, "record", "label_upper_le_0")
    pd.concat([seg, U], ignore_index=True).to_csv(os.path.join(out, "phase_2c_nonpositive_geometry_audit.csv"), index=False)
    flag_ok = bool((L.flag_nonpositive_segment_length == (L.segment_length_m <= 0)).all())
    return {"segments": int(len(seg)), "labels": int(len(N)), "negative_length_segments": int((seg.geometry_class == "negative_length").sum()),
            "zero_length_segments": int((seg.geometry_class == "zero_length").sum()), "all_lengths_equal_frozen": bool(seg.length_equals_frozen.all()),
            "all_stops_equal_frozen": bool(seg.stops_equal_frozen.all()), "every_label_flag_correct": flag_ok,
            "labels_upper_le_0": int(len(U)), "upper_le_0_all_on_flagged_segments": bool(U.flag_nonpositive_segment_length.all()),
            "segments_with_frozen_period_labels": int((seg.frozen_period_labels > 0).sum()), "frozen_period_labels_on_these_segments": int(seg.frozen_period_labels.sum()),
            "frozen_period_upper_le_0_on_these_segments": int(seg.frozen_period_upper_le_0.sum()),
            "any_negative_label_length_made_positive": bool(((seg.frozen_segment_length_m < 0) & (seg.label_segment_length_m > 0)).any())}


def feature_audits(L, work, p2a_work, R, out):
    import phase_2a_common as C2A
    import phase_2a_features as F2A
    sys.path.insert(0, os.path.join(REPO, "scripts", "modelling_2b"))
    import phase_2b_train as T2B
    fr = json.load(open(os.path.join(R, "modelling_phase2b", "final", "phase_2b_freeze_record.json")))
    header = next(l for l in open(os.path.join(R, "modelling_phase2b", "final", "refit_A", "model.txt")) if l.startswith("feature_names="))
    model_names = header.strip().split("=", 1)[1].split(" ")
    schema = {}
    res = {"frozen_interface": {"freeze_record_features": fr["features"], "base_features": list(T2B.BASE_FEATURES), "model_file_feature_names": model_names,
                                "all_three_identical_and_ordered": fr["features"] == list(T2B.BASE_FEATURES) == model_names,
                                "n_features": len(model_names), "training_matrix_dtype": "float32 (phase_2b_train.build_rows: R[BASE_FEATURES].to_numpy(np.float32))",
                                "route_feature_in_interface": any("route" in c for c in model_names), "seg_in_interface": "seg" in model_names,
                                "how_read": "freeze record JSON, phase_2b_train.BASE_FEATURES, and the text line 'feature_names=' of the frozen model file; LightGBM not imported, model not loaded"}}
    for name in ("primary", "alternative"):
        p = os.path.join(work, f"holdout_feature_rows_{name}.parquet")
        sc = pq.read_schema(p)
        types = {f.name: str(f.type) for f in sc}
        miss = [c for c in model_names if c not in types]
        res[name] = {"file": os.path.basename(p), "rows": pq.read_metadata(p).num_rows, "missing_model_columns": miss,
                     "model_column_types": {c: types.get(c) for c in model_names},
                     "all_model_columns_float32": all(types.get(c) == "float" for c in model_names),
                     "extra_columns_not_model_inputs": [c for c in types if c not in model_names],
                     "matrix_build": "X = rows[model_feature_names].to_numpy(np.float32) gives the frozen column order; no other column is passed"}
    Fe = pd.read_parquet(os.path.join(work, "holdout_feature_rows_primary.parquet"))
    unseen = Fe.segment_unseen_in_frozen_rows.to_numpy(bool)
    hist_cols = ["h_seg_q25", "h_seg_q50", "h_seg_q75", "h_segh_q50", "h_segdh_q50", "lag7_segh_q50"]
    n_cols = ["h_seg_n", "h_segh_n", "h_segdh_n"]
    # frozen representation of 'no segment history': training rows of the first fit date whose segment had no earlier label
    fz = T2B.build_rows(p2a_work, ["2026-11-15"], "2026-11-29", 1.0)
    Xf = pd.DataFrame(fz["X"], columns=T2B.BASE_FEATURES)
    fz_unseen = Xf.h_seg_n.to_numpy() == 0
    res["unseen_segments"] = {
        "rows": int(unseen.sum()), "segments": int(Fe[unseen].groupby(["pattern_id", "from_scheduled_order"]).ngroups),
        "segment_codes_above_frozen_max": bool((Fe.seg[unseen] > Fe.seg[~unseen].max()).all()) if (~unseen).any() else None,
        "seg_is_model_input": "seg" in model_names,
        "history_quantiles_all_nan": bool(Fe.loc[unseen, hist_cols[:5]].isna().all().all()),
        "history_counts_all_zero": bool((Fe.loc[unseen, n_cols] == 0).all().all()),
        "ha_level_counts": Fe.ha_level[unseen].value_counts().to_dict(),
        "ha_init_finite_positive": bool(np.isfinite(Fe.ha_init[unseen]).all() and (Fe.ha_init[unseen] > 0).all()),
        "h_pace_len_finite": bool(np.isfinite(Fe.h_pace_len[unseen]).all()),
        "frozen_training_rows_without_segment_history_2026_11_15": int(fz_unseen.sum()),
        "frozen_rows_same_representation": bool(Xf.loc[fz_unseen, hist_cols[:5]].isna().all().all() and (Xf.loc[fz_unseen, n_cols] == 0).all().all()),
        "traceable_to_frozen_stop_sequence": None,
    }
    S = pd.read_csv(os.path.join(R, "routes_phase1_3a", "reconstructed_stop_sequences.csv"), dtype={"pattern_id": str}, usecols=["pattern_id", "scheduled_order", "route_order_status"])
    k = set(zip(S.pattern_id[S.route_order_status == "in_order"], S.scheduled_order[S.route_order_status == "in_order"]))
    res["unseen_segments"]["traceable_to_frozen_stop_sequence"] = bool(all((p, int(o)) in k for p, o in zip(Fe.pattern_id[unseen], Fe.from_scheduled_order[unseen])))
    json.dump(res, open(os.path.join(out, "phase_2c_feature_schema_audit.json"), "w"), indent=1, default=str)
    # ---------------- join audit
    J = {}
    keys = ["pair_id", "run", "pattern_id", "from_scheduled_order", "to_scheduled_order", "service_date", "cutoff_ts", "label_available_ts", "attachment_status",
            "quality_tier", "flag_nonpositive_segment_length", "segment_unseen_in_frozen_rows", "seg"]
    for name in ("primary", "alternative"):
        F = pd.read_parquet(os.path.join(work, f"holdout_feature_rows_{name}.parquet"), columns=["holdout_rid"] + keys)
        m = L[["holdout_rid"] + keys].merge(F, on="holdout_rid", how="outer", suffixes=("_label", "_feature"), indicator=True)
        both = m._merge == "both"
        eq = {c: int((m.loc[both, c + "_label"].astype(str).to_numpy() == m.loc[both, c + "_feature"].astype(str).to_numpy()).sum()) if c not in ("from_scheduled_order", "cutoff_ts", "label_available_ts", "seg")
              else int(np.isclose(m.loc[both, c + "_label"].astype(float), m.loc[both, c + "_feature"].astype(float)).sum()) for c in keys}
        J[name] = {"label_rows": int(len(L)), "feature_rows": int(len(F)), "holdout_rid_unique_labels": bool(L.holdout_rid.is_unique), "holdout_rid_unique_features": bool(F.holdout_rid.is_unique),
                   "joined_one_to_one": int(both.sum()), "labels_without_features": int((m._merge == "left_only").sum()), "features_without_labels": int((m._merge == "right_only").sum()),
                   "fields_equal_after_join": eq}
    # real-time sources: referenced rows exist, have the same segment, and were available by the cutoff
    Fe = pd.read_parquet(os.path.join(work, "holdout_feature_rows_primary.parquet"), columns=["holdout_rid", "rid", "seg", "run", "cutoff_ts", "src_pb_label_ts", "src_pb_rid", "src_up_label_ts", "src_up_rid"])
    fr_rows = pq.read_table(os.path.join(p2a_work, "rows.parquet"), columns=["rid", "seg", "label_available_ts"]).to_pandas()
    pool = pd.concat([fr_rows, Fe[["rid", "seg"]].assign(label_available_ts=L.set_index("holdout_rid").label_available_ts.reindex(Fe.holdout_rid).to_numpy())], ignore_index=True).set_index("rid")
    has = Fe.src_pb_rid.notna()
    src = pool.reindex(Fe.src_pb_rid[has].astype(np.int64))
    hu = Fe.src_up_rid >= 0
    srcu = pool.reindex(Fe.src_up_rid[hu])
    runmap = Fe.set_index("rid").run
    J["real_time_sources"] = {
        "rows_with_previous_traversal": int(has.sum()), "previous_traversal_source_found": int(src.label_available_ts.notna().sum()),
        "previous_traversal_same_segment": int((src.seg.to_numpy() == Fe.seg[has].to_numpy()).sum()),
        "previous_traversal_label_ts_matches_source": int((src.label_available_ts.to_numpy() == Fe.src_pb_label_ts[has].to_numpy()).sum()),
        "previous_traversal_available_by_cutoff": int((Fe.src_pb_label_ts[has] <= Fe.cutoff_ts[has]).sum()),
        "previous_traversal_from_same_run": int((Fe.src_pb_rid[has].astype(np.int64).map(runmap).to_numpy() == Fe.run[has].to_numpy()).sum()),
        "rows_with_upstream": int(hu.sum()), "upstream_source_found": int(srcu.label_available_ts.notna().sum()),
        "upstream_available_by_cutoff": int((Fe.src_up_label_ts[hu] <= Fe.cutoff_ts[hu]).sum()),
        "upstream_same_run": int((Fe.src_up_rid[hu].map(runmap).to_numpy() == Fe.run[hu].to_numpy()).sum())}
    del fr_rows, pool
    # history tables: recompute from frozen labels only (dates < cap) with the frozen builder and compare value by value
    Fh = pq.read_table(os.path.join(p2a_work, "rows.parquet"), columns=["service_date", "seg", "cutoff_hour_ist", "daytype", "segment_length_m", "travel_time_lower_s", "travel_time_upper_s"]).to_pandas()
    Fh["service_date"] = Fh.service_date.astype(str)
    tmp = os.path.join(out, "_hist_recompute")
    F2A.hist_tables(Fh[Fh.service_date < "2026-12-18"], tmp)
    hdir = os.path.join(work, "features", "hist", "H=2026-12-18")
    eqt = {}
    for f in sorted(os.listdir(hdir)):
        a = pd.read_parquet(os.path.join(hdir, f))
        b = pd.read_parquet(os.path.join(tmp, f))
        eqt[f] = bool(a.shape == b.shape and a.equals(b))
    import shutil
    shutil.rmtree(tmp)
    s = pd.read_parquet(os.path.join(hdir, "seg.parquet"))
    J["history_tables"] = {"cap": "2026-12-18", "frozen_dates_used": [min(Fh.service_date), max(Fh.service_date[Fh.service_date < "2026-12-18"])],
                           "tables_identical_to_frozen_only_recompute": eqt, "seg_table_total_n": int(s.n.sum()),
                           "frozen_rows_before_cap": int((Fh.service_date < "2026-12-18").sum()), "holdout_dates_in_history": False,
                           "note": "every history table equals the frozen builder applied to frozen labels of dates < 2026-12-18 only; a holdout label in a table would change n or a quantile"}
    J["alternative_history"] = {"cap": "2026-12-03", "tables": "the frozen Phase 2A tables W/.cache/p2a/hist/H=2026-12-03 (Phase 2A manifest), unchanged"}
    json.dump(J, open(os.path.join(out, "phase_2c_feature_join_audit.json"), "w"), indent=1, default=str)
    return res, J


def batch_audit(work, L, out, logfile):
    rows = {}
    for f in sorted(glob.glob(os.path.join(work, "extract", "runs_b*.parquet"))):
        b = re.search(r"b(\d+)", os.path.basename(f)).group(1)
        n = pq.read_metadata(f).num_rows
        days = sorted(pd.read_parquet(f, columns=["day"]).day.unique().tolist()) if n else []
        p = pq.read_metadata(os.path.join(work, "extract", f"passage_b{b}.parquet")).num_rows
        rows[b] = {"runs": n, "days_in_batch": days, "passage_rows": p}
    total = sum(v["passage_rows"] for v in rows.values())
    log = open(logfile).read() if os.path.exists(logfile) else ""
    per_bucket_lines = {b: len(re.findall(rf"extract bucket {int(b)}:", log)) for b in rows}
    res = {"buckets": rows, "all_buckets_contain_all_six_days": all(v["days_in_batch"] == [0, 1, 2, 3, 4, 5] for v in rows.values() if v["runs"]),
           "passage_rows_in_extract_files": total, "passage_rows_in_label_file": int(len(L)), "label_file_equals_extract_files": total == len(L),
           "extract_log_lines_per_bucket": per_bucket_lines, "each_bucket_extracted_exactly_once": all(v == 1 for v in per_bucket_lines.values())}
    json.dump(res, open(os.path.join(out, "phase_2c_batch_audit.json"), "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/claude/results")
    ap.add_argument("--work", required=True)
    ap.add_argument("--p2a-work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.results
    T = os.path.join(R, "holdout_phase2c", "tables")
    os.makedirs(a.out, exist_ok=True)
    RA = pd.read_csv(os.path.join(T, "phase_2c_run_attachment.csv.gz"), dtype={"route_id": str, "vehicle_id": str, "trip_id": str, "matched_pattern_id": str,
                                                                              "pattern_candidates": str, "pattern_association": str}, keep_default_na=False, na_values=[""])
    RA["produces_labels"] = RA.produces_labels.astype(str) == "True"
    L = pd.read_parquet(os.path.join(T, "phase_2c_holdout_labels.parquet"))
    L["pattern_id"] = L.pattern_id.astype(str)
    S = pd.read_csv(os.path.join(R, "routes_phase1_3a", "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str, "pattern_id": str}, float_precision="round_trip")
    cfgB = json.load(open(os.path.join(REPO, "scripts", "arrivals", "phase_1_3b_config.json")))
    summary = {"status": status_reconciliation(RA, L, a.out)}
    summary["ambiguous_partial"] = ambiguous_partial(L, RA, S, cfgB, a.out)
    fr = pq.read_table(os.path.join(a.p2a_work, "rows.parquet"), columns=["pattern_id", "from_scheduled_order", "travel_time_upper_s"]).to_pandas().rename(columns={"travel_time_upper_s": "upper"})
    fr["pattern_id"] = fr.pattern_id.astype(str)
    summary["nonpositive"] = nonpositive(L, RA, S, fr, a.out)
    del fr
    summary["batch"] = batch_audit(a.work, L, a.out, os.path.join(R, "holdout_phase2c", "logs", "pipeline_extract.log"))
    Lj = L[["holdout_rid", "pair_id", "run", "pattern_id", "from_scheduled_order", "to_scheduled_order", "service_date", "cutoff_ts", "label_available_ts",
            "attachment_status", "quality_tier", "flag_nonpositive_segment_length", "segment_unseen_in_frozen_rows", "seg"]].copy()
    del L, RA
    sch, J = feature_audits(Lj, a.work, a.p2a_work, R, a.out)
    summary["feature_schema"] = {"identical_interface": sch["frozen_interface"]["all_three_identical_and_ordered"], "primary_missing": sch["primary"]["missing_model_columns"],
                                 "primary_float32": sch["primary"]["all_model_columns_float32"], "unseen": sch["unseen_segments"]}
    summary["feature_join"] = {k: v for k, v in J.items() if k != "history_tables"} | {"history_identical": all(J["history_tables"]["tables_identical_to_frozen_only_recompute"].values())}
    json.dump(summary, open(os.path.join(a.out, "phase_2c_review_audit_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
