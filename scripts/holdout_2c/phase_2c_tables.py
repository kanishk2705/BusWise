"""Phase 2C deliverable tables from the pipeline work folder (labels, run attachment, exceptions, coverage).
Reads no model output and no Phase 2A/2B metric."""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
LABEL_STATUSES = ["strong_attachment", "acceptable_with_caution", "partial_run", "ambiguous_attachment"]
ALL_STATUSES = LABEL_STATUSES + ["unmatched_run", "insufficient_gps_evidence", "rejected_data_quality"]


def cat_all(pattern, columns=None):
    fs = [f for f in sorted(glob.glob(pattern)) if pq.read_metadata(f).num_rows]
    return pd.concat([pd.read_parquet(f, columns=columns) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--p13a", required=True)
    ap.add_argument("--p2a-work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(os.path.join(HERE, "phase_2c_config.json")))
    dates = cfg["holdout"]["dates"]
    RA = pd.read_parquet(os.path.join(a.work, "run_attachment.parquet"))
    L = pd.read_parquet(os.path.join(a.work, "holdout_passage_labels_with_context.parquet"))
    AR = cat_all(os.path.join(a.work, "extract", "arrival_b*.parquet"))
    DW = cat_all(os.path.join(a.work, "extract", "dwell_b*.parquet"))
    PX = cat_all(os.path.join(a.work, "extract", "pair_exceptions_b*.parquet"), ["service_date", "pair_status"])
    VI = cat_all(os.path.join(a.work, "extract", "visits_b*.parquet"), ["run", "service_date", "evidence_category"])
    for c in ("service_date", "evidence_category"):
        VI[c] = VI[c].astype("category")
    PX["pair_status"] = PX.pair_status.astype("category")
    S = pd.read_csv(os.path.join(a.p13a, "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str}, usecols=["route_id", "route_short_name", "pattern_id", "scheduled_order", "gtfs_stop_id", "route_confidence"])
    # ---------------- run attachment
    cnt_p = L.groupby("run").size()
    cnt_a = AR.groupby("run").size() if len(AR) else pd.Series(dtype=int)
    cnt_v = VI.groupby("run").size() if len(VI) else pd.Series(dtype=int)
    RA["expected_visits"] = RA.run.map(cnt_v).fillna(0).astype(int)
    RA["passage_labels"] = RA.run.map(cnt_p).fillna(0).astype(int)
    RA["arrival_labels"] = RA.run.map(cnt_a).fillna(0).astype(int)
    cols = ["run", "service_date", "vehicle_id", "route_id", "trip_id", "t0", "t1", "n_points", "raw_file", "raw_row_min", "raw_row_max", "start_reason",
            "max_internal_gap_s", "invalid_points", "run_class", "n_projected", "span_frac", "forward_frac", "reference", "pattern_association",
            "best_pattern_share", "pattern_candidates", "matched_pattern_id", "route_confidence_frozen", "attachment_status", "status_reason",
            "produces_labels", "expected_visits", "passage_labels", "arrival_labels"]
    RA[cols].sort_values("run").to_csv(os.path.join(a.out, "phase_2c_run_attachment.csv.gz"), index=False)
    # ---------------- exceptions: every run that yields no labels, every ambiguous run, every route ID without a frozen reference
    EX = RA[~RA.produces_labels | (RA.attachment_status == "ambiguous_attachment")][cols].copy()
    EX.insert(0, "exception_level", "run")
    rt = RA[RA.run_class == "route_not_in_frozen_reference"].groupby("route_id").agg(runs=("run", "size"), points=("n_points", "sum"),
                                                                                       dates=("service_date", "nunique")).reset_index()
    rt["exception_level"] = "route"
    rt["attachment_status"] = "unmatched_run"
    rt["status_reason"] = "live route_id with no frozen reference line and GTFS stop sequence (" + rt.runs.astype(str) + " runs on " + rt.dates.astype(str) + " dates)"
    EX = pd.concat([EX, rt[["exception_level", "route_id", "attachment_status", "status_reason", "runs", "points"]]], ignore_index=True)
    EX.to_csv(os.path.join(a.out, "phase_2c_run_attachment_exceptions.csv.gz"), index=False)
    # ---------------- labels (evaluation target: passage-to-passage), with provenance and status
    lab_cols = ["holdout_rid", "pair_id", "target_type", "quality_group", "quality_tier", "travel_time_lower_s", "travel_time_upper_s", "interval_width_s",
                "non_positive_lower", "flag_nonpositive_segment_length", "flag_implausibly_fast", "flag_very_slow", "flag_outlier", "midpoint_order_inverted",
                "from_event_id", "to_event_id", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts", "run", "vehicle_id", "trip_id", "service_date",
                "route_id", "route_short_name", "pattern_id", "pattern_association", "run_class", "attachment_status", "best_pattern_share", "run_observed_m_lo", "run_observed_m_hi",
                "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id", "to_gtfs_stop_id", "from_stop_sequence", "to_stop_sequence", "from_visit_occurrence",
                "to_visit_occurrence", "from_is_terminal", "to_is_terminal", "segment_length_m", "seg", "segment_unseen_in_frozen_rows", "route_confidence",
                "cutoff_ts", "cutoff_hour_ist", "cutoff_weekday", "label_available_ts", "source_first_ts", "source_last_ts"]
    L[lab_cols].to_csv(os.path.join(a.out, "phase_2c_holdout_labels.csv.gz"), index=False)
    L[lab_cols].to_parquet(os.path.join(a.out, "phase_2c_holdout_labels.parquet"), index=False)
    if len(AR):
        AR.to_parquet(os.path.join(a.out, "phase_2c_holdout_arrival_labels.parquet"), index=False)
    if len(DW):
        DW.to_parquet(os.path.join(a.out, "phase_2c_holdout_dwell_labels.parquet"), index=False)
    # ---------------- label quality summary
    rows = []
    for tt, T in (("passage_to_passage", L), ("arrival_to_arrival", AR), ("dwell", DW)):
        if not len(T):
            continue
        for (d, t), n in T.groupby([T.service_date.astype(str), "quality_tier"]).size().items():
            rows.append({"target_type": tt, "service_date": d, "item": "quality_tier", "value": t, "count": int(n)})
        for t, n in T.groupby("quality_tier").size().items():
            rows.append({"target_type": tt, "service_date": "all", "item": "quality_tier", "value": t, "count": int(n)})
    for (d, s), n in L.groupby([L.service_date.astype(str), "attachment_status"]).size().items():
        rows.append({"target_type": "passage_to_passage", "service_date": d, "item": "attachment_status", "value": s, "count": int(n)})
    for s, n in L.attachment_status.value_counts().items():
        rows.append({"target_type": "passage_to_passage", "service_date": "all", "item": "attachment_status", "value": s, "count": int(n)})
    for f in ("non_positive_lower", "flag_nonpositive_segment_length", "flag_implausibly_fast", "flag_very_slow", "flag_outlier", "midpoint_order_inverted", "segment_unseen_in_frozen_rows"):
        for d, n in L.groupby(L.service_date.astype(str))[f].sum().items():
            rows.append({"target_type": "passage_to_passage", "service_date": d, "item": "flag", "value": f, "count": int(n)})
        rows.append({"target_type": "passage_to_passage", "service_date": "all", "item": "flag", "value": f, "count": int(L[f].sum())})
    if len(PX):
        for (d, s), n in PX.groupby([PX.service_date.astype(str), "pair_status"]).size().items():
            rows.append({"target_type": "no_target", "service_date": d, "item": "pair_status", "value": s, "count": int(n)})
        for s, n in PX.pair_status.value_counts().items():
            rows.append({"target_type": "no_target", "service_date": "all", "item": "pair_status", "value": s, "count": int(n)})
    if len(VI):
        for (d, s), n in VI.groupby([VI.service_date.astype(str), "evidence_category"]).size().items():
            rows.append({"target_type": "visit", "service_date": d, "item": "evidence_category", "value": s, "count": int(n)})
        for s, n in VI.evidence_category.value_counts().items():
            rows.append({"target_type": "visit", "service_date": "all", "item": "evidence_category", "value": s, "count": int(n)})
    for d, g in L.groupby(L.service_date.astype(str)):
        for st, v in (("median_interval_width_s", g.interval_width_s.median()), ("median_lower_s", g.travel_time_lower_s.median()), ("median_upper_s", g.travel_time_upper_s.median())):
            rows.append({"target_type": "passage_to_passage", "service_date": d, "item": "statistic", "value": st, "count": float(v)})
    QS = pd.DataFrame(rows)
    QS.to_csv(os.path.join(a.out, "phase_2c_label_quality_summary.csv"), index=False)
    # ---------------- daily coverage
    DQ = []
    for d in dates:
        q = json.load(open(os.path.join(a.work, "segments", f"quality_{d}.json")))
        r = RA[RA.service_date == d]
        l = L[L.service_date.astype(str) == d]
        row = {"service_date": d, "raw_positions": q["raw_positions"], "invalid_coordinate": q["invalid_coordinate"], "duplicate_vehicle_ts_removed": q["duplicate_vehicle_ts"],
               "outside_ist_day": q["outside_ist_day"], "missing_route_id": q["missing_route_id"], "positions_in_runs": int(r.n_points.sum()),
               "candidate_runs": len(r)}
        for s in ALL_STATUSES:
            row[f"runs_{s}"] = int((r.attachment_status == s).sum())
        row["accepted_runs"] = int(r.produces_labels.sum())
        row["rejected_or_unmatched_runs"] = int((~r.produces_labels).sum())
        row["accepted_runs_with_label"] = int((r.produces_labels & (r.passage_labels + r.arrival_labels > 0)).sum())
        row["positions_in_accepted_runs"] = int(r.n_points[r.produces_labels].sum())
        row["excluded_positions"] = int(q["raw_positions"] - row["positions_in_accepted_runs"])
        row["matched_patterns"] = int(r.matched_pattern_id[r.produces_labels & (r.matched_pattern_id != "")].nunique())
        row["routes_with_labels"] = int(l.route_id.nunique())
        row["passage_labels"] = len(l)
        row["passage_labels_positive_lower"] = int((~l.non_positive_lower).sum())
        row["labelled_segments"] = int(l.groupby(["pattern_id", "from_scheduled_order"]).ngroups)
        row["arrival_labels"] = int((AR.service_date.astype(str) == d).sum()) if len(AR) else 0
        row["dwell_labels"] = int((DW.service_date.astype(str) == d).sum()) if len(DW) else 0
        row["vehicles_with_labels"] = int(l.vehicle_id.nunique())
        row["median_interval_width_s"] = float(l.interval_width_s.median()) if len(l) else np.nan
        DQ.append(row)
    DC = pd.DataFrame(DQ)
    DC.to_csv(os.path.join(a.out, "phase_2c_daily_coverage.csv"), index=False)
    # ---------------- segment coverage: every frozen segment (consecutive in-order stops of a frozen pattern)
    Fr = pq.read_table(os.path.join(a.p2a_work, "rows.parquet"), columns=["pattern_id", "from_scheduled_order", "service_date"]).to_pandas()
    Fr["pattern_id"] = Fr.pattern_id.astype(str)
    fr = Fr.groupby(["pattern_id", "from_scheduled_order"]).agg(frozen_passage_labels=("service_date", "size"), frozen_label_dates=("service_date", "nunique"))
    del Fr
    seq = S.sort_values(["pattern_id", "scheduled_order"])
    seg = pd.DataFrame({"route_id": seq.route_id, "pattern_id": seq.pattern_id, "from_scheduled_order": seq.scheduled_order,
                        "to_scheduled_order": seq.groupby("pattern_id").scheduled_order.shift(-1), "from_gtfs_stop_id": seq.gtfs_stop_id,
                        "to_gtfs_stop_id": seq.groupby("pattern_id").gtfs_stop_id.shift(-1), "route_confidence": seq.route_confidence}).dropna(subset=["to_scheduled_order"])
    seg["to_scheduled_order"] = seg.to_scheduled_order.astype(int)
    g = L.assign(pattern_id=L.pattern_id.astype(str)).groupby(["pattern_id", "from_scheduled_order"])
    hs = pd.DataFrame({"holdout_passage_labels": g.size(), "holdout_positive_lower": g.non_positive_lower.apply(lambda s: int((~s).sum())),
                       "holdout_label_dates": g.service_date.nunique(), "holdout_vehicles": g.vehicle_id.nunique(),
                       "holdout_median_width_s": g.interval_width_s.median(), "holdout_nonpositive_length": g.flag_nonpositive_segment_length.any()})
    perday = L.assign(pattern_id=L.pattern_id.astype(str)).groupby(["pattern_id", "from_scheduled_order", L.service_date.astype(str)]).size().unstack(fill_value=0)
    perday.columns = [f"labels_{c}" for c in perday.columns]
    SC = seg.join(fr, on=["pattern_id", "from_scheduled_order"]).join(hs, on=["pattern_id", "from_scheduled_order"]).join(perday, on=["pattern_id", "from_scheduled_order"])
    for c in [c for c in SC.columns if c.startswith("labels_")] + ["holdout_passage_labels", "holdout_positive_lower", "holdout_label_dates", "holdout_vehicles", "frozen_passage_labels", "frozen_label_dates"]:
        SC[c] = SC[c].fillna(0).astype(int)
    SC["holdout_nonpositive_length"] = SC.holdout_nonpositive_length.fillna(False).astype(bool)
    SC.to_csv(os.path.join(a.out, "phase_2c_segment_coverage.csv"), index=False)
    # ---------------- route coverage
    RC = RA.groupby(["route_id", "attachment_status"]).size().unstack(fill_value=0).reindex(columns=ALL_STATUSES, fill_value=0).add_prefix("runs_")
    RC["candidate_runs"] = RC.sum(axis=1)
    lr = L.groupby("route_id").agg(passage_labels=("pair_id", "size"), labelled_segments=("seg", "nunique"), label_dates=("service_date", "nunique"))
    RC = RC.join(lr).fillna(0)
    short = S.drop_duplicates("route_id").set_index("route_id").route_short_name
    RC["route_short_name"] = RC.index.map(short)
    RC["route_confidence_frozen"] = RC.index.map(S.drop_duplicates("route_id").set_index("route_id").route_confidence).fillna("not_in_frozen_reference")
    RC["in_frozen_reference"] = RC.index.isin(S.route_id.unique())
    RC.reset_index().to_csv(os.path.join(a.out, "phase_2c_route_coverage.csv"), index=False)
    print(DC.to_string())
    print(RA.attachment_status.value_counts().to_string())


if __name__ == "__main__":
    main()
