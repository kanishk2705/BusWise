"""BusWise Phase 1.3B assembly: deliverable tables from the extract stage, with reconciliation checks and fingerprints.

Writes to --out:
  stop_arrival_events.csv.gz            one row per supported event (strong/moderate arrival, departure only, passage only)
  stop_arrival_event_exceptions.csv.gz  ambiguous / insufficient / unobserved / excluded visits, runs with no pattern,
                                        live-only route IDs without a validated GTFS stop sequence
  stop_visit_coverage.csv               per pattern stop: expected visits vs classified visits
  route_arrival_coverage.csv            per route and pattern: runs, association, visits, evidence quality
  stop_arrival_daily_metrics.csv        per service date
  evidence/events_bXX.parquet, evidence/exceptions_bXX.parquet  the same rows, typed, by route bucket
  evidence/run_association.parquet, evidence/evidence_items_summary.csv
  phase_1_3b_checks.json, fingerprints.json, phase_1_3b_config.json (copy)
Every visit row lands in exactly one of events / exceptions; the checks file reconciles the counts.
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase_1_3b import CATEGORIES_EVENT, CATEGORIES_EXCEPTION  # noqa: E402

EVENT_COLS = ["event_id", "evidence_category", "category_reason", "event_ts_kind", "event_ts_repr",
              "arrival_lower_ts", "arrival_upper_ts", "arrival_censored", "departure_lower_ts", "departure_upper_ts",
              "departure_censored", "departure_observed", "passage_lower_ts", "passage_upper_ts", "dwell_min_s", "dwell_max_s",
              "service_date", "run", "vehicle_id", "trip_id", "route_id", "run_class", "pattern_id", "pattern_association",
              "pattern_candidates", "scheduled_order", "stop_sequence", "gtfs_stop_id", "canonical_stop_id", "stop_name",
              "visit_occurrence", "is_terminal", "stop_working_lat", "stop_working_lon", "working_coordinate_source",
              "physical_stop_group_id", "stop_measure_m", "along_offset_m", "min_dist_to_stop_m", "lateral_offset_m",
              "heading_diff_deg", "heading_diff_at_stop_deg", "speed_in_kmh", "speed_out_kmh", "gap_before_s", "gap_after_s", "n_supporting_obs",
              "evidence_item_kind", "evidence_item_zone", "n_other_items", "freeflow_context", "evidence_first_ts",
              "evidence_last_ts", "route_confidence", "stop_support_status_1_3a", "route_order_status_1_3a", "heading_check_1_3a"]
EXC_COLS = ["exception_level", "exception_type"] + [c if c != "event_id" else "visit_id" for c in EVENT_COLS if c != "evidence_category"] + ["n_runs", "n_points"]
CATS = CATEGORIES_EVENT + CATEGORIES_EXCEPTION
STR = {"event_id", "visit_id", "exception_level", "exception_type", "evidence_category", "category_reason", "event_ts_kind", "arrival_censored",
       "departure_censored", "service_date", "vehicle_id", "trip_id", "route_id", "run_class", "pattern_id", "pattern_association", "pattern_candidates",
       "gtfs_stop_id", "canonical_stop_id", "stop_name", "working_coordinate_source", "physical_stop_group_id", "evidence_item_kind", "evidence_item_zone",
       "route_confidence", "stop_support_status_1_3a", "route_order_status_1_3a", "heading_check_1_3a"}
BOOL = {"departure_observed", "is_terminal", "freeflow_context"}
INT = {"run", "scheduled_order", "stop_sequence", "visit_occurrence", "n_supporting_obs", "n_other_items", "n_runs", "n_points"}


def schema(cols):
    return pa.schema([(c, pa.string() if c in STR else pa.bool_() if c in BOOL else pa.int64() if c in INT else pa.float64()) for c in cols])


def canon(df, cols):
    """Fixed column order and types for every bucket (identical CSV and parquet schema everywhere)."""
    arrs = []
    for c in cols:
        v = df[c] if c in df else pd.Series([None] * len(df), index=df.index, dtype=object)
        if c in STR:
            arrs.append(pa.array(v.astype("string"), type=pa.string()))
        elif c in BOOL:
            arrs.append(pa.array(v.astype("boolean"), type=pa.bool_()))
        elif c in INT:
            arrs.append(pa.array(pd.array(v, dtype="Int64"), type=pa.int64()))
        else:
            arrs.append(pa.array(pd.to_numeric(v, errors="raise").astype(float).to_numpy(), type=pa.float64()))
    return pa.Table.from_arrays(arrs, schema=schema(cols))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fingerprints(src):
    return {k: {os.path.relpath(p, d): sha(p) for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isfile(p)}
            for k, d in src.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--p13a", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", required=True, help="JSON {name: folder} of inputs to fingerprint before and after")
    a = ap.parse_args()
    src = json.load(open(a.sources))
    fp_before = fingerprints(src)
    cfg = json.load(open(os.path.join(HERE, "phase_1_3b_config.json")))
    os.makedirs(os.path.join(a.out, "evidence"), exist_ok=True)
    S = pd.read_csv(os.path.join(a.p13a, "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str, "physical_stop_group_id": str},
                    float_precision="round_trip")
    Mt = pd.read_csv(os.path.join(a.p13a, "route_reconstruction_metrics.csv"), dtype={"route_id": str})
    REC = pd.read_csv(os.path.join(a.p13a, "route_id_reconciliation.csv"), dtype=str)
    RR = pd.read_parquet(os.path.join(a.p13a, "evidence", "route_runs.parquet"),
                         columns=["run", "route_id", "run_class", "date", "vehicle_id", "trip_id", "n_points", "t0", "t1"])
    stop_ctx = S.set_index(["pattern_id", "scheduled_order"])[["canonical_stop_id", "stop_name", "working_lat", "working_lon", "working_coordinate_source",
                                                               "physical_stop_group_id", "stop_support_status", "route_order_status", "heading_check"]]
    stop_ctx = stop_ctx.rename(columns={"working_lat": "stop_working_lat", "working_lon": "stop_working_lon", "stop_support_status": "stop_support_status_1_3a",
                                        "route_order_status": "route_order_status_1_3a", "heading_check": "heading_check_1_3a"})
    conf = Mt.set_index("route_id").confidence
    run_ctx = RR.set_index("run")[["run_class", "date"]].rename(columns={"date": "service_date"})
    ev_path = os.path.join(a.out, "stop_arrival_events.csv.gz")
    ex_path = os.path.join(a.out, "stop_arrival_event_exceptions.csv.gz")
    sev = pa.CompressedOutputStream(ev_path, "gzip")
    sex = pa.CompressedOutputStream(ex_path, "gzip")
    fev = pacsv.CSVWriter(sev, schema(EVENT_COLS))
    fex = pacsv.CSVWriter(sex, schema(EXC_COLS))
    cov_parts, route_parts, daily_parts, run_parts, item_parts, wd_parts, runs_with_visits = [], [], [], [], [], [], []
    n_ev = n_ex = 0
    cat_counts = pd.Series(0, index=CATS)
    key = ["route_id", "pattern_id", "scheduled_order", "gtfs_stop_id", "visit_occurrence", "is_terminal"]
    for b in range(cfg["buckets"]):
        R = pd.read_parquet(os.path.join(a.work, "extract", f"runs_b{b:02d}.parquet"))
        It = pd.read_parquet(os.path.join(a.work, "extract", f"items_b{b:02d}.parquet"))
        run_parts.append(R)
        if len(It):
            item_parts.append(It.groupby(["kind", "assigned", "selected_for_a_stop"]).size().rename("items").reset_index())
        del It
        assoc_ = R.set_index("run")[["pattern_association"]]
        pe = pq.ParquetWriter(os.path.join(a.out, "evidence", f"events_b{b:02d}.parquet"), schema(EVENT_COLS))
        px = pq.ParquetWriter(os.path.join(a.out, "evidence", f"exceptions_b{b:02d}.parquet"), schema(EXC_COLS))
        bcov, bw = [], []
        for batch in pq.ParquetFile(os.path.join(a.work, "extract", f"visits_b{b:02d}.parquet")).iter_batches(batch_size=400_000):
            V = batch.to_pandas()
            V = V.join(assoc_, on="run")
            V = V.join(stop_ctx, on=["pattern_id", "scheduled_order"])
            V = V.join(run_ctx, on="run")
            V["route_confidence"] = V.route_id.map(conf)
            V["event_id"] = "V" + V.run.astype(str) + "-" + V.scheduled_order.astype(int).map("{:03d}".format)
            cat_counts = cat_counts.add(V.evidence_category.value_counts(), fill_value=0)
            runs_with_visits.append(V.run.unique())
            isev = V.evidence_category.isin(CATEGORIES_EVENT).to_numpy()
            E = V.loc[isev]
            X = V.loc[~isev].rename(columns={"event_id": "visit_id"})
            X = X.assign(exception_level="visit", exception_type=X.evidence_category, n_runs=np.nan, n_points=np.nan)
            te, tx = canon(E, EVENT_COLS), canon(X, EXC_COLS)
            pe.write_table(te)
            px.write_table(tx)
            fev.write_table(te)
            fex.write_table(tx)
            n_ev += te.num_rows
            n_ex += tx.num_rows
            del te, tx, E, X
            # additive aggregates (counts); widths kept as small arrays for medians
            bcov.append(V.groupby(key + ["evidence_category"]).size())
            route_parts.append(V.groupby(["route_id", "pattern_id", "evidence_category"]).size())
            daily_parts.append(V.groupby(["service_date", "evidence_category"]).size())
            w = V[V.evidence_category.isin(["strong_arrival", "moderate_arrival"])]
            bw.append(pd.DataFrame({"pattern_id": w.pattern_id.to_numpy(), "scheduled_order": w.scheduled_order.to_numpy(),
                                    "aw": (w.arrival_upper_ts - w.arrival_lower_ts).to_numpy()}))
            wd_parts.append(pd.DataFrame({"service_date": w.service_date.astype("category"), "aw": (w.arrival_upper_ts - w.arrival_lower_ts).astype("float32")}))
            del V, w
        pe.close()
        px.close()
        c = pd.concat(bcov).groupby(level=list(range(len(key) + 1))).sum().unstack(fill_value=0).reindex(columns=CATS, fill_value=0).reset_index()
        bwd = pd.concat(bw)
        c = c.join(bwd.groupby(["pattern_id", "scheduled_order"]).aw.median().rename("median_arrival_interval_s"), on=["pattern_id", "scheduled_order"])
        cov_parts.append(c)
        del bcov, bw, bwd
    # --- run-level and route-level exceptions
    RA = pd.concat(run_parts, ignore_index=True)
    RA = RA.join(RR.set_index("run")[["run_class", "date", "n_points"]].rename(columns={"n_points": "n_points_1_3a"}), on="run")
    RA.to_parquet(os.path.join(a.out, "evidence", "run_association.parquet"), index=False)
    RAr = RA[RA.pattern_association != "no_pattern_match"].assign(pattern_id=lambda d: d.pattern_candidates.str.split(";").str[0])
    nm = RA[RA.pattern_association == "no_pattern_match"]
    X = pd.DataFrame({"exception_level": "run", "exception_type": "run_no_pattern_match", "visit_id": "",
                      "category_reason": "fewer than min_share of projected points within near_m of any GTFS pattern shape of the route (best share " + nm.best_pattern_share.round(3).astype(str) + ")",
                      "service_date": nm.date, "run": nm.run, "vehicle_id": nm.vehicle_id, "trip_id": nm.trip_id, "route_id": nm.route_id,
                      "run_class": nm.run_class, "pattern_association": "no_pattern_match", "n_runs": 1, "n_points": nm.n_points})
    live_only = REC[REC.match_status == "unmatched_live_only"].live_route_id
    lo = (RR[RR.route_id.isin(live_only)].groupby("route_id").agg(n_runs=("run", "size"), n_points=("n_points", "sum"))
          .reindex(pd.Index(sorted(live_only), name="route_id")).fillna(0).reset_index())
    X2 = pd.DataFrame({"exception_level": "route", "exception_type": "live_route_without_gtfs_stop_sequence", "visit_id": "",
                       "category_reason": "live-only route ID: no validated GTFS stop sequence, no stop visits scanned (Phase 1.3A suggestion not used)",
                       "route_id": lo.route_id, "n_runs": lo.n_runs.astype(int), "n_points": lo.n_points.astype(int)})
    trr = canon(pd.concat([X, X2], ignore_index=True), EXC_COLS)
    fex.write_table(trr)
    n_ex += trr.num_rows
    pq.write_table(trr, os.path.join(a.out, "evidence", "exceptions_run_route.parquet"))
    fev.close()
    fex.close()
    sev.close()
    sex.close()
    # --- coverage tables
    COV = pd.concat(cov_parts, ignore_index=True)
    COV["expected_visits"] = COV[CATS].sum(axis=1)
    COV["arrival_supported"] = COV.strong_arrival + COV.moderate_arrival
    COV["observed_any"] = COV.arrival_supported + COV.departure_only + COV.passage_only + COV.ambiguous_stop_or_traffic + COV.ambiguous_stop_association
    COV["arrival_supported_share"] = (COV.arrival_supported / COV.expected_visits).round(4)
    COV["observed_any_share"] = (COV.observed_any / COV.expected_visits).round(4)
    COV["denominator"] = "expected_visits = scanned runs associated with this pattern whose observed extent covers the stop"
    allslots = S[["route_id", "pattern_id", "scheduled_order", "gtfs_stop_id", "visit_occurrence", "is_terminal", "route_confidence", "route_order_status", "stop_support_status"]]
    COV = allslots.merge(COV.drop(columns=["gtfs_stop_id", "visit_occurrence", "is_terminal"]), on=["route_id", "pattern_id", "scheduled_order"], how="left")
    for c in CATS + ["expected_visits", "arrival_supported", "observed_any"]:
        COV[c] = COV[c].fillna(0).astype(int)
    COV = COV.rename(columns={"route_order_status": "route_order_status_1_3a", "stop_support_status": "stop_support_status_1_3a"})
    COV.to_csv(os.path.join(a.out, "stop_visit_coverage.csv"), index=False)
    RP = pd.concat(route_parts).groupby(level=[0, 1, 2]).sum().unstack(fill_value=0).reindex(columns=CATS, fill_value=0)
    RP = RP.reset_index()
    runs_by_route = RR.groupby(["route_id", "run_class"]).size().unstack(fill_value=0)
    runs_by_route.columns = [f"runs_{c}" for c in runs_by_route.columns]
    assoc = RA.groupby(["route_id", "pattern_association"]).size().unstack(fill_value=0)
    assoc.columns = [f"scanned_runs_{c}" for c in assoc.columns]
    pats = S.groupby(["route_id", "pattern_id"]).agg(pattern_stops=("scheduled_order", "size"), in_order_stops=("route_order_status", lambda s: int((s == "in_order").sum()))).reset_index()
    ROUT = pats.merge(RP, on=["route_id", "pattern_id"], how="left")
    ROUT = ROUT.join(RAr.groupby(["route_id", "pattern_id"]).size().rename("associated_runs"), on=["route_id", "pattern_id"])
    ROUT = ROUT.join(RAr[RAr.pattern_association == "tied"].groupby(["route_id", "pattern_id"]).size().rename("tied_runs"), on=["route_id", "pattern_id"])
    live_rows = pd.DataFrame({"route_id": live_only, "pattern_id": ""})
    ROUT = pd.concat([ROUT, live_rows], ignore_index=True)
    for c in CATS + ["associated_runs", "tied_runs"]:
        ROUT[c] = ROUT[c].fillna(0).astype(int)
    ROUT = ROUT.join(runs_by_route, on="route_id").join(assoc, on="route_id")
    ROUT["has_gtfs_stop_sequence"] = ROUT.pattern_id != ""
    ROUT["route_confidence"] = ROUT.route_id.map(conf)
    ROUT["expected_visits"] = ROUT[CATS].sum(axis=1)
    ROUT["arrival_supported"] = ROUT.strong_arrival + ROUT.moderate_arrival
    ROUT["arrival_supported_share"] = (ROUT.arrival_supported / ROUT.expected_visits.replace(0, np.nan)).round(4)
    ROUT["strong_share"] = (ROUT.strong_arrival / ROUT.expected_visits.replace(0, np.nan)).round(4)
    ROUT["denominator"] = "expected_visits of this pattern (associated scanned runs x stops inside each run's observed extent)"
    for c in ROUT.columns:
        if c.startswith("runs_") or c.startswith("scanned_runs_"):
            ROUT[c] = ROUT[c].fillna(0).astype(int)
    ROUT.to_csv(os.path.join(a.out, "route_arrival_coverage.csv"), index=False)
    # --- daily
    D = pd.concat(daily_parts).groupby(level=[0, 1]).sum().unstack(fill_value=0).reindex(columns=CATS, fill_value=0)
    D["expected_visits"] = D[CATS].sum(axis=1)
    DW = pd.concat(wd_parts)
    D["median_arrival_interval_s"] = DW.groupby("service_date", observed=True).aw.median()
    D["scanned_runs_associated"] = RAr.groupby("date").size()
    rd = RR.groupby("date").agg(runs_all=("run", "size"), points_all=("n_points", "sum"))
    rd["runs_full_or_partial"] = RR[RR.run_class.isin(cfg["inputs"]["run_classes"])].groupby("date").size()
    D = rd.join(D, how="left").fillna(0)
    D["arrival_supported_share"] = ((D.strong_arrival + D.moderate_arrival) / D.expected_visits.replace(0, np.nan)).round(4)
    D.index.name = "service_date"
    D.reset_index().to_csv(os.path.join(a.out, "stop_arrival_daily_metrics.csv"), index=False)
    ITEMS = pd.concat(item_parts).groupby(["kind", "assigned", "selected_for_a_stop"]).items.sum().reset_index() if item_parts else pd.DataFrame()
    ITEMS.to_csv(os.path.join(a.out, "evidence", "evidence_items_summary.csv"), index=False)
    shutil.copy(os.path.join(HERE, "phase_1_3b_config.json"), os.path.join(a.out, "phase_1_3b_config.json"))
    # --- reconciliation checks
    expected = int(COV.expected_visits.sum())
    elig = RR[RR.run_class.isin(cfg["inputs"]["run_classes"])]
    elig_gtfs = elig[~elig.route_id.isin(live_only)]
    checks = {
        "visit_rows_events": n_ev, "exception_rows_total": n_ex, "visit_rows_exceptions": int(cat_counts[CATEGORIES_EXCEPTION].sum()),
        "expected_visits": expected, "events_plus_visit_exceptions_equal_expected": n_ev + int(cat_counts[CATEGORIES_EXCEPTION].sum()) == expected,
        "category_counts": {k: int(v) for k, v in cat_counts.items()},
        "runs_full_or_partial_all_routes": len(elig), "runs_full_or_partial_gtfs_routes": len(elig_gtfs),
        "runs_full_or_partial_live_only_routes": len(elig) - len(elig_gtfs),
        "runs_scanned": len(RA), "scanned_equals_gtfs_full_partial": len(RA) == len(elig_gtfs),
        "run_association": RA.pattern_association.value_counts().to_dict(),
        "runs_associated_but_no_stop_in_extent": int(len(RAr) - len(np.unique(np.concatenate(runs_with_visits)))),
        "live_only_route_ids": int(len(live_only)), "live_only_runs": int(lo.n_runs.sum()), "live_only_points": int(lo.n_points.sum()),
        "evidence_items": ITEMS.groupby("assigned").items.sum().to_dict() if len(ITEMS) else {},
    }
    fp_after = fingerprints(src)
    checks["sources_unchanged"] = fp_before == fp_after
    json.dump({"before": fp_before, "after": fp_after, "unchanged": fp_before == fp_after}, open(os.path.join(a.out, "fingerprints.json"), "w"), indent=1)
    json.dump(checks, open(os.path.join(a.out, "phase_1_3b_checks.json"), "w"), indent=1, default=int)
    print(json.dumps(checks, indent=1, default=int))


if __name__ == "__main__":
    main()
