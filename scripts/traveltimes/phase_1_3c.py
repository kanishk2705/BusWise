"""BusWise Phase 1.3C: stop-to-stop travel-time intervals (arrival-to-arrival, passage-to-passage) and dwell intervals,
derived only from Phase 1.3B visit rows. Labels only: no features, no model.

Inputs (read only): Phase 1.3B evidence/events_bXX.parquet and evidence/exceptions_bXX.parquet (one row per expected
visit of a scanned run), evidence/run_association.parquet (observed extent), Phase 1.3A reconstructed stop sequences
(route short name, pattern order). Every time is a raw observation bound carried over from Phase 1.3B.

Outputs (--out):
  stop_to_stop_arrival_travel_times.parquet, stop_to_stop_passage_travel_times.parquet, stop_dwell_intervals.parquet
  travel_time_coverage_by_stop_pair.csv, travel_time_coverage_by_route.csv, travel_time_quality_summary.csv,
  travel_time_exceptions.csv (aggregated per stop pair and status), evidence/exception_pairs_bXX.parquet (per pair),
  phase_1_3c_checks.json, fingerprints.json, phase_1_3c_config.json (copy)
"""

import argparse
import gc
import glob
import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ARR = ["strong_arrival", "moderate_arrival"]
IST = 19800
VCOLS = ["run", "vehicle_id", "trip_id", "service_date", "route_id", "run_class", "pattern_id", "pattern_association", "scheduled_order",
         "stop_sequence", "gtfs_stop_id", "visit_occurrence", "is_terminal", "stop_measure_m", "route_confidence",
         "arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts", "passage_lower_ts", "passage_upper_ts",
         "evidence_first_ts", "evidence_last_ts", "event_ts_repr"]

STR = {"pair_id", "visit_id", "target_type", "quality_group", "quality_tier", "from_event_id", "to_event_id", "from_category", "to_category",
       "vehicle_id", "trip_id", "service_date", "route_id", "route_short_name", "pattern_id", "pattern_association", "run_class",
       "from_gtfs_stop_id", "to_gtfs_stop_id", "gtfs_stop_id", "route_confidence", "category", "pair_status", "endpoint_detail"}
BOOL = {"non_positive_lower", "flag_implausibly_fast", "flag_very_slow", "flag_outlier", "midpoint_order_inverted", "from_is_terminal",
        "to_is_terminal", "is_terminal", "zero_lower_bound"}
INT = {"run", "from_scheduled_order", "to_scheduled_order", "from_stop_sequence", "to_stop_sequence", "from_visit_occurrence",
       "to_visit_occurrence", "scheduled_order", "stop_sequence", "visit_occurrence", "cutoff_ts", "cutoff_hour_ist", "cutoff_weekday",
       "label_available_ts", "source_first_ts", "source_last_ts", "order_step"}

PAIR_COLS = ["pair_id", "target_type", "quality_group", "quality_tier", "travel_time_lower_s", "travel_time_upper_s", "interval_width_s",
             "non_positive_lower", "flag_implausibly_fast", "flag_very_slow", "flag_outlier", "midpoint_order_inverted",
             "from_event_id", "to_event_id", "from_category", "to_category",
             "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts",
             "run", "vehicle_id", "trip_id", "service_date", "route_id", "route_short_name", "pattern_id", "pattern_association", "run_class",
             "run_observed_m_lo", "run_observed_m_hi", "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id", "to_gtfs_stop_id",
             "from_stop_sequence", "to_stop_sequence", "from_visit_occurrence", "to_visit_occurrence", "from_is_terminal", "to_is_terminal",
             "segment_length_m", "route_confidence", "cutoff_ts", "cutoff_hour_ist", "cutoff_weekday", "label_available_ts",
             "source_first_ts", "source_last_ts"]
DWELL_COLS = ["visit_id", "target_type", "quality_group", "quality_tier", "dwell_lower_s", "dwell_upper_s", "interval_width_s", "zero_lower_bound",
              "flag_outlier", "category", "arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts",
              "run", "vehicle_id", "trip_id", "service_date", "route_id", "route_short_name", "pattern_id", "pattern_association", "run_class",
              "scheduled_order", "gtfs_stop_id", "stop_sequence", "visit_occurrence", "is_terminal", "route_confidence",
              "cutoff_ts", "cutoff_hour_ist", "cutoff_weekday", "label_available_ts", "source_first_ts", "source_last_ts"]
EXC_COLS = ["pair_id", "pair_status", "endpoint_detail", "from_category", "to_category", "order_step", "run", "vehicle_id", "trip_id",
            "service_date", "route_id", "pattern_id", "run_class", "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id",
            "to_gtfs_stop_id", "from_event_id", "to_event_id", "route_confidence"]


def schema(cols):
    return pa.schema([(c, pa.string() if c in STR else pa.bool_() if c in BOOL else pa.int64() if c in INT else pa.float64()) for c in cols])


def table(df, cols):
    arrs = []
    for c in cols:
        v = df[c]
        if c in STR:
            arrs.append(pa.array(v.astype("string"), type=pa.string()))
        elif c in BOOL:
            arrs.append(pa.array(v.astype("boolean"), type=pa.bool_()))
        elif c in INT:
            arrs.append(pa.array(pd.array(v, dtype="Int64"), type=pa.int64()))
        else:
            arrs.append(pa.array(pd.to_numeric(v).astype(float).to_numpy(), type=pa.float64()))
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


CATS = ["vehicle_id", "trip_id", "service_date", "route_id", "run_class", "pattern_id", "pattern_association", "gtfs_stop_id", "route_confidence"]


def vid(run, order):
    """Phase 1.3B visit/event id format: V<run>-<scheduled_order:03d> (identical for events and exceptions)."""
    return np.array([f"V{r}-{o:03d}" for r, o in zip(np.asarray(run, dtype=np.int64), np.asarray(order, dtype=np.int64))], dtype=object)


def load_visits(p13b, b):
    parts = []
    for f, idc, cc in [("events", "event_id", "evidence_category"), ("exceptions", "visit_id", "exception_type")]:
        t = pq.read_table(os.path.join(p13b, "evidence", f"{f}_b{b:02d}.parquet"), columns=[idc, cc] + VCOLS, read_dictionary=CATS + [cc]).to_pandas()
        exp = vid(t.run, t.scheduled_order)
        assert (t[idc].to_numpy() == exp).all(), "Phase 1.3B id does not follow V<run>-<order>"
        parts.append(t.drop(columns=[idc]).rename(columns={cc: "category"}))
        del t
    V = pd.concat(parts, ignore_index=True)
    for c in CATS + ["category"]:
        V[c] = V[c].astype(str).astype("category")
    return V.sort_values(["run", "scheduled_order"], kind="stable").reset_index(drop=True)


def ist(ts):
    t = pd.to_datetime(pd.Series(ts, dtype="float64") + IST, unit="s")
    return t.dt.hour.astype("Int64").to_numpy(), t.dt.weekday.astype("Int64").to_numpy()


def build_pairs(V, cfg, short, extent):
    """Adjacent visit rows of a run (sorted by scheduled order). Returns (candidate pairs frame, skipped-stop frame)."""
    r = V.run.to_numpy()
    nxt = np.r_[r[1:] == r[:-1], False]
    i = np.flatnonzero(nxt)
    A, B = V.iloc[i].reset_index(drop=True), V.iloc[i + 1].reset_index(drop=True)
    for c in cfg["pairing"]["require_same"]:
        assert (A[c].astype(str).to_numpy() == B[c].astype(str).to_numpy()).all(), f"pair endpoints differ in {c}"
    step = (B.scheduled_order.to_numpy() - A.scheduled_order.to_numpy()).astype(int)
    assert (step >= 1).all()
    P = pd.DataFrame({"run": A.run, "vehicle_id": A.vehicle_id, "trip_id": A.trip_id, "service_date": A.service_date, "route_id": A.route_id,
                      "route_short_name": A.route_id.map(short), "pattern_id": A.pattern_id, "pattern_association": A.pattern_association,
                      "run_class": A.run_class, "route_confidence": A.route_confidence,
                      "from_scheduled_order": A.scheduled_order, "to_scheduled_order": B.scheduled_order, "order_step": step,
                      "from_gtfs_stop_id": A.gtfs_stop_id, "to_gtfs_stop_id": B.gtfs_stop_id, "from_stop_sequence": A.stop_sequence,
                      "to_stop_sequence": B.stop_sequence, "from_visit_occurrence": A.visit_occurrence, "to_visit_occurrence": B.visit_occurrence,
                      "from_is_terminal": A.is_terminal, "to_is_terminal": B.is_terminal,
                      "segment_length_m": B.stop_measure_m.to_numpy() - A.stop_measure_m.to_numpy(),
                      "from_category": A.category.astype(str).to_numpy(), "to_category": B.category.astype(str).to_numpy()})
    ex = extent.reindex(P.run)
    P["run_observed_m_lo"] = ex.m_lo.to_numpy()
    P["run_observed_m_hi"] = ex.m_hi.to_numpy()
    return P, A, B


def add_ids(T):
    T["pair_id"] = np.array([f"P{r}-{a:03d}-{b:03d}" for r, a, b in zip(T.run.to_numpy(np.int64), T.from_scheduled_order.to_numpy(np.int64), T.to_scheduled_order.to_numpy(np.int64))], dtype=object)
    T["from_event_id"] = vid(T.run, T.from_scheduled_order)
    T["to_event_id"] = vid(T.run, T.to_scheduled_order)
    return T


def pair_targets(P, A, B, cfg):
    cat_a, cat_b = P.from_category.to_numpy(), P.to_category.to_numpy()
    cons = P.order_step.to_numpy() == cfg["pairing"]["consecutive_order_step"]
    arr = cons & np.isin(cat_a, ARR) & np.isin(cat_b, ARR) & A.arrival_lower_ts.notna().to_numpy() & B.arrival_lower_ts.notna().to_numpy()
    pas = cons & (cat_a == "passage_only") & (cat_b == "passage_only") & A.passage_lower_ts.notna().to_numpy() & B.passage_lower_ts.notna().to_numpy()
    out = []
    for kind, sel, lo_c, hi_c in [("arrival_to_arrival", arr, "arrival_lower_ts", "arrival_upper_ts"), ("passage_to_passage", pas, "passage_lower_ts", "passage_upper_ts")]:
        T = add_ids(P[sel].copy())
        a, b = A[sel], B[sel]
        T["from_lower_ts"], T["from_upper_ts"] = a[lo_c].to_numpy(), a[hi_c].to_numpy()
        T["to_lower_ts"], T["to_upper_ts"] = b[lo_c].to_numpy(), b[hi_c].to_numpy()
        T["travel_time_lower_s"] = T.to_lower_ts - T.from_upper_ts
        T["travel_time_upper_s"] = T.to_upper_ts - T.from_lower_ts
        T["interval_width_s"] = T.travel_time_upper_s - T.travel_time_lower_s
        T["non_positive_lower"] = T.travel_time_lower_s <= 0
        T["target_type"] = kind
        if kind == "arrival_to_arrival":
            ns = (T.from_category == "strong_arrival").astype(int) + (T.to_category == "strong_arrival").astype(int)
            T["quality_group"] = np.select([ns == 2, ns == 1], ["strong_strong", "strong_moderate"], "moderate_moderate")
            T["quality_tier"] = np.where(T.non_positive_lower, "overlapping_or_non_positive_bounds",
                                         np.where(T.quality_group == "strong_strong", "strong_arrival_interval", "moderate_arrival_interval"))
        else:
            T["quality_group"] = "passage_passage"
            T["quality_tier"] = np.where(T.non_positive_lower, "overlapping_or_non_positive_bounds", "passage_interval")
        L = T.segment_length_m.to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            slowest_kmh = L / T.travel_time_upper_s.to_numpy() * 3.6           # slowest speed consistent with the interval
            fastest_kmh = np.where(T.travel_time_lower_s > 0, L / T.travel_time_lower_s.to_numpy() * 3.6, np.inf)
        T["flag_implausibly_fast"] = (L > 0) & (slowest_kmh > cfg["flags"]["implausibly_fast_kmh"])
        T["flag_very_slow"] = (L > 0) & (fastest_kmh < cfg["flags"]["very_slow_kmh"])
        T["midpoint_order_inverted"] = b.event_ts_repr.to_numpy() < a.event_ts_repr.to_numpy()
        T["cutoff_ts"] = T.from_lower_ts.round().astype("Int64")
        T["cutoff_hour_ist"], T["cutoff_weekday"] = ist(T.from_lower_ts.to_numpy())
        bounds = T[["from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts"]]
        T["source_first_ts"] = bounds.min(axis=1).round().astype("Int64")
        T["source_last_ts"] = bounds.max(axis=1).round().astype("Int64")
        T["label_available_ts"] = np.fmax(np.fmax(a.evidence_last_ts.to_numpy(), b.evidence_last_ts.to_numpy()), bounds.max(axis=1).to_numpy()).round().astype(np.int64)
        out.append(T)
    return out[0], out[1], arr | pas


def pair_status(P, done, cfg):
    m = cfg["pair_status_priority"]["map"]
    order = cfg["pair_status_priority"]["order"]
    rank = {s: k for k, s in enumerate(order)}
    S = add_ids(P[~done].copy())
    ca, cb = S.from_category.to_numpy(), S.to_category.to_numpy()
    sa = np.array([m.get(c, "") for c in ca], dtype=object)
    sb = np.array([m.get(c, "") for c in cb], dtype=object)
    ra = np.array([rank.get(s, 99) for s in sa])
    rb = np.array([rank.get(s, 99) for s in sb])
    worst = np.where(ra <= rb, sa, sb)
    tmis = (sa == "") & (sb == "")                            # both endpoints are events but of different kinds (arrival vs passage)
    status = np.where(tmis, m["arrival_vs_passage"], worst)
    # arrival endpoint whose arrival bound is missing cannot happen (1.3B rule); kept defensive
    status = np.where(status == "", "missing_endpoint_evidence", status)
    S["pair_status"] = np.where(S.order_step.to_numpy() > 1, "skipped_stop_not_bridged", status)
    S["endpoint_detail"] = S.from_category + " -> " + S.to_category
    return S


def flag_outliers(T, lo, hi, key, cfg):
    f = cfg["flags"]
    T = T.copy()
    T["flag_outlier"] = False
    g = T.groupby(key)
    n = g[lo].transform("size")
    q1l, q3u = g[lo].transform(lambda s: s.quantile(0.25)), g[hi].transform(lambda s: s.quantile(0.75))
    q3l, q1u = g[lo].transform(lambda s: s.quantile(0.75)), g[hi].transform(lambda s: s.quantile(0.25))
    iqr_u, iqr_l = q3u - q1u, q3l - q1l
    big = n >= f["outlier_min_pair_observations"]
    k = f["outlier_iqr_multiplier"]
    T["flag_outlier"] = (big & ((T[lo] > q3u + k * iqr_u) | (T[hi] < q1l - k * iqr_l))).astype(bool)
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p13b", required=True)
    ap.add_argument("--p13a", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", required=True, help="JSON {name: folder} fingerprinted before and after")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "phase_1_3c_config.json")))
    src = json.load(open(a.sources))
    fp_before = fingerprints(src)
    os.makedirs(os.path.join(a.out, "evidence"), exist_ok=True)
    S = pd.read_csv(os.path.join(a.p13a, "reconstructed_stop_sequences.csv"), dtype={"route_id": str}, usecols=["route_id", "route_short_name"])
    short = S.drop_duplicates("route_id").set_index("route_id").route_short_name
    extent = pd.read_parquet(os.path.join(a.p13b, "evidence", "run_association.parquet"), columns=["run", "m_lo", "m_hi"]).set_index("run")
    wa = pq.ParquetWriter(os.path.join(a.out, "stop_to_stop_arrival_travel_times.parquet"), schema(PAIR_COLS))
    wp = pq.ParquetWriter(os.path.join(a.out, "stop_to_stop_passage_travel_times.parquet"), schema(PAIR_COLS))
    wd = pq.ParquetWriter(os.path.join(a.out, "stop_dwell_intervals.parquet"), schema(DWELL_COLS))
    cov, exc_agg, counts = [], [], []
    waterfall = {k: 0 for k in ["visit_rows", "adjacent_visit_pairs", "consecutive_stop_pairs", "skipped_stop_pairs", "arrival_targets", "passage_targets",
                                "non_target_consecutive_pairs", "dwell_candidate_visits", "dwell_targets"]}
    status_counts = pd.Series(dtype="int64")
    tiers = {}
    mid_inv = {"arrival_to_arrival": [0, 0], "passage_to_passage": [0, 0]}
    for b in range(cfg["buckets"]):
        V = load_visits(a.p13b, b)
        P, A, B = build_pairs(V, cfg, short, extent)
        TA, TP, done = pair_targets(P, A, B, cfg)
        X = pair_status(P, done, cfg)
        key = ["pattern_id", "from_scheduled_order", "to_scheduled_order"]
        TA = flag_outliers(TA, "travel_time_lower_s", "travel_time_upper_s", key, cfg)
        TP = flag_outliers(TP, "travel_time_lower_s", "travel_time_upper_s", key, cfg)
        # dwell: same visit, all four bounds present
        D = V[V.category.isin(ARR)].copy()
        D["visit_id"] = vid(D.run, D.scheduled_order)
        D["category"] = D.category.astype(str)
        waterfall["dwell_candidate_visits"] += len(D)
        D = D[D[["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts"]].notna().all(axis=1)].copy()
        D["dwell_lower_s"] = D.departure_lower_ts - D.arrival_upper_ts
        D["dwell_upper_s"] = D.departure_upper_ts - D.arrival_lower_ts
        D["interval_width_s"] = D.dwell_upper_s - D.dwell_lower_s
        D["zero_lower_bound"] = D.dwell_lower_s <= 0
        D["target_type"] = "dwell"
        D["quality_group"] = np.where(D.category == "strong_arrival", "strong", "moderate")
        D["quality_tier"] = np.where(D.category == "strong_arrival", "dwell_interval_strong", "dwell_interval_moderate")
        D["route_short_name"] = D.route_id.map(short)
        D["cutoff_ts"] = D.arrival_lower_ts.round().astype("Int64")
        D["cutoff_hour_ist"], D["cutoff_weekday"] = ist(D.arrival_lower_ts.to_numpy())
        bd = D[["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts"]]
        D["source_first_ts"] = bd.min(axis=1).round().astype("Int64")
        D["source_last_ts"] = bd.max(axis=1).round().astype("Int64")
        D["label_available_ts"] = np.fmax(D.evidence_last_ts.to_numpy(), bd.max(axis=1).to_numpy()).round().astype(np.int64)
        D = flag_outliers(D, "dwell_lower_s", "dwell_upper_s", ["pattern_id", "scheduled_order"], cfg)
        wa.write_table(table(TA, PAIR_COLS))
        wp.write_table(table(TP, PAIR_COLS))
        wd.write_table(table(D, DWELL_COLS))
        pq.write_table(table(X, EXC_COLS), os.path.join(a.out, "evidence", f"exception_pairs_b{b:02d}.parquet"))
        waterfall["visit_rows"] += len(V)
        waterfall["adjacent_visit_pairs"] += len(P)
        waterfall["consecutive_stop_pairs"] += int((P.order_step == 1).sum())
        waterfall["skipped_stop_pairs"] += int((P.order_step > 1).sum())
        waterfall["arrival_targets"] += len(TA)
        waterfall["passage_targets"] += len(TP)
        waterfall["non_target_consecutive_pairs"] += int((X.order_step == 1).sum())
        waterfall["dwell_targets"] += len(D)
        status_counts = status_counts.add(X.pair_status.value_counts(), fill_value=0)
        for T, tt in [(TA, "arrival_to_arrival"), (TP, "passage_to_passage"), (D, "dwell")]:
            for t, n in T.quality_tier.value_counts().items():
                tiers[(tt, t)] = tiers.get((tt, t), 0) + int(n)
        for T, k in [(TA, "arrival_to_arrival"), (TP, "passage_to_passage")]:
            mi = T[T.midpoint_order_inverted]
            mid_inv[k][0] += len(mi)
            mid_inv[k][1] += int(mi.non_positive_lower.sum())
        # coverage per stop pair (all consecutive pairs of every scanned run)
        Pc = P[P.order_step == 1]
        base = Pc.groupby(key + ["route_id", "from_gtfs_stop_id", "to_gtfs_stop_id"]).size().rename("candidate_pairs")
        parts = [base]
        for T, k in [(TA, "arr"), (TP, "pas")]:
            pos = T[~T.non_positive_lower]
            g = pos.groupby(key)
            parts += [T.groupby(key + ["quality_tier"]).size().unstack(fill_value=0).add_prefix(f"{k}_"),
                      g.size().rename(f"{k}_positive"), g.vehicle_id.nunique().rename(f"{k}_vehicles"), g.service_date.nunique().rename(f"{k}_service_dates"),
                      g.travel_time_lower_s.median().rename(f"{k}_median_lower_s"), g.travel_time_upper_s.median().rename(f"{k}_median_upper_s"),
                      g.interval_width_s.median().rename(f"{k}_median_width_s"), g.flag_outlier.sum().rename(f"{k}_flag_outlier"),
                      g.segment_length_m.first().rename(f"{k}_segment_length_m")]
        parts.append(X[X.order_step == 1].groupby(key + ["pair_status"]).size().unstack(fill_value=0).add_prefix("exc_"))
        bi = parts[0].reset_index().set_index(key)
        c = pd.concat([bi] + [p.reindex(bi.index) for p in parts[1:]], axis=1)
        cov.append(c.reset_index())
        exc_agg.append(X.groupby(["route_id", "pattern_id", "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id", "to_gtfs_stop_id", "pair_status"]).size().rename("pairs").reset_index())
        print(f"bucket {b}: visits {len(V):,} pairs {len(P):,} arrival {len(TA):,} passage {len(TP):,} dwell {len(D):,}", flush=True)
        del V, P, A, B, TA, TP, X, D, Pc, parts, base, c, bi
        gc.collect()
    wa.close(); wp.close(); wd.close()
    COV = pd.concat(cov, ignore_index=True)
    num = [c for c in COV.columns if c not in ["pattern_id", "from_scheduled_order", "to_scheduled_order", "route_id", "from_gtfs_stop_id", "to_gtfs_stop_id"]
           and not c.endswith("_s") and not c.endswith("_m")]
    COV[num] = COV[num].fillna(0).astype(int)
    COV["denominator"] = "candidate_pairs = scanned runs with both stops as consecutive expected visits"
    COV.sort_values(["route_id", "pattern_id", "from_scheduled_order"]).to_csv(os.path.join(a.out, "travel_time_coverage_by_stop_pair.csv"), index=False)
    agg = {c: "sum" for c in num}
    R = COV.groupby("route_id").agg(agg)
    R["stop_pairs"] = COV.groupby("route_id").size()
    R["stop_pairs_with_positive_arrival_target"] = COV[COV.arr_positive > 0].groupby("route_id").size()
    R["stop_pairs_with_positive_passage_target"] = COV[COV.pas_positive > 0].groupby("route_id").size()
    R = R.fillna(0)
    R["route_short_name"] = R.index.map(short)
    R.drop(columns=[c for c in R.columns if c.endswith("_vehicles") or c.endswith("_service_dates")]).reset_index().to_csv(os.path.join(a.out, "travel_time_coverage_by_route.csv"), index=False)
    pd.concat(exc_agg, ignore_index=True).sort_values(["route_id", "pattern_id", "from_scheduled_order", "pair_status"]).to_csv(os.path.join(a.out, "travel_time_exceptions.csv"), index=False)
    # quality summary: every tier with its denominator
    rows = []
    cp = waterfall["consecutive_stop_pairs"]
    for (tt, tier), n in sorted(tiers.items()):
        den = waterfall["dwell_candidate_visits"] if tt == "dwell" else cp
        rows.append({"target_type": tt, "quality_tier_or_status": tier, "count": n, "denominator": den,
                     "denominator_definition": "arrival-category visits (strong+moderate)" if tt == "dwell" else "consecutive stop pairs of scanned runs",
                     "share": round(n / den, 6)})
    for s, n in status_counts.sort_index().items():
        den = waterfall["adjacent_visit_pairs"] if s == "skipped_stop_not_bridged" else cp
        rows.append({"target_type": "no_target", "quality_tier_or_status": s, "count": int(n), "denominator": den,
                     "denominator_definition": "adjacent visit rows of a run" if s == "skipped_stop_not_bridged" else "consecutive stop pairs of scanned runs",
                     "share": round(n / den, 6)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "travel_time_quality_summary.csv"), index=False)
    shutil.copy(os.path.join(HERE, "phase_1_3c_config.json"), os.path.join(a.out, "phase_1_3c_config.json"))
    checks = {"waterfall": waterfall, "pair_status_counts": {k: int(v) for k, v in status_counts.items()},
              "tiers": {f"{k[0]}|{k[1]}": v for k, v in tiers.items()},
              "consecutive_pairs_reconcile": waterfall["arrival_targets"] + waterfall["passage_targets"] + waterfall["non_target_consecutive_pairs"] == cp,
              "midpoint_order_inverted": {k: {"pairs": v[0], "of_which_non_positive_lower": v[1]} for k, v in mid_inv.items()}}
    fp_after = fingerprints(src)
    checks["sources_unchanged"] = fp_before == fp_after
    json.dump({"before": fp_before, "after": fp_after, "unchanged": fp_before == fp_after}, open(os.path.join(a.out, "fingerprints.json"), "w"), indent=1)
    json.dump(checks, open(os.path.join(a.out, "phase_1_3c_checks.json"), "w"), indent=1, default=int)
    print(json.dumps(checks, indent=1, default=int))


if __name__ == "__main__":
    main()
