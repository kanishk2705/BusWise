"""BusWise Phase 2C: travel-time interval labels for the pre-registered holdout (18-23 Dec 2026), attached to the FROZEN
Phase 1.3A route patterns. Nothing here reconstructs a route pattern, places a stop, recomputes a route confidence,
trains, refits, loads or scores a model.

Stages (each checkpointed in --work; a finished stage is skipped):
  segment   per holdout day: raw quality counts, then the frozen Phase 1.3A segmentation (phase_1_3a.segment_runs);
            holdout run IDs = run_id_base + day_index * run_id_day_stride + local index; every point keeps its raw row
  classify  per route bucket: frozen reference line (longest GTFS shape, length checked against the frozen metrics),
            frozen heading-aware projection and run classification (phase_1_3a.project / classify_runs)
  extract   per bucket: frozen pattern association and stop-visit evidence (phase_1_3b.scan_route) against the frozen
            stop sequences, then the frozen Phase 1.3C pairing (build_pairs / pair_targets / pair_status / flag_outliers)
  status    run attachment table with one explicit status per candidate run (config attachment_status)
  features  frozen Phase 2A/2B feature interface for every passage label (past-only history, real-time rules)
"""
import argparse
import gc
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for sub in ("routes", "stops", "arrivals", "traveltimes", "modelling", "modelling_2b"):
    sys.path.insert(0, os.path.join(REPO, "scripts", sub))
import phase_1_3a as P13A  # noqa: E402
import phase_1_3b as P13B  # noqa: E402
import phase_1_3c as P13C  # noqa: E402
from discover_stops import to_xy  # noqa: E402

T0 = time.time()
LABEL_STATUSES = ["strong_attachment", "acceptable_with_caution", "partial_run", "ambiguous_attachment"]
ALL_STATUSES = LABEL_STATUSES + ["unmatched_run", "insufficient_gps_evidence", "rejected_data_quality"]


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cfgs():
    c = json.load(open(os.path.join(HERE, "phase_2c_config.json")))
    a = json.load(open(os.path.join(REPO, "scripts", "routes", "phase_1_3a_config.json")))
    b = json.load(open(os.path.join(REPO, "scripts", "arrivals", "phase_1_3b_config.json")))
    t = json.load(open(os.path.join(REPO, "scripts", "traveltimes", "phase_1_3c_config.json")))
    return c, a, b, t


def frozen(p13a):
    S = pd.read_csv(os.path.join(p13a, "reconstructed_stop_sequences.csv"),
                    dtype={"route_id": str, "gtfs_stop_id": str, "shape_id": str, "physical_stop_group_id": str}, float_precision="round_trip")
    M = pd.read_csv(os.path.join(p13a, "route_reconstruction_metrics.csv"), dtype={"route_id": str})
    REC = pd.read_csv(os.path.join(p13a, "route_id_reconciliation.csv"), dtype=str)
    return S, M, REC


# ----------------------------------------------------------------------------- stage: segment
def raw_quality(d, day):
    lat, lon = d.lat.to_numpy(float), d.lon.to_numpy(float)
    bad = ~np.isfinite(lat) | ~np.isfinite(lon) | (lat == 0) | (lon == 0) | (lat < 27) | (lat > 30) | (lon < 75.5) | (lon > 79)
    ts = pd.to_numeric(d.ts, errors="coerce").to_numpy(float)
    day0 = pd.Timestamp(day).timestamp() - 19800
    return {"service_date": day, "raw_positions": int(len(d)), "invalid_coordinate": int(bad.sum()),
            "missing_vehicle_id": int(d.vehicle_id.isna().sum()), "missing_route_id": int(d.route_id.isna().sum()),
            "missing_trip_id": int(d.trip_id.isna().sum()), "missing_ts": int(np.isnan(ts).sum()),
            "outside_ist_day": int(((ts < day0) | (ts >= day0 + 86400)).sum()),
            "duplicate_vehicle_ts": int(d.duplicated(["vehicle_id", "ts"]).sum()),
            "distinct_vehicles": int(d.vehicle_id.nunique()), "distinct_route_ids": int(d.route_id.nunique()),
            "distinct_trip_ids": int(d.trip_id.nunique())}, bad


def stage_segment(a, C, C13A):
    out = os.path.join(a.work, "segments")
    os.makedirs(out, exist_ok=True)
    H = C["holdout"]
    nb = C13A["buckets"]
    for di, day in enumerate(H["dates"]):
        done = os.path.join(out, f"runs_{day}.parquet")
        if os.path.exists(done):
            continue
        t0 = time.time()
        f = os.path.join(a.raw, f"positions_{day}.parquet")
        d = pd.read_parquet(f, columns=H["read_columns"])
        d["raw_row"] = np.arange(len(d), dtype=np.int64)
        q, bad = raw_quality(d, day)
        d["invalid_coordinate"] = bad
        d = P13A.segment_runs(d, C13A)                                 # frozen rule (sorts, drops exact duplicates)
        q["rows_after_frozen_dedup"] = int(len(d))
        d["run"] = d.run.astype("int64") + H["run_id_base"] + di * H["run_id_day_stride"]
        d["day"] = np.int8(di)
        d["bucket"] = d.route_id.map(lambda r: P13A.bucket_of(r, nb)).astype("int8")
        same = np.r_[False, d.run.to_numpy()[1:] == d.run.to_numpy()[:-1]]
        d["dt_prev"] = np.where(same, np.r_[np.nan, np.diff(d.ts.to_numpy().astype(float))], np.nan)
        for b, g in d.groupby("bucket"):
            g[["route_id", "trip_id", "vehicle_id", "run", "ts", "x", "y", "hd", "day", "raw_row", "lat", "lon", "invalid_coordinate", "dt_prev"]].to_parquet(
                os.path.join(out, f"b{b:02d}_{day}.parquet"), index=False)
        runs = d.groupby("run").agg(day=("day", "first"), vehicle_id=("vehicle_id", "first"), route_id=("route_id", "first"), trip_id=("trip_id", "first"),
                                    n_points=("ts", "size"), t0=("ts", "min"), t1=("ts", "max"), start_reason=("break_reason", "first"),
                                    max_internal_gap_s=("dt_prev", "max"), invalid_points=("invalid_coordinate", "sum"),
                                    raw_row_min=("raw_row", "min"), raw_row_max=("raw_row", "max")).reset_index()
        runs["service_date"] = day
        runs["raw_file"] = os.path.basename(f)
        runs.to_parquet(done, index=False)
        q["runs"] = int(len(runs))
        q["break_reasons"] = d.break_reason.value_counts().to_dict()
        json.dump(q, open(os.path.join(out, f"quality_{day}.json"), "w"), indent=1, default=int)
        log(f"segment {day}: {len(d):,} points, {len(runs):,} runs ({time.time() - t0:.0f} s)")
        del d


# ----------------------------------------------------------------------------- stage: classify
def static_context(a, C13A, S, M):
    inv = pd.read_csv(a.inventory, dtype={"gtfs_stop_id": str}, float_precision="round_trip")
    routes, trips, pats, shapes = P13A.load_static(a.gtfs, inv)
    route_shapes = trips.groupby("route_id").shape_id.agg(lambda s: sorted(set(s))).to_dict()
    with_seq = set(S.route_id.unique())
    refL = M.set_index("route_id").reference_length_m.to_dict()
    return inv, route_shapes, shapes, with_seq, refL


def frozen_ref(rid, route_shapes, shapes, refL, C13A):
    shp = max(route_shapes[rid], key=lambda k: np.hypot(*np.diff(shapes[k], axis=0).T).sum())
    ref = P13A.Ref(shapes[shp], C13A["projection"]["densify_m"], f"gtfs_shape:{shp}")
    if not abs(round(ref.L, 1) - float(refL[rid])) < 0.05:
        raise AssertionError(f"reference line of {rid} differs from frozen Phase 1.3A ({ref.L} vs {refL[rid]})")
    return ref


def stage_classify(a, C, C13A):
    S, M, _ = frozen(a.p13a)
    inv, route_shapes, shapes, with_seq, refL = static_context(a, C13A, S, M)
    out = os.path.join(a.work, "classify")
    os.makedirs(out, exist_ok=True)
    for b in range(C13A["buckets"]):
        done = os.path.join(out, f"runs_b{b:02d}.parquet")
        if os.path.exists(done):
            continue
        files = sorted(glob.glob(os.path.join(a.work, "segments", f"b{b:02d}_*.parquet")))
        if not files:
            pd.DataFrame().to_parquet(done)
            continue
        pts = pd.concat([pd.read_parquet(f, columns=["route_id", "run", "ts", "x", "y", "hd"]) for f in files], ignore_index=True)
        gidx = pts.groupby("route_id").indices
        rows = []
        for rid in sorted(gidx, key=lambda s: (len(str(s)), str(s))):
            g = pts.iloc[gidx[rid]]
            if rid not in route_shapes or rid not in with_seq:
                rr = g.groupby("run").size().rename("n_points").reset_index()
                rr["run_class"] = "route_not_in_frozen_reference"
                rr["route_id"] = rid
                rows.append(rr)
                continue
            ref = frozen_ref(rid, route_shapes, shapes, refL, C13A)
            m, _ = P13A.project(ref, g.x.to_numpy(), g.y.to_numpy(), g.hd.to_numpy().astype(float), C13A)
            dfree, ifree = ref.tree.query(np.column_stack([g.x, g.y]), distance_upper_bound=C13A["projection"]["max_lateral_m"], workers=2)
            m_free = np.where(np.isfinite(dfree), ref.cum[np.minimum(ifree, len(ref.cum) - 1)], np.nan)
            rr = P13A.classify_runs(pd.DataFrame({"run": g.run.to_numpy(), "ts": g.ts.to_numpy(), "m": m, "m_free": m_free}), ref.L, C13A)
            rr["route_id"] = rid
            rr["reference"] = ref.source
            rows.append(rr)
        R = pd.concat(rows, ignore_index=True)
        R.to_parquet(done, index=False)
        log(f"classify bucket {b}: {len(R):,} runs, {R.run_class.value_counts().to_dict()}")
        del pts


# ----------------------------------------------------------------------------- stage: extract (1.3B visits + 1.3C pairs)
def stage_extract(a, C, C13A, C13B, C13C):
    S, M, _ = frozen(a.p13a)
    inv, route_shapes, shapes, with_seq, refL = static_context(a, C13A, S, M)
    I = inv.set_index("gtfs_stop_id")
    chk = S.set_index("gtfs_stop_id")[["working_lat", "working_lon"]]
    assert (chk.working_lat.to_numpy() == I.loc[chk.index, "working_lat"].to_numpy()).all()
    sxa, sya = to_xy(I.working_lat.to_numpy(), I.working_lon.to_numpy())
    stop_xy = {k: (u, w) for k, u, w in zip(I.index, sxa, sya)}
    stop_ctx = S.set_index(["pattern_id", "scheduled_order"])[["canonical_stop_id", "stop_name", "route_order_status", "stop_support_status", "heading_check"]]
    conf = M.set_index("route_id").confidence
    short = S.drop_duplicates("route_id").set_index("route_id").route_short_name
    out = os.path.join(a.work, "extract")
    os.makedirs(out, exist_ok=True)
    for b in range(C13A["buckets"]):
        done = os.path.join(out, f"passage_b{b:02d}.parquet")
        if os.path.exists(done):
            continue
        t0 = time.time()
        RC = pd.read_parquet(os.path.join(a.work, "classify", f"runs_b{b:02d}.parquet"))
        files = sorted(glob.glob(os.path.join(a.work, "segments", f"b{b:02d}_*.parquet")))
        empty = not len(RC) or not files
        if not empty:
            elig = set(RC.run[RC.run_class.isin(C13B["inputs"]["run_classes"])])
            pts = pd.concat([pd.read_parquet(f, columns=["route_id", "trip_id", "vehicle_id", "run", "ts", "x", "y", "hd", "day"]) for f in files], ignore_index=True)
            pts = pts[pts.run.isin(elig) & pts.route_id.isin(route_shapes) & pts.route_id.isin(with_seq)].sort_values(["run", "ts"], kind="stable").reset_index(drop=True)
            empty = not len(pts)
        if empty:
            for k in ("runs", "visits", "passage", "arrival", "dwell", "pair_exceptions"):
                pd.DataFrame().to_parquet(os.path.join(out, f"{k}_b{b:02d}.parquet"))
            continue
        gidx = pts.groupby("route_id").indices
        all_runs, all_vis = [], []
        for rid in sorted(gidx, key=lambda s: (len(s), s)):
            g = pts.iloc[gidx[rid]]
            ref = frozen_ref(rid, route_shapes, shapes, refL, C13A)
            amb = P13B.loop_mask(ref, C13B["projection"])
            Sr = S[S.route_id == rid]
            slots = {p: q[q.route_order_status == "in_order"].sort_values("scheduled_order").reset_index(drop=True) for p, q in Sr.groupby("pattern_id")}
            excl = {p: q[q.route_order_status != "in_order"].reset_index(drop=True) for p, q in Sr.groupby("pattern_id")}
            pshape = Sr.groupby("pattern_id").shape_id.first().to_dict()
            trees = {p: P13A.cKDTree(P13A.densify(shapes[s], 5)) for p, s in pshape.items()}
            rrows, vis, items = P13B.scan_route(rid, g, ref, amb, slots, trees, excl, C13B, C13A, stop_xy)
            ids = g.drop_duplicates("run").set_index("run")[["vehicle_id", "trip_id", "day"]]
            all_runs.append(rrows.join(ids, on="run"))
            if len(vis):
                vis = vis.join(ids, on="run")
                vis["route_id"] = rid
                all_vis.append(vis)
        R_ = pd.concat(all_runs, ignore_index=True)
        R_.to_parquet(os.path.join(out, f"runs_b{b:02d}.parquet"), index=False)
        if not all_vis:
            for k in ("visits", "passage", "arrival", "dwell", "pair_exceptions"):
                pd.DataFrame().to_parquet(os.path.join(out, f"{k}_b{b:02d}.parquet"))
            continue
        V = pd.concat(all_vis, ignore_index=True)
        # context exactly as the Phase 1.3B assembly joins it
        V = V.join(R_.set_index("run")[["pattern_association"]], on="run")
        V = V.join(stop_ctx, on=["pattern_id", "scheduled_order"])
        V = V.join(RC.set_index("run")[["run_class"]], on="run")
        V["service_date"] = V.day.map(dict(enumerate(C["holdout"]["dates"])))
        V["route_confidence"] = V.route_id.map(conf)
        V["event_id"] = "V" + V.run.astype(str) + "-" + V.scheduled_order.astype(int).map("{:03d}".format)
        V.to_parquet(os.path.join(out, f"visits_b{b:02d}.parquet"), index=False)
        # Phase 1.3C on the visit rows (sorted as load_visits does)
        Vc = V.rename(columns={"evidence_category": "category"})[["category"] + P13C.VCOLS].sort_values(["run", "scheduled_order"], kind="stable").reset_index(drop=True)
        extent = R_.set_index("run")[["m_lo", "m_hi"]]
        Pp, A_, B_ = P13C.build_pairs(Vc, C13C, short, extent)
        TA, TP, done_mask = P13C.pair_targets(Pp, A_, B_, C13C)
        X = P13C.pair_status(Pp, done_mask, C13C)
        key = ["pattern_id", "from_scheduled_order", "to_scheduled_order"]
        TA = P13C.flag_outliers(TA, "travel_time_lower_s", "travel_time_upper_s", key, C13C)
        TP = P13C.flag_outliers(TP, "travel_time_lower_s", "travel_time_upper_s", key, C13C)
        D = Vc[Vc.category.isin(P13C.ARR)].copy()
        D["visit_id"] = P13C.vid(D.run, D.scheduled_order)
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
        D["cutoff_hour_ist"], D["cutoff_weekday"] = P13C.ist(D.arrival_lower_ts.to_numpy())
        bd = D[["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts"]]
        D["source_first_ts"] = bd.min(axis=1).round().astype("Int64")
        D["source_last_ts"] = bd.max(axis=1).round().astype("Int64")
        D["label_available_ts"] = np.fmax(D.evidence_last_ts.to_numpy(), bd.max(axis=1).to_numpy()).round().astype(np.int64)
        D = P13C.flag_outliers(D, "dwell_lower_s", "dwell_upper_s", ["pattern_id", "scheduled_order"], C13C)
        pq.write_table(P13C.table(TP, P13C.PAIR_COLS), os.path.join(out, f"passage_tmp_b{b:02d}.parquet"))
        pq.write_table(P13C.table(TA, P13C.PAIR_COLS), os.path.join(out, f"arrival_b{b:02d}.parquet"))
        pq.write_table(P13C.table(D, P13C.DWELL_COLS), os.path.join(out, f"dwell_b{b:02d}.parquet"))
        pq.write_table(P13C.table(X, P13C.EXC_COLS), os.path.join(out, f"pair_exceptions_b{b:02d}.parquet"))
        os.replace(os.path.join(out, f"passage_tmp_b{b:02d}.parquet"), done)
        log(f"extract bucket {b}: runs {len(R_):,} visits {len(V):,} pairs {len(Pp):,} passage {len(TP):,} arrival {len(TA):,} dwell {len(D):,} ({time.time() - t0:.0f} s)")
        del pts, V, Vc, Pp, A_, B_, TA, TP, X, D
        gc.collect()


# ----------------------------------------------------------------------------- stage: status
def attachment_status(row, C, conf):
    """Explicit, ordered status of one candidate run (config attachment_status)."""
    if not isinstance(row.route_id, str) or row.route_id == "" or row.invalid_points == row.n_points:
        return "rejected_data_quality", "route_id missing or every point has an invalid coordinate"
    if row.run_class == "route_not_in_frozen_reference":
        return "unmatched_run", "live route_id has no frozen reference line with a GTFS stop sequence"
    if row.run_class == "reverse_direction":
        return "unmatched_run", "moves against the frozen reference direction of its route (not attached to any other route)"
    if row.run_class == "off_path":
        return "unmatched_run", "fewer than half of its points project onto the frozen reference line"
    if row.run_class == "mixed_direction":
        return "rejected_data_quality", "moves both ways along the frozen reference"
    if row.run_class == "short_or_stationary":
        return "insufficient_gps_evidence", "fewer than 10 projected points or less than 20% of the reference covered"
    if row.pattern_association == "no_pattern_match":
        return "unmatched_run", f"no frozen pattern within 40 m of >= 80% of projected points (best share {row.best_pattern_share:.3f})"
    if row.pattern_association == "tied":
        return "ambiguous_attachment", f"tied frozen patterns {row.pattern_candidates}; labelled only on stops common to all of them"
    if row.run_class == "partial_trip":
        return "partial_run", "unique frozen pattern; covers 20-80% of the reference"
    rc = conf.get(row.route_id, "insufficient_evidence")
    if row.best_pattern_share >= C["attachment_status"]["strong_min_pattern_share"] and rc in ("high", "medium"):
        return "strong_attachment", "unique frozen pattern, full trip, share >= 0.95, route confidence " + rc
    return "acceptable_with_caution", f"unique frozen pattern, full trip; share {row.best_pattern_share:.3f}, route confidence {rc}"


def stage_status(a, C, C13A):
    S, M, _ = frozen(a.p13a)
    conf = M.set_index("route_id").confidence.to_dict()
    runs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.work, "segments", "runs_*.parquet")))], ignore_index=True)
    cls = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.work, "classify", "runs_b*.parquet"))) if pq.read_metadata(f).num_rows], ignore_index=True)
    ext = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.work, "extract", "runs_b*.parquet"))) if pq.read_metadata(f).num_rows]
    ext = pd.concat(ext, ignore_index=True) if ext else pd.DataFrame(columns=["run"])
    R = runs.merge(cls[["run", "run_class", "n_projected", "span_frac", "forward_frac", "m_min", "m_max", "reference"]], on="run", how="left")
    R = R.merge(ext[["run", "best_pattern_share", "pattern_association", "pattern_candidates", "m_lo", "m_hi", "loop_points_resolved"]], on="run", how="left")
    assert R.run.is_unique and len(R) == len(runs)
    R["run_class"] = R.run_class.fillna("route_not_in_frozen_reference")
    R["route_confidence_frozen"] = R.route_id.map(conf).fillna("not_in_frozen_reference")
    st = [attachment_status(r, C, conf) for r in R.itertuples()]
    R["attachment_status"] = [s for s, _ in st]
    R["status_reason"] = [w for _, w in st]
    R["matched_pattern_id"] = np.where(R.attachment_status.isin(LABEL_STATUSES), R.pattern_candidates.fillna("").str.split(";").str[0], "")
    R["produces_labels"] = R.attachment_status.isin(LABEL_STATUSES)
    R.to_parquet(os.path.join(a.work, "run_attachment.parquet"), index=False)
    log("status", R.attachment_status.value_counts().to_dict())


# ----------------------------------------------------------------------------- stage: features
def stage_features(a, C):
    sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
    import phase_2a_common as C2A
    import phase_2a_models as M2A
    import phase_2a_features as F2A
    import phase_2b_train as T2B
    S, M, _ = frozen(a.p13a)
    RA = pd.read_parquet(os.path.join(a.work, "run_attachment.parquet"), columns=["run", "attachment_status", "best_pattern_share"])
    T = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.work, "extract", "passage_b*.parquet"))) if pq.read_metadata(f).num_rows], ignore_index=True)
    T = T.sort_values(["service_date", "run", "from_scheduled_order"], kind="stable").reset_index(drop=True)
    T["holdout_rid"] = np.arange(len(T), dtype=np.int64)
    T = T.merge(RA, on="run", how="left")
    assert T.attachment_status.isin(LABEL_STATUSES).all()
    T["flag_nonpositive_segment_length"] = T.segment_length_m <= 0
    # frozen segment codes and pattern lengths
    F = pq.read_table(os.path.join(a.p2a_work, "rows.parquet"), columns=["seg", "pattern_id", "from_scheduled_order"]).to_pandas()
    F["pattern_id"] = F.pattern_id.astype(str)
    smap = F.drop_duplicates(["pattern_id", "from_scheduled_order"]).set_index(["pattern_id", "from_scheduled_order"]).seg
    assert smap.index.is_unique and smap.is_unique
    k = pd.MultiIndex.from_arrays([T.pattern_id.astype(str), T.from_scheduled_order.astype(np.int64)])
    seg = np.array(smap.reindex(k).to_numpy(), dtype=float, copy=True)
    unseen = np.isnan(seg)
    T["segment_unseen_in_frozen_rows"] = unseen
    newkeys = pd.Series(list(zip(T.pattern_id[unseen], T.from_scheduled_order[unseen]))).drop_duplicates().sort_values().tolist()
    newcode = {kk: int(smap.max()) + 1 + i for i, kk in enumerate(newkeys)}
    seg[unseen] = [newcode[kk] for kk in zip(T.pattern_id[unseen], T.from_scheduled_order[unseen])]
    T["seg"] = seg.astype(np.int64)
    nst = S.groupby("pattern_id").scheduled_order.max()
    T["pattern_n_stops"] = T.pattern_id.map(nst).astype("float64")
    T["min_of_day"] = (((T.cutoff_ts + 19800) % 86400) // 60).astype(np.int32)
    T["daytype"] = np.select([T.cutoff_weekday.to_numpy() == 6, T.cutoff_weekday.to_numpy() == 5], [2, 1], 0).astype(np.int8)
    T["mid_c"] = (np.maximum(T.travel_time_lower_s.to_numpy(), 0.0) + T.travel_time_upper_s.to_numpy()) / 2.0
    T["rid"] = T.holdout_rid + 10_000_000_000            # disjoint from frozen Phase 2A row ids
    # ---- real-time: previous traversal (frozen past rows + holdout rows, availability by time; frozen rule)
    Fp = pq.read_table(os.path.join(a.p2a_work, "rows.parquet"), columns=["seg", "label_available_ts", "cutoff_ts", "travel_time_lower_s", "travel_time_upper_s",
                                                                          "interval_width_s", "run", "rid"]).to_pandas()
    Fp["mid_c"] = (np.maximum(Fp.travel_time_lower_s.to_numpy(), 0.0) + Fp.travel_time_upper_s.to_numpy()) / 2.0
    Fp = Fp.drop(columns=["travel_time_lower_s", "travel_time_upper_s"])
    # memory: frozen rows that can matter are those available at or after the first holdout cutoff and, per segment,
    # the last three available before it (the previous-traversal window is three); this subset gives identical features
    c0 = int(T.cutoff_ts.min())
    Fp = Fp.sort_values(["seg", "label_available_ts", "rid"], kind="stable")
    early = Fp.label_available_ts.to_numpy() < c0
    keep = ~early | (Fp[early].groupby("seg").cumcount(ascending=False).reindex(Fp.index).fillna(0).to_numpy() < 3)
    Fp = Fp[keep]
    pool = pd.concat([Fp[["seg", "label_available_ts", "cutoff_ts", "mid_c", "interval_width_s", "run", "rid"]],
                      T[["seg", "label_available_ts", "cutoff_ts", "mid_c", "interval_width_s", "run", "rid"]]], ignore_index=True)
    del Fp
    ev = pool.sort_values(["seg", "label_available_ts", "rid"], kind="stable")
    sgv, mv, cv = ev.seg.to_numpy(), ev.mid_c.to_numpy(), ev.cutoff_ts.to_numpy()
    acc, cnt, oldest = mv.copy(), np.ones(len(ev)), cv.copy()
    for kk in (1, 2):
        same = np.zeros(len(ev), bool)
        same[kk:] = sgv[kk:] == sgv[:-kk]
        acc[kk:] += np.where(same[kk:], mv[:-kk], 0.0)
        cnt[kk:] += same[kk:]
        oldest[kk:] = np.where(same[kk:], np.minimum(oldest[kk:], cv[:-kk]), oldest[kk:])
    ev = ev.assign(pb3_mid=acc / cnt, pb3_oldest_cutoff=oldest)
    ev = ev.rename(columns={"label_available_ts": "src_pb_label_ts", "cutoff_ts": "pb_cutoff_ts", "mid_c": "pb_mid", "interval_width_s": "pb_width",
                            "run": "pb_run", "rid": "pb_rid"}).sort_values("src_pb_label_ts", kind="stable")
    q = T[["rid", "seg", "cutoff_ts", "run"]].sort_values("cutoff_ts", kind="stable")
    m = pd.merge_asof(q, ev[["seg", "src_pb_label_ts", "pb_cutoff_ts", "pb_mid", "pb_width", "pb_run", "pb_rid", "pb3_mid", "pb3_oldest_cutoff"]],
                      left_on="cutoff_ts", right_on="src_pb_label_ts", by="seg", direction="backward", allow_exact_matches=True)
    del ev, pool
    gc.collect()
    m = m.set_index("rid").reindex(T.rid)
    # a run may not feed itself; with the frozen sort a same-run earlier traversal of the same segment (a loop) is possible
    # only if its label is available before the cutoff, which the frozen Phase 2A build also asserted never happens
    assert (m.pb_run.isna() | (m.pb_run.to_numpy() != T.run.to_numpy())).all(), "previous traversal from the same run"
    cut = T.cutoff_ts.to_numpy().astype("float64")
    T["pb_mid"] = m.pb_mid.to_numpy()
    T["pb_width"] = m.pb_width.to_numpy()
    T["pb_age_s"] = cut - m.pb_cutoff_ts.to_numpy()
    T["pb_avail_age_s"] = cut - m.src_pb_label_ts.to_numpy()
    T["pb3_mid"] = m.pb3_mid.to_numpy()
    T["pb3_age_s"] = cut - m.pb3_oldest_cutoff.to_numpy()
    T["src_pb_label_ts"] = m.src_pb_label_ts.to_numpy()
    T["src_pb_rid"] = m.pb_rid.to_numpy()
    T["src_pb_is_holdout"] = m.pb_rid.to_numpy() >= 10_000_000_000
    del m
    # ---- real-time: upstream segments of the same run (frozen rule, copied from phase_2a_features)
    Su = T[["rid", "run", "from_scheduled_order", "to_scheduled_order", "cutoff_ts", "label_available_ts", "mid_c", "segment_length_m", "seg"]].sort_values(["run", "from_scheduled_order"], kind="stable").reset_index(drop=True)
    run, cutu, la = Su.run.to_numpy(), Su.cutoff_ts.to_numpy(), Su.label_available_ts.to_numpy()
    fo, to = Su.from_scheduled_order.to_numpy(), Su.to_scheduled_order.to_numpy()
    mid, L, sg = Su.mid_c.to_numpy(), Su.segment_length_m.to_numpy(), Su.seg.to_numpy()
    n = len(Su)
    up1 = np.full(n, -1, np.int64)
    navail = np.zeros(n, np.int64)
    pace_sum = np.zeros(n)
    for kk in range(1, 7):
        j = np.arange(kk, n)
        i = j - kk
        ok = (run[i] == run[j]) & (la[i] <= cutu[j]) & (to[i] <= fo[j])
        first = ok & (up1[j] < 0)
        up1[j[first]] = i[first]
        take = ok & (navail[j] < 3)
        pace_sum[j[take]] += mid[i[take]] / np.maximum(L[i[take]], 1.0)
        navail[j[take]] += 1
    has = up1 >= 0
    u = np.maximum(up1, 0)
    first_cut = pd.Series(cutu).groupby(run).cummin().to_numpy()
    U = pd.DataFrame({"rid": Su.rid.to_numpy(), "up_mid": np.where(has, mid[u], np.nan), "up_len": np.where(has, L[u], np.nan), "up_seg": np.where(has, sg[u], -1),
                      "up_gap_stops": np.where(has, fo - to[u], np.nan), "src_up_label_ts": np.where(has, la[u], np.nan),
                      "src_up_rid": np.where(has, Su.rid.to_numpy()[u], -1), "up_n_avail": navail,
                      "up_pace_mean": np.where(navail > 0, pace_sum / np.maximum(navail, 1), np.nan),
                      "run_elapsed_s": (cutu - first_cut).astype("float64")}).set_index("rid").reindex(T.rid)
    for c in U.columns:
        T[c] = U[c].to_numpy()
    del Su, U
    # ---- save the labels with context, then keep only what the frozen feature interface needs (memory)
    T["service_date"] = T.service_date.astype(str)
    T.drop(columns=["mid_c"]).to_parquet(os.path.join(a.work, "holdout_passage_labels_with_context.parquet"), index=False)
    ident = ["holdout_rid", "rid", "pair_id", "run", "vehicle_id", "trip_id", "service_date", "route_id", "pattern_id", "from_scheduled_order", "to_scheduled_order",
             "seg", "segment_unseen_in_frozen_rows", "attachment_status", "run_class", "route_confidence", "quality_tier", "flag_nonpositive_segment_length",
             "cutoff_ts", "label_available_ts", "cutoff_hour_ist", "cutoff_weekday"]
    srcs = ["src_pb_label_ts", "src_pb_rid", "src_pb_is_holdout", "src_up_label_ts", "src_up_rid"]
    keepc = list(dict.fromkeys(ident + srcs + [c for c in M2A.ROW_COLS if c in T.columns] + ["daytype", "up_seg", "segment_length_m"]))
    T = T[keepc].copy()
    gc.collect()
    # ---- history tables from FROZEN labels only (dates < cap), with the frozen builder
    Fh = pq.read_table(os.path.join(a.p2a_work, "rows.parquet"), columns=["service_date", "seg", "cutoff_hour_ist", "daytype", "segment_length_m",
                                                                          "travel_time_lower_s", "travel_time_upper_s"]).to_pandas()
    Fh["service_date"] = Fh.service_date.astype(str)
    hw = os.path.join(a.work, "features")
    for cap in (C["feature_compatibility"]["history_cap"].split()[0],):
        out = os.path.join(hw, "hist", f"H={cap}")
        if not os.path.exists(os.path.join(out, "pace.parquet")):
            F2A.hist_tables(Fh[Fh.service_date < cap], out)
        os.makedirs(os.path.join(hw, "lag7"), exist_ok=True)
        for D in sorted(set((pd.to_datetime(T.service_date) - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d"))):
            X = Fh[Fh.service_date == D]
            if D < cap and len(X):
                C2A.pooled_stats(X.seg.to_numpy(np.int64) * 24 + X.cutoff_hour_ist.to_numpy(np.int64), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy(), (0.5,)).rename(
                    columns={"key": "segh", "q50": "lag7_segh_q50", "n": "lag7_n"}).to_parquet(os.path.join(hw, "lag7", f"D={D}.parquet"), index=False)
    hist_dates = sorted(Fh.service_date.unique())
    del Fh
    gc.collect()
    res = {}
    for name, work, cap in (("primary", hw, C["feature_compatibility"]["history_cap"].split()[0]),
                            ("alternative", a.p2a_work, C["feature_compatibility"]["history_cap_alternative"].split()[0])):
        R = T.copy()
        R = M2A.attach_hist(R, work, cap)
        R["ha_init"] = M2A.ha_init(R)
        _, level = M2A.ha_predict(R, ["segment x hour", "segment", "pace"], 3)
        R["ha_level"] = level
        X = R[T2B.BASE_FEATURES].astype("float32")
        out = R[ident + srcs + ["H", "ha_init", "ha_level"]].copy()
        for c in T2B.BASE_FEATURES:
            out[c] = X[c].to_numpy()
        out.to_parquet(os.path.join(a.work, f"holdout_feature_rows_{name}.parquet"), index=False)
        res[name] = {"cap": cap, "rows": len(out), "h_seg_missing": int((R.h_seg_n == 0).sum()), "h_segh_missing": int((R.h_segh_n == 0).sum()),
                     "ha_level": R.ha_level.value_counts().to_dict(), "lag7_available": int(R.lag7_segh_q50.notna().sum()),
                     "feature_nan_counts": {c: int(X[c].isna().sum()) for c in T2B.BASE_FEATURES}}
        del R, X, out
        gc.collect()
    res["history_dates_available"] = hist_dates
    res["segments_unseen_in_frozen_rows"] = {"rows": int(unseen.sum()), "segments": len(newkeys)}
    res["previous_traversal_from_frozen_rows"] = int((T.src_pb_rid.notna() & ~T.src_pb_is_holdout.astype(bool)).sum())
    res["previous_traversal_from_holdout_rows"] = int(T.src_pb_is_holdout.astype(bool).sum())
    json.dump(res, open(os.path.join(a.work, "feature_compatibility.json"), "w"), indent=1, default=int)
    log("features", json.dumps({k: v for k, v in res.items() if k in ("primary", "alternative")}, default=int)[:1500])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gtfs", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--p13a", required=True)
    ap.add_argument("--p2a-work", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--dates", default=None, help="comma list overriding the holdout dates (replay check on frozen dates only)")
    ap.add_argument("--stage", default="all", choices=["segment", "classify", "extract", "status", "features", "all"])
    a = ap.parse_args()
    C, C13A, C13B, C13C = cfgs()
    if a.dates:
        C["holdout"]["dates"] = a.dates.split(",")
    os.makedirs(a.work, exist_ok=True)
    st = a.stage
    if st in ("segment", "all"):
        stage_segment(a, C, C13A)
    if st in ("classify", "all"):
        stage_classify(a, C, C13A)
    if st in ("extract", "all"):
        stage_extract(a, C, C13A, C13B, C13C)
    if st in ("status", "all"):
        stage_status(a, C, C13A)
    if st in ("features", "all"):
        stage_features(a, C)


if __name__ == "__main__":
    main()
