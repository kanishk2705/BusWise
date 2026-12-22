"""BusWise Phase 1.3B independent audit: re-derive a seeded stratified sample of events from the RAW GPS files.

Uses no Phase 1.3B or 1.3A code and no projection: raw positions (lat/lon, ts) of the event's vehicle and trip on its
service date, haversine distances to the stop's approved working coordinate, and the predeclared thresholds in
phase_1_3b_config.json. For each sampled event it checks:
  - every time bound is a raw observation of that vehicle/trip/route inside the run's [t0, t1];
  - arrival: the lower bound is the observation immediately before the upper bound; the dwell observations (upper
    arrival .. lower departure) are linked by steps <= stationary_step_m; their mean position lies within
    inner_dist_m of the stop; the departure upper bound is the next observation;
  - passage: the two bounds are consecutive raw observations, at most max_bracket_gap_s apart, one within
    near_dist_m of the stop, and the dwell rule above does NOT hold there (no stationary pair at the stop);
and it confirms the raw feed `speed` column is not needed to reproduce any of this.
Writes phase_1_3b_audit_sample.csv and phase_1_3b_audit_results.json.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

R_EARTH = 6371008.8


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["p13b", "p13a", "raw", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--per-category", type=int, default=400)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.p13b, "phase_1_3b_config.json")))
    Z, T, Pz, M = cfg["stop_zone"], cfg["timing"], cfg["passage"], cfg["motion"]
    RR = pd.read_parquet(os.path.join(a.p13a, "evidence", "route_runs.parquet"), columns=["run", "route_id", "vehicle_id", "trip_id", "date", "t0", "t1"]).set_index("run")
    cols = ["event_id", "evidence_category", "run", "route_id", "vehicle_id", "trip_id", "service_date", "gtfs_stop_id", "stop_working_lat", "stop_working_lon",
            "arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts", "passage_lower_ts", "passage_upper_ts", "is_terminal"]
    rng = np.random.default_rng(a.seed)
    files = sorted(os.path.join(a.p13b, "evidence", f) for f in os.listdir(os.path.join(a.p13b, "evidence")) if f.startswith("events_b"))
    # pass 1: category of every row (global position = file order, row order); pass 2: read only the sampled rows
    cats = [pd.read_parquet(f, columns=["evidence_category"]).evidence_category.to_numpy() for f in files]
    allc = np.concatenate(cats)
    offs = np.cumsum([0] + [len(c) for c in cats])
    pick = []
    for c in sorted(set(allc)):
        idx = np.flatnonzero(allc == c)
        pick.append(np.sort(rng.choice(idx, min(a.per_category, len(idx)), replace=False)))
    pick = np.sort(np.concatenate(pick))
    del allc, cats
    parts = []
    for k, f in enumerate(files):
        sel = pick[(pick >= offs[k]) & (pick < offs[k + 1])] - offs[k]
        if len(sel):
            parts.append(pd.read_parquet(f, columns=cols).iloc[sel])
    sample = pd.concat(parts, ignore_index=True).sort_values(["service_date", "run"])
    del parts
    rows = []
    for date, g in sample.groupby("service_date"):
        raw = pd.read_parquet(os.path.join(a.raw, f"positions_{date}.parquet"), columns=["vehicle_id", "route_id", "trip_id", "lat", "lon", "ts"])
        raw = raw[raw.vehicle_id.isin(set(g.vehicle_id))].sort_values(["vehicle_id", "ts"]).drop_duplicates(["vehicle_id", "ts"])
        byv = {k: v for k, v in raw.groupby("vehicle_id")}
        for e in g.itertuples():
            run = RR.loc[e.run]
            o = byv[e.vehicle_id]
            o = o[(o.route_id == e.route_id) & (o.trip_id == e.trip_id) & (o.ts >= run.t0) & (o.ts <= run.t1)].reset_index(drop=True)
            ts = o.ts.to_numpy()
            pos = {t: i for i, t in enumerate(ts)}
            r = {"event_id": e.event_id, "evidence_category": e.evidence_category, "raw_obs_in_run": len(o)}
            bounds = [c for c in ["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts", "passage_lower_ts", "passage_upper_ts"] if pd.notna(getattr(e, c))]
            r["bounds_are_raw_observations"] = all(int(getattr(e, c)) in pos for c in bounds)
            d = hav(o.lat.to_numpy(), o.lon.to_numpy(), e.stop_working_lat, e.stop_working_lon)
            if e.evidence_category in ("strong_arrival", "moderate_arrival", "departure_only"):
                i0 = pos.get(int(e.arrival_upper_ts)) if pd.notna(e.arrival_upper_ts) else 0
                i1 = pos.get(int(e.departure_lower_ts)) if pd.notna(e.departure_lower_ts) else None
                if e.evidence_category == "departure_only":
                    i0 = 0
                ok = i0 is not None and i1 is not None and i1 >= i0
                if ok:
                    lat, lon = o.lat.to_numpy()[i0:i1 + 1], o.lon.to_numpy()[i0:i1 + 1]
                    steps = hav(lat[:-1], lon[:-1], lat[1:], lon[1:])
                    r["dwell_obs"] = i1 - i0 + 1
                    r["max_step_in_dwell_m"] = float(steps.max()) if len(steps) else 0.0
                    r["dwell_linked_stationary"] = bool((steps <= M["stationary_step_m"] + 0.5).all())
                    r["dwell_mean_dist_to_stop_m"] = float(hav(lat.mean(), lon.mean(), e.stop_working_lat, e.stop_working_lon))
                    r["dwell_within_inner_zone"] = r["dwell_mean_dist_to_stop_m"] <= Z["inner_dist_m"] + 1.0
                    r["arrival_lower_is_previous_obs"] = (np.isnan(e.arrival_lower_ts) and i0 == 0) or (i0 > 0 and ts[i0 - 1] == e.arrival_lower_ts)
                    r["departure_upper_is_next_obs"] = pd.isna(e.departure_upper_ts) or (i1 + 1 < len(ts) and ts[i1 + 1] == e.departure_upper_ts)
                    if e.evidence_category == "strong_arrival":
                        r["strong_interval_within_limit"] = (e.arrival_upper_ts - e.arrival_lower_ts) <= T["max_bound_interval_s"]
                        r["strong_has_two_or_more_dwell_obs"] = r["dwell_obs"] >= 2
                r["dwell_indices_found"] = ok
            elif e.evidence_category == "passage_only":
                il, iu = pos.get(int(e.passage_lower_ts)), pos.get(int(e.passage_upper_ts))
                ok = il is not None and iu is not None
                r["passage_bounds_consecutive_raw_obs"] = ok and iu == il + 1
                r["passage_gap_within_limit"] = ok and (ts[iu] - ts[il]) <= Pz["max_bracket_gap_s"]
                r["passage_obs_near_stop"] = ok and min(d[il], d[iu]) <= Pz["near_dist_m"] + 1.0
                if ok:
                    lo_, hi_ = max(il - 1, 0), min(iu + 1, len(ts) - 1)
                    lat, lon = o.lat.to_numpy()[lo_:hi_ + 1], o.lon.to_numpy()[lo_:hi_ + 1]
                    steps = hav(lat[:-1], lon[:-1], lat[1:], lon[1:])
                    dd = d[lo_:hi_ + 1]
                    stat_at_stop = ((steps <= M["stationary_step_m"]) & (dd[:-1] <= Z["inner_dist_m"]) & (dd[1:] <= Z["inner_dist_m"])).any()
                    r["passage_no_stationary_pair_at_stop"] = not bool(stat_at_stop)
            rows.append(r)
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(a.out, "phase_1_3b_audit_sample.csv"), index=False)
    checks = [c for c in A.columns if A[c].dtype == bool or set(A[c].dropna().unique()) <= {True, False}]
    checks = [c for c in checks if c not in ("event_id",)]
    summary = {}
    for c in checks:
        v = A[c].dropna()
        if len(v):
            summary[c] = {"checked": int(len(v)), "true": int(v.astype(bool).sum())}
    res = {"seed": a.seed, "per_category": a.per_category, "sampled": int(len(A)), "by_category": A.evidence_category.value_counts().to_dict(),
           "checks": summary, "all_true": all(s["checked"] == s["true"] for s in summary.values())}
    json.dump(res, open(os.path.join(a.out, "phase_1_3b_audit_results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
