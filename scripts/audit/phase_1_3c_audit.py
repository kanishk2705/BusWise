"""BusWise Phase 1.3C independent spot-check against RAW GPS (no pipeline code, no projection).

Seeded stratified sample per target type and quality tier. For each sampled target, from the raw positions of the
target's vehicle, trip and route on its service date (deduplicated by timestamp):
  - all four endpoint bounds are raw observations inside the run;
  - the two endpoints' bounds come in raw time order (from-stop lower <= from-stop upper; to-stop lower <= to-stop upper;
    for positive lower bounds the from-stop upper observation precedes the to-stop lower observation);
  - the from-stop evidence lies near stop A and the to-stop evidence near stop B (haversine to the approved working
    coordinates; arrival: the first dwell observation within inner_dist_m + stationary_step_m; passage: one bracketing
    observation within near_dist_m);
  - the straight-line distance between the two stops does not exceed the along-route segment length (+60 m allowance for
    coordinate offsets on both stops);
  - dwell rows: arrival and departure bounds are raw observations and the dwell observations stay at the stop.
Writes phase_1_3c_audit_sample.csv and phase_1_3c_audit_results.json.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def sample(path, col, per, rng, cols):
    pf = pq.ParquetFile(path)
    tiers = pf.read(columns=[col]).column(col).to_numpy(zero_copy_only=False)
    pick = np.sort(np.concatenate([rng.choice(np.flatnonzero(tiers == t), min(per, int((tiers == t).sum())), replace=False) for t in sorted(set(tiers))]))
    t = pf.read(columns=cols).take(pick).to_pandas()
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["p13c", "p13b", "p13a", "inventory", "raw", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--per-tier", type=int, default=300)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.p13b, "phase_1_3b_config.json")))
    Z, Pz, M = cfg["stop_zone"], cfg["passage"], cfg["motion"]
    rng = np.random.default_rng(a.seed)
    inv = pd.read_csv(a.inventory, dtype={"gtfs_stop_id": str}, float_precision="round_trip").set_index("gtfs_stop_id")[["working_lat", "working_lon"]]
    RR = pd.read_parquet(os.path.join(a.p13a, "evidence", "route_runs.parquet"), columns=["run", "t0", "t1"]).set_index("run")
    pc = ["pair_id", "target_type", "quality_tier", "run", "vehicle_id", "trip_id", "route_id", "service_date", "from_gtfs_stop_id", "to_gtfs_stop_id",
          "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts", "travel_time_lower_s", "segment_length_m"]
    S = pd.concat([sample(os.path.join(a.p13c, f), "quality_tier", a.per_tier, rng, pc) for f in
                   ["stop_to_stop_arrival_travel_times.parquet", "stop_to_stop_passage_travel_times.parquet"]], ignore_index=True)
    dc = ["visit_id", "quality_tier", "run", "vehicle_id", "trip_id", "route_id", "service_date", "gtfs_stop_id", "arrival_lower_ts", "arrival_upper_ts",
          "departure_lower_ts", "departure_upper_ts"]
    D = sample(os.path.join(a.p13c, "stop_dwell_intervals.parquet"), "quality_tier", a.per_tier, rng, dc)
    rows = []
    for date in sorted(set(S.service_date) | set(D.service_date)):
        raw = pd.read_parquet(os.path.join(a.raw, f"positions_{date}.parquet"), columns=["vehicle_id", "route_id", "trip_id", "lat", "lon", "ts"])
        need = set(S.vehicle_id[S.service_date == date]) | set(D.vehicle_id[D.service_date == date])
        raw = raw[raw.vehicle_id.isin(need)].sort_values(["vehicle_id", "ts"]).drop_duplicates(["vehicle_id", "ts"])
        byv = {k: v for k, v in raw.groupby("vehicle_id")}
        for e in S[S.service_date == date].itertuples():
            run = RR.loc[e.run]
            o = byv[e.vehicle_id]
            o = o[(o.route_id == e.route_id) & (o.trip_id == e.trip_id) & (o.ts >= run.t0) & (o.ts <= run.t1)].reset_index(drop=True)
            pos = {int(t): i for i, t in enumerate(o.ts)}
            b = [e.from_lower_ts, e.from_upper_ts, e.to_lower_ts, e.to_upper_ts]
            r = {"id": e.pair_id, "target_type": e.target_type, "quality_tier": e.quality_tier}
            r["bounds_are_raw_observations"] = all(int(x) in pos for x in b)
            if r["bounds_are_raw_observations"]:
                i = [pos[int(x)] for x in b]
                r["bounds_in_raw_time_order"] = i[0] <= i[1] and i[2] <= i[3] and (e.travel_time_lower_s <= 0 or i[1] <= i[2])
                la, lo = o.lat.to_numpy(), o.lon.to_numpy()
                A, B = inv.loc[e.from_gtfs_stop_id], inv.loc[e.to_gtfs_stop_id]
                dA = hav(la[[i[0], i[1]]], lo[[i[0], i[1]]], A.working_lat, A.working_lon)
                dB = hav(la[[i[2], i[3]]], lo[[i[2], i[3]]], B.working_lat, B.working_lon)
                if e.target_type == "arrival_to_arrival":
                    lim = Z["inner_dist_m"] + M["stationary_step_m"]
                    r["evidence_near_both_stops"] = bool(dA[1] <= lim and dB[1] <= lim)
                else:
                    r["evidence_near_both_stops"] = bool(dA.min() <= Pz["near_dist_m"] + 1 and dB.min() <= Pz["near_dist_m"] + 1)
                straight = hav(A.working_lat, A.working_lon, B.working_lat, B.working_lon)
                r["straight_line_within_segment_length"] = bool(straight <= e.segment_length_m + 60)
            rows.append(r)
        for e in D[D.service_date == date].itertuples():
            run = RR.loc[e.run]
            o = byv[e.vehicle_id]
            o = o[(o.route_id == e.route_id) & (o.trip_id == e.trip_id) & (o.ts >= run.t0) & (o.ts <= run.t1)].reset_index(drop=True)
            pos = {int(t): i for i, t in enumerate(o.ts)}
            b = [e.arrival_lower_ts, e.arrival_upper_ts, e.departure_lower_ts, e.departure_upper_ts]
            r = {"id": e.visit_id, "target_type": "dwell", "quality_tier": e.quality_tier}
            r["bounds_are_raw_observations"] = all(int(x) in pos for x in b)
            if r["bounds_are_raw_observations"]:
                i = [pos[int(x)] for x in b]
                r["bounds_in_raw_time_order"] = i[0] < i[1] <= i[2] < i[3] and i[1] == i[0] + 1 and i[3] == i[2] + 1
                st = inv.loc[e.gtfs_stop_id]
                d = hav(o.lat.to_numpy()[i[1]:i[2] + 1], o.lon.to_numpy()[i[1]:i[2] + 1], st.working_lat, st.working_lon)
                r["dwell_observations_at_stop"] = bool(d.mean() <= Z["inner_dist_m"] + 1)
            rows.append(r)
    A_ = pd.DataFrame(rows)
    A_.to_csv(os.path.join(a.out, "phase_1_3c_audit_sample.csv"), index=False)
    checks = [c for c in A_.columns if c not in ("id", "target_type", "quality_tier")]
    summ = {f"{tt}|{c}": {"checked": int(g[c].notna().sum()), "true": int(g[c].fillna(False).astype(bool).sum())}
            for tt, g in A_.groupby("target_type") for c in checks if g[c].notna().sum()}
    res = {"seed": a.seed, "per_tier": a.per_tier, "sampled": len(A_), "by_tier": {f"{k[0]}|{k[1]}": int(v) for k, v in A_.groupby(["target_type", "quality_tier"]).size().items()},
           "checks": summ, "all_true": all(v["checked"] == v["true"] for v in summ.values())}
    json.dump(res, open(os.path.join(a.out, "phase_1_3c_audit_results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
