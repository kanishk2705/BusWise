"""Phase 2C method validation: compare the Phase 2C pipeline run on FROZEN dates with the frozen Phase 1.3A run classes
and Phase 1.3C labels of the same dates. Runs are matched by (vehicle_id, trip_id, first timestamp), because run IDs
differ by construction. Writes a JSON summary and a CSV of every difference."""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COMPARE = ["travel_time_lower_s", "travel_time_upper_s", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts", "quality_tier",
           "cutoff_ts", "label_available_ts", "segment_length_m", "pattern_association", "run_class", "route_confidence", "non_positive_lower",
           "midpoint_order_inverted", "flag_implausibly_fast", "flag_very_slow", "to_gtfs_stop_id", "from_gtfs_stop_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--p13a", required=True)
    ap.add_argument("--p13c", required=True)
    ap.add_argument("--dates", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dates = a.dates.split(",")
    os.makedirs(a.out, exist_ok=True)
    FR = pd.read_parquet(os.path.join(a.p13a, "evidence", "route_runs.parquet"), columns=["run", "route_id", "vehicle_id", "trip_id", "date", "t0", "run_class", "n_points"])
    FR = FR[FR.date.isin(dates)]
    NR = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(a.work, "segments", "runs_*.parquet"))], ignore_index=True)
    RA = pd.read_parquet(os.path.join(a.work, "run_attachment.parquet"))
    key = ["vehicle_id", "trip_id", "t0"]
    for D in (FR, NR, RA):
        D["vehicle_id"] = D.vehicle_id.astype(str)
        D["trip_id"] = D.trip_id.astype(str)
    runs = FR.merge(RA[key + ["run", "run_class", "n_points", "route_id"]], on=key, how="outer", suffixes=("_frozen", "_replay"), indicator=True)
    res = {"dates": dates, "runs_frozen": int(len(FR)), "runs_replay": int(len(RA)), "run_match": runs._merge.value_counts().to_dict()}
    both = runs[runs._merge == "both"]
    res["run_points_equal"] = int((both.n_points_frozen == both.n_points_replay).sum())
    # frozen route_runs holds only routes Phase 1.3A classified; live-only routes were classified on their own GPS reference
    # there, while Phase 2C does not classify them (no frozen stop sequence): compare classes on routes with a stop sequence
    rc = both[both.run_class_replay != "route_not_in_frozen_reference"]
    res["run_class_compared"] = int(len(rc))
    res["run_class_equal"] = int((rc.run_class_frozen == rc.run_class_replay).sum())
    diffs = [rc[rc.run_class_frozen != rc.run_class_replay].assign(what="run_class")]
    # labels
    cols = ["run", "vehicle_id", "trip_id", "pattern_id", "from_scheduled_order", "to_scheduled_order"] + COMPARE
    F = pq.read_table(os.path.join(a.p13c, "stop_to_stop_passage_travel_times.parquet"), columns=cols + ["service_date"],
                      filters=[("service_date", "in", dates)]).to_pandas()
    N = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(a.work, "extract", "passage_b*.parquet")) if pq.read_metadata(f).num_rows], ignore_index=True)
    F = F.merge(FR[["run", "t0"]], on="run")
    N = N.merge(RA[["run", "t0"]], on="run")
    for D in (F, N):
        D["pattern_id"] = D.pattern_id.astype(str)
        D["vehicle_id"] = D.vehicle_id.astype(str)
        D["trip_id"] = D.trip_id.astype(str)
    lk = key + ["pattern_id", "from_scheduled_order", "to_scheduled_order"]
    J = F.merge(N, on=lk, how="outer", suffixes=("_frozen", "_replay"), indicator=True)
    res["passage_labels_frozen"] = int(len(F))
    res["passage_labels_replay"] = int(len(N))
    res["passage_label_match"] = J._merge.value_counts().to_dict()
    B = J[J._merge == "both"]
    eq = {}
    for c in COMPARE:
        x, y = B[c + "_frozen"], B[c + "_replay"]
        if x.dtype.kind in "fi" and y.dtype.kind in "fi":
            same = (x.to_numpy(float) == y.to_numpy(float)) | (np.isnan(x.to_numpy(float)) & np.isnan(y.to_numpy(float)))
        else:
            same = x.astype(str).to_numpy() == y.astype(str).to_numpy()
        eq[c] = int(same.sum())
        if (~same).any():
            diffs.append(B.loc[~same, lk + [c + "_frozen", c + "_replay"]].assign(what=c))
    res["passage_fields_equal_of_matched"] = {"matched": int(len(B)), **eq}
    res["identical"] = bool(res["passage_label_match"].get("left_only", 0) == 0 and res["passage_label_match"].get("right_only", 0) == 0
                            and all(v == len(B) for v in eq.values()) and res["run_class_equal"] == res["run_class_compared"])
    for side in ("left_only", "right_only"):
        diffs.append(J[J._merge == side][lk].assign(what=f"label_{side}"))
    pd.concat(diffs, ignore_index=True).to_csv(os.path.join(a.out, "phase_2c_replay_differences.csv"), index=False)
    json.dump(res, open(os.path.join(a.out, "phase_2c_replay_check.json"), "w"), indent=1, default=int)
    print(json.dumps(res, indent=1, default=int))


if __name__ == "__main__":
    main()
