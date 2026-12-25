"""Phase 2C batch-composition audit (diagnostic only; the delivered labels are NOT replaced).
Re-runs the unchanged extraction stage with each holdout day ALONE in its batch (all six days separately, in temporary
folders) and compares every resulting passage label with the delivered six-day batch labels, matched by
(run, pattern, from/to scheduled order). Quantifies how much the frozen Phase 1.3B batch-composition sensitivity can
move holdout labels."""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = ["run", "pattern_id", "from_scheduled_order", "to_scheduled_order"]
CMP = ["travel_time_lower_s", "travel_time_upper_s", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts", "quality_tier", "label_available_ts"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pipeline-args", nargs=argparse.REMAINDER, required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "phase_2c_config.json")))
    dates = cfg["holdout"]["dates"]
    rows, diffs = [], []
    for d in dates:
        w = os.path.join(a.tmp, d)
        if not os.path.exists(os.path.join(w, "done")):
            shutil.rmtree(w, ignore_errors=True)
            os.makedirs(os.path.join(w, "segments"))
            os.makedirs(os.path.join(w, "classify"))
            for f in glob.glob(os.path.join(a.work, "segments", f"b*_{d}.parquet")):
                os.symlink(f, os.path.join(w, "segments", os.path.basename(f)))
            for f in glob.glob(os.path.join(a.work, "classify", "runs_b*.parquet")):
                os.symlink(f, os.path.join(w, "classify", os.path.basename(f)))
            r = subprocess.run([sys.executable, os.path.join(HERE, "phase_2c_holdout.py")] + a.pipeline_args + ["--work", w, "--stage", "extract"], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
            open(os.path.join(w, "done"), "w").write("ok")
        for b in range(16):
            fb = os.path.join(a.work, "extract", f"passage_b{b:02d}.parquet")
            fd = os.path.join(w, "extract", f"passage_b{b:02d}.parquet")
            B = pd.read_parquet(fb, columns=KEY + CMP + ["service_date"]) if pq.read_metadata(fb).num_rows else pd.DataFrame(columns=KEY + CMP + ["service_date"])
            B = B[B.service_date.astype(str) == d]
            D = pd.read_parquet(fd, columns=KEY + CMP) if pq.read_metadata(fd).num_rows else pd.DataFrame(columns=KEY + CMP)
            for X in (B, D):
                X["pattern_id"] = X.pattern_id.astype(str)
            J = B.merge(D, on=KEY, how="outer", suffixes=("_batch6", "_day"), indicator=True)
            both = J._merge == "both"
            same = np.ones(both.sum(), bool)
            for c in CMP:
                x, y = J.loc[both, c + "_batch6"], J.loc[both, c + "_day"]
                if c == "quality_tier":
                    eq = x.astype(str).to_numpy() == y.astype(str).to_numpy()
                else:  # numeric comparison: an int64 column of one batch and a float64 column of another are the same value
                    xv, yv = pd.to_numeric(x).to_numpy(float), pd.to_numeric(y).to_numpy(float)
                    eq = (xv == yv) | (np.isnan(xv) & np.isnan(yv))
                same &= eq
            rows.append({"service_date": d, "bucket": b, "labels_six_day_batch": int(len(B)), "labels_single_day_batch": int(len(D)), "matched": int(both.sum()),
                         "matched_identical": int(same.sum()), "matched_different": int((~same).sum()), "only_in_six_day_batch": int((J._merge == "left_only").sum()),
                         "only_in_single_day_batch": int((J._merge == "right_only").sum())})
            dd = J[both][~same]
            if len(dd):
                diffs.append(dd.assign(service_date=d, bucket=b, kind="bounds_differ"))
            for side, k in (("left_only", "only_in_six_day_batch"), ("right_only", "only_in_single_day_batch")):
                x = J[J._merge == side]
                if len(x):
                    diffs.append(x.assign(service_date=d, bucket=b, kind=k))
    Rr = pd.DataFrame(rows)
    Rr.to_csv(os.path.join(a.out, "phase_2c_batch_sensitivity_by_bucket_day.csv"), index=False)
    D = pd.concat(diffs, ignore_index=True) if diffs else pd.DataFrame()
    if len(D):
        D = D.drop(columns=["_merge"])
        D["delta_lower_s"] = D.get("travel_time_lower_s_day") - D.get("travel_time_lower_s_batch6")
        D["delta_upper_s"] = D.get("travel_time_upper_s_day") - D.get("travel_time_upper_s_batch6")
        bd = (D.kind == "bounds_differ") & ((D.delta_lower_s != 0) | (D.delta_upper_s != 0))
        D.loc[(D.kind == "bounds_differ") & ~bd, "kind"] = "other_field_only"
    D.to_csv(os.path.join(a.out, "phase_2c_batch_sensitivity_differences.csv"), index=False)
    tot = Rr[["labels_six_day_batch", "labels_single_day_batch", "matched", "matched_identical", "matched_different", "only_in_six_day_batch", "only_in_single_day_batch"]].sum().to_dict()
    byday = Rr.groupby("service_date")[["labels_six_day_batch", "matched_different", "only_in_six_day_batch", "only_in_single_day_batch"]].sum().to_dict("index")
    res = {"denominator": "delivered six-day-batch passage labels", "totals": {k: int(v) for k, v in tot.items()},
           "matched_with_different_bounds": int((D.kind == "bounds_differ").sum()) if len(D) else 0,
           "matched_same_bounds_other_field_differs": int((D.kind == "other_field_only").sum()) if len(D) else 0,
           "runs_involved": int(D.run.nunique()) if len(D) else 0, "patterns_involved": int(D.pattern_id.nunique()) if len(D) else 0,
           "share_differing_or_unmatched": (tot["matched_different"] + tot["only_in_six_day_batch"]) / tot["labels_six_day_batch"], "by_date": byday,
           "abs_delta_s_quantiles": {} if not len(D) else {q: float(np.nanquantile(np.abs(np.r_[D.delta_lower_s.dropna(), D.delta_upper_s.dropna()]), q)) for q in (0.5, 0.9, 1.0)},
           "note": "the delivered labels come from one six-day batch per bucket and are not replaced; this run is diagnostic"}
    json.dump(res, open(os.path.join(a.out, "phase_2c_batch_sensitivity.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
