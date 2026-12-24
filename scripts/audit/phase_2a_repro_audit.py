"""Phase 2A audit: actual scope of rerun B and numerical differences per prediction column (read-only)."""
import argparse
import csv
import json
import os
import re

import numpy as np
import pandas as pd

STAGES = [
    ("feature build (rows, history, lag tables)", "rerun", "work/*"),
    ("HA and Kalman validation selection", "rerun", "selection_parts/ha_kalman.*"),
    ("LightGBM selection grid point 0 (interval, 63 leaves, sigma 0.25)", "rerun", "selection_parts/lgb_0.json"),
    ("LightGBM selection grid points 1-5", "COPIED from run A (not rerun)", "selection_parts/lgb_1..5.json"),
    ("selection merge", "rerun (on rerun 0 + copied 1-5)", "model_selection.json, validation_results.csv"),
    ("Achar NNKF validation selection (both variants, 10 patterns, 4 architectures)", "rerun", "achar_selection.json, achar_validation_*"),
    ("final refit LightGBM interval (train+validation)", "rerun, but with best_iteration 427 from rerun grid point 0 (run A: 458)", "artifacts/lightgbm_interval.txt"),
    ("final refit LightGBM midpoint L1", "rerun", "artifacts/lightgbm_midpoint_l1.txt"),
    ("test prediction HA, Kalman, LightGBM (both)", "rerun", "artifacts/test_predictions_core.parquet"),
    ("Achar NNKF final fit and test prediction", "rerun", "artifacts/achar_test_predictions.parquet"),
    ("evaluation tables", "rerun", "*.csv"),
    ("charts", "rerun", "charts/*.png"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--rerun-out", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--audit", required=True)
    a = ap.parse_args()
    cmp_ = pd.read_csv(os.path.join(a.validation, "phase_2a_rerun_comparison.csv"))
    rows = []
    for st, status, files in STAGES:
        rows.append({"record": "stage", "item": st, "status": status, "files": files})
    for r in cmp_.itertuples():
        rows.append({"record": "file", "item": f"{r.area}/{r.file}", "status": "identical" if r.identical else "DIFFERS", "files": r.file,
                     "bytes": r.bytes, "run_A_sha256": r.run_A_sha256, "run_B_sha256": r.run_B_sha256,
                     "note": "copied from run A, identical by construction" if re.match(r"selection_parts/lgb_[1-5]\.json", r.file) else ""})
    A = pd.read_parquet(os.path.join(a.results, "artifacts", "test_predictions_all.parquet"))
    B = pd.read_parquet(os.path.join(a.rerun_out, "artifacts", "test_predictions_all.parquet"))
    assert (A.rid.to_numpy() == B.rid.to_numpy()).all()
    for c in A.columns:
        if c in ("rid", "partition"):
            continue
        if A[c].dtype == object or c in ("achar_reason", "ha_level"):
            x, y = A[c].fillna("NA").astype(str).to_numpy(), B[c].fillna("NA").astype(str).to_numpy()
            rows.append({"record": "prediction_column", "item": c, "status": "identical" if (x == y).all() else "DIFFERS", "n_rows_different": int((x != y).sum())})
            continue
        x, y = A[c].to_numpy(float), B[c].to_numpy(float)
        both = ~np.isnan(x) & ~np.isnan(y)
        d = np.abs(x[both] - y[both])
        rows.append({"record": "prediction_column", "item": c, "status": "identical" if np.array_equal(x, y, equal_nan=True) else "DIFFERS",
                     "n_rows_compared": int(both.sum()), "n_rows_different": int((d > 0).sum()), "max_abs_difference_s": float(d.max()) if len(d) else 0.0,
                     "mean_abs_difference_s": float(d.mean()) if len(d) else 0.0, "p99_abs_difference_s": float(np.quantile(d, 0.99)) if len(d) else 0.0,
                     "nan_pattern_identical": bool((np.isnan(x) == np.isnan(y)).all())})
    ma = pd.read_csv(os.path.join(a.results, "model_comparison.csv"))
    mb = pd.read_csv(os.path.join(a.rerun_out, "model_comparison.csv"))
    mm = ma.merge(mb, on=["test_set", "evaluation_set", "model"], suffixes=("_A", "_B"))
    for r in mm.itertuples():
        rows.append({"record": "metric", "item": f"{r.test_set}|{r.evaluation_set}|{r.model}", "status": "identical" if (r.mean_violation_s_A == r.mean_violation_s_B and r.coverage_A == r.coverage_B) else "DIFFERS",
                     "mean_violation_A_s": r.mean_violation_s_A, "mean_violation_B_s": r.mean_violation_s_B, "abs_diff_mean_violation_s": abs(r.mean_violation_s_A - r.mean_violation_s_B),
                     "coverage_A": r.coverage_A, "coverage_B": r.coverage_B, "abs_diff_coverage": abs(r.coverage_A - r.coverage_B)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.audit, "phase_2a_reproducibility_audit.csv"), index=False)
    print(out[out.record != "file"].to_string())
    print(out[out.record == "file"].status.value_counts())


if __name__ == "__main__":
    main()
