"""Phase 2B freeze.
  1. read the validation-only selection (phase_2b_selection.json);
  2. refit the selected configuration on train + validation twice, in two separate processes with different
     PYTHONHASHSEED, and require byte-identical model files and route dictionaries;
  3. write and hash the freeze record (before anything else is scored);
  4. only then score the Phase 2A test dates once as a HISTORICAL BENCHMARK (already examined, not unseen), with both
     refits, and require identical predictions.
The pre-registered 18-23 Dec holdout is not touched here."""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
import phase_2a_common as C  # noqa: E402
sys.path.insert(0, HERE)
import phase_2b_train as T2B  # noqa: E402

REFIT = ["2026-11-15", "2026-12-02"]
CAP = "2026-12-03"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sh(cmd, env_seed, log):
    env = dict(os.environ, PYTHONHASHSEED=env_seed)
    with open(log, "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        raise SystemExit(f"failed: {' '.join(cmd[2:6])} (see {log})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p2a-preds", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sel = json.load(open(os.path.join(a.tables, "phase_2b_selection.json")))
    route = sel["route_choice"]["selected"]
    fexp = sel["fraction_choice"]["selected_experiment"]
    res = json.load(open(os.path.join(a.exp, fexp, "result.json")))
    assert res["route"] == route
    frac, rounds = res["fraction"], res["best_iteration"]
    T = os.path.join(HERE, "phase_2b_train.py")
    reps = {}
    for tag, seed in (("A", "1"), ("B", "4242")):
        o = os.path.join(a.out, f"refit_{tag}")
        if not os.path.exists(os.path.join(o, "refit.json")):
            os.makedirs(o, exist_ok=True)
            sh([sys.executable, T, "--stage", "refit", "--work", a.work, "--out", o, "--fit", *REFIT, "--cap", CAP, "--route", route,
                "--fraction", str(frac), "--exclude-nonpositive", "--rounds", str(rounds)], seed, os.path.join(o, "refit.log"))
        reps[tag] = json.load(open(os.path.join(o, "refit.json")))
    files = ["model.txt"] + (["route_dictionary.json"] if route != "none" else [])
    ident = {f: sha(os.path.join(a.out, "refit_A", f)) == sha(os.path.join(a.out, "refit_B", f)) for f in files}
    if not all(ident.values()):
        json.dump({"identical": ident}, open(os.path.join(a.out, "refit_mismatch.json"), "w"))
        raise SystemExit(f"refits differ: {ident}")
    cfg = json.load(open(os.path.join(HERE, "phase_2b_config.json")))
    pre = json.load(open(os.path.join(os.path.dirname(a.tables), "preflight", "phase_2b_preflight.json")))
    rec = {"phase": "2B", "frozen_at_commit": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "config_version": cfg["config_version"], "config_sha256": sha(os.path.join(HERE, "phase_2b_config.json")),
           "model": "LightGBM gradient boosting, interval-censored log-normal AFT objective (custom gradient/hessian), sigma 0.25, init score = log past-only HA_segment_hour",
           "hyperparameters": reps["A"]["lgb_params"], "rounds": rounds, "rounds_source": f"best iteration of {fexp} on validation",
           "features": list(T2B.BASE_FEATURES) + ([] if route == "none" else ["route_feature"]),
           "route_policy": {"variant": route, "definition": cfg["route_variants"][route] if route in cfg["route_variants"] else None,
                            "mapping_built_from": "refit training rows only (15 Nov - 2 Dec)"},
           "training_data": {"dates": REFIT, "history_cap": CAP, "run_fraction": frac, "rows": reps["A"]["fit_rows"],
                             "nonpositive_upper_rows_in_sample": reps["A"]["nonpositive_rows_in_fit_dates_sample"],
                             "exclusion_policy": cfg["excluded_label_policy"]["rule"]},
           "selection": sel, "environment": pre["environment"], "lightgbm_version": pre["environment"]["packages"]["lightgbm"],
           "model_sha256": reps["A"]["model_sha256"], "route_dictionary_sha256": sha(os.path.join(a.out, "refit_A", "route_dictionary.json")) if route != "none" else None,
           "refit_A_vs_B_identical": ident, "refit_seconds": {k: v["seconds"] for k, v in reps.items()}, "refit_peak_rss_gb": {k: v["peak_rss_gb"] for k, v in reps.items()},
           "untouched_holdout": "2026-12-18..23 raw files, hashes in preflight; not scored in Phase 2B"}
    fr = os.path.join(a.out, "phase_2b_freeze_record.json")
    json.dump(rec, open(fr, "w"), indent=1)
    print("freeze record", sha(fr), flush=True)
    # ---- historical benchmark (after freeze) --------------------------------------------------------------
    pr = {}
    for tag, seed in (("A", "7"), ("B", "99")):
        f = os.path.join(a.out, f"historical_benchmark_predictions_{tag}.parquet")
        cmd = [sys.executable, T, "--stage", "predict", "--work", a.work, "--model", os.path.join(a.out, f"refit_{tag}", "model.txt"), "--route", route,
               "--partitions", "test_in_period,test_post_gap", "--cap", CAP, "--pred-out", f]
        if route != "none":
            cmd += ["--route-dict", os.path.join(a.out, f"refit_{tag}", "route_dictionary.json")]
        if not os.path.exists(f):
            sh(cmd, seed, f + ".log")
        pr[tag] = pd.read_parquet(f)
    same = bool(np.array_equal(pr["A"].pred.to_numpy(), pr["B"].pred.to_numpy()) and np.array_equal(pr["A"].rid.to_numpy(), pr["B"].rid.to_numpy()))
    P = pr["A"]
    P2 = pd.read_parquet(a.p2a_preds, columns=["rid", "partition", "historical_average", "lightgbm_interval"])
    import pyarrow.parquet as pq
    L = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=["rid", "travel_time_lower_s", "travel_time_upper_s", "route_id"],
                      filters=[("partition", "in", ["test_in_period", "test_post_gap"])]).to_pandas()
    L["route_id"] = L.route_id.astype(str)
    D = P.merge(P2, on=["rid", "partition"], how="inner").merge(L, on="rid", how="inner")
    assert len(D) == len(P) == len(P2), (len(D), len(P), len(P2))
    if route != "none":
        seen = set(json.load(open(os.path.join(a.out, "refit_A", "route_dictionary.json")))["map"])
        D["route_unseen_in_fit"] = ~D.route_id.isin(seen)
    rows = []
    for part, g in D.groupby("partition"):
        for model, col in (("phase_2b_lightgbm_interval", "pred"), ("phase_2a_lightgbm_interval", "lightgbm_interval"), ("phase_2a_historical_average", "historical_average")):
            m = C.interval_metrics(g[col].to_numpy(), g.travel_time_lower_s.to_numpy(), g.travel_time_upper_s.to_numpy())
            rows.append({"partition": part, "model": model, "status": "historical benchmark - already examined, not unseen", **m})
        u = g[g.route_unseen_in_fit] if "route_unseen_in_fit" in g else g.iloc[:0]
        if len(u):
            m = C.interval_metrics(u.pred.to_numpy(), u.travel_time_lower_s.to_numpy(), u.travel_time_upper_s.to_numpy())
            rows.append({"partition": part, "model": "phase_2b_lightgbm_interval [routes unseen in refit]", "status": "historical benchmark - already examined, not unseen", **m})
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(a.tables, "phase_2b_historical_benchmark.csv"), index=False)
    fp = {"freeze_record_sha256": sha(fr), "model_sha256": rec["model_sha256"], "route_dictionary_sha256": rec["route_dictionary_sha256"],
          "historical_benchmark_predictions_sha256": sha(os.path.join(a.out, "historical_benchmark_predictions_A.parquet")),
          "historical_benchmark_prediction_values_sha256": hashlib.sha256(np.ascontiguousarray(P.pred.to_numpy()).tobytes()).hexdigest(),
          "predictions_A_vs_B_identical": same, "benchmark_rows": int(len(P))}
    json.dump(fp, open(os.path.join(a.out, "phase_2b_fingerprints.json"), "w"), indent=1)
    print(json.dumps(fp, indent=1))
    print(B[["partition", "model", "n", "mean_violation_s", "coverage"]].to_string())


if __name__ == "__main__":
    main()
