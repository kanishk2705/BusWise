"""Phase 2A mutation tests: every deliberate leak or label corruption must be rejected by the independent checks."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tests", "modelling"))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
import checks_2a as K  # noqa: E402
import phase_2a_models as M  # noqa: E402


def case(name, fn, expect_fail):
    try:
        fn()
        got, msg = "pass", None
    except AssertionError as e:
        got, msg = "fail", str(e)[:200]
    ok = got == ("fail" if expect_fail else "pass")
    print(("OK   " if ok else "BAD  ") + name + " -> " + got + (f": {msg}" if msg else ""), flush=True)
    return {"case": name, "expected": "fail" if expect_fail else "pass", "got": got, "message": msg, "detected_as_expected": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p13c", required=True)
    ap.add_argument("--results", default="/home/claude/results/modelling_phase2a")
    a = ap.parse_args()
    rp = os.path.join(a.work, "rows.parquet")

    def rows(cols, parts=None):
        R = pq.read_table(rp, columns=cols, filters=[("partition", "in", parts)] if parts else None).to_pandas()
        for c in R.columns:
            if str(R[c].dtype) == "category":
                R[c] = R[c].astype(str)
        return R

    S = rows(["partition", "service_date", "run"])
    RT = rows(["rid", "seg", "cutoff_ts", "label_available_ts", "mid_c", "src_pb_label_ts", "src_up_label_ts", "pb_mid", "pb_width", "pb_age_s"], ["validation"])
    rng = np.random.default_rng(2026)
    res = []
    res.append(case("control: real split", lambda: K.check_split(S), False))

    def wrong_date():
        X = S.copy()
        X.loc[X.service_date == "2026-12-03", "partition"] = "train"
        K.check_split(X)
    res.append(case("test date relabelled as training", wrong_date, True))

    def shared_run():
        X = S.copy()
        i = X.index[X.partition == "test_in_period"][0]
        X.loc[i, "run"] = X.loc[X.partition == "train", "run"].iloc[0]
        K.check_split(X)
    res.append(case("one run in train and test (group leakage)", shared_run, True))

    res.append(case("control: real-time sources", lambda: K.check_realtime_sources(RT), False))

    def leak_pb():
        X = RT.copy()
        i = X.index[X.src_pb_label_ts.notna()][0]
        X.loc[i, "src_pb_label_ts"] = X.loc[i, "cutoff_ts"] + 60
        K.check_realtime_sources(X)
    res.append(case("previous-traversal label available after the cutoff", leak_pb, True))

    def leak_up():
        X = RT.copy()
        i = X.index[X.src_up_label_ts.notna()][0]
        X.loc[i, "src_up_label_ts"] = X.loc[i, "cutoff_ts"] + 1
        K.check_realtime_sources(X)
    res.append(case("upstream label available after the cutoff", leak_up, True))

    sample = RT.sample(400, random_state=1)
    VAL = rows(["rid", "seg", "cutoff_ts", "label_available_ts", "mid_c"], ["train", "validation"])
    res.append(case("control: previous traversal brute force", lambda: K.check_pb(VAL, sample), False))

    def future_pb():
        X = sample.copy()
        X["pb_mid"] = X.mid_c          # the row's own (future) label used as the 'previous' traversal
        K.check_pb(VAL, X)
    res.append(case("previous-traversal feature replaced by the row's own label", future_pb, True))

    res.append(case("control: feature list", lambda: K.check_feature_list(M.FEATURES), False))
    res.append(case("own upper bound used as a feature", lambda: K.check_feature_list(M.FEATURES + ["travel_time_upper_s"]), True))
    res.append(case("label availability timestamp used as a feature", lambda: K.check_feature_list(M.FEATURES + ["label_available_ts"]), True))
    res.append(case("full-run diagnostic (route_confidence) used as a feature", lambda: K.check_feature_list(M.FEATURES + ["route_confidence"]), True))
    res.append(case("unregistered feature", lambda: K.check_feature_list(M.FEATURES + ["new_feature"]), True))

    cap = K.CFG["split"]["validation"][0]
    X = M.load_rows(a.work, ["validation"]).sample(60, random_state=3).reset_index(drop=True)
    X = M.attach_hist(X, a.work, cap)
    H = rows(["seg", "service_date", "travel_time_lower_s", "travel_time_upper_s"], ["train", "validation"])
    H = H[H.seg.isin(X.seg)]
    res.append(case("control: historical features", lambda: K.check_hist(H, X, cap), False))

    def hist_with_validation():
        Y = X.copy()
        for i, r in Y.iterrows():
            g = H[(H.seg == r.seg) & (H.service_date <= r.service_date)]   # includes validation days up to the row's own date
            Y.loc[i, "h_seg_q50"] = K.pooled_median(g.travel_time_lower_s.to_numpy(), g.travel_time_upper_s.to_numpy())
        K.check_hist(H, Y, cap)
    res.append(case("historical table includes validation-period labels", hist_with_validation, True))

    L = rows(["rid", "travel_time_lower_s", "travel_time_upper_s"]).sort_values("rid").reset_index(drop=True)
    P = pq.read_table(os.path.join(a.p13c, "stop_to_stop_passage_travel_times.parquet"), columns=["travel_time_lower_s", "travel_time_upper_s"]).to_pandas()
    res.append(case("control: target bounds", lambda: K.check_targets(L, P), False))

    def shifted():
        Y = L.copy()
        Y.loc[5, "travel_time_lower_s"] += 1
        K.check_targets(Y, P)
    res.append(case("target lower bound shifted by 1 s", shifted, True))

    def midpoint_labels():
        Y = L.copy()
        m = (Y.travel_time_lower_s + Y.travel_time_upper_s) / 2
        Y["travel_time_lower_s"] = m
        Y["travel_time_upper_s"] = m
        K.check_targets(Y, P)
    res.append(case("interval labels replaced by midpoints", midpoint_labels, True))

    def dropped_overlap():
        K.check_targets(L[L.travel_time_lower_s > 0], P)
    res.append(case("overlapping/non-positive rows dropped", dropped_overlap, True))

    D = pd.DataFrame({"rid": [1, 2, 3], "historical_average": [50.0, 60.0, 70.0]})
    res.append(case("control: predictions", lambda: K.check_predictions(D, ["historical_average"]), False))
    res.append(case("duplicate prediction row", lambda: K.check_predictions(pd.concat([D, D.iloc[:1]]), ["historical_average"]), True))
    res.append(case("invalid (negative) prediction", lambda: K.check_predictions(D.assign(historical_average=[50.0, -1.0, 70.0]), ["historical_average"]), True))

    lo, up, pr = np.array([10.0, 50.0]), np.array([60.0, 90.0]), np.array([30.0, 100.0])
    res.append(case("control: metric arithmetic", lambda: K.check_metrics(pr, lo, up, 0.5, 5.0), False))
    res.append(case("coverage misreported", lambda: K.check_metrics(pr, lo, up, 0.6, 5.0), True))
    res.append(case("violation computed against the midpoint", lambda: K.check_metrics(pr, lo, up, 0.5, np.abs(pr - (lo + up) / 2).mean()), True))

    res.append(case("control: Kalman causality", lambda: K.check_kalman_causality(M.kalman_predict), False))

    def leaky_kalman(R, base, tau, q, r0):
        R2 = R.copy()
        R2["label_available_ts"] = R2.cutoff_ts      # measurement used as soon as the bus passes (before its label exists)
        return M.kalman_predict(R2, base, tau, q, r0)
    res.append(case("Kalman ingests measurements at their cutoff instead of label availability", lambda: K.check_kalman_causality(leaky_kalman), True))

    A = pd.read_parquet(os.path.join(a.results, "artifacts", "achar_validation_predictions.parquet"))
    res.append(case("control: NNKF inputs", lambda: K.check_achar_inputs(A), False))

    def achar_leak():
        Y = A.copy()
        i = Y.index[Y.achar_nnkf.notna()][0]
        Y.loc[i, "achar_input_max_label_ts"] = Y.loc[i, "cutoff_ts"] + 30
        K.check_achar_inputs(Y)
    res.append(case("NNKF input available only after the cutoff", achar_leak, True))

    n_ok = sum(r["detected_as_expected"] for r in res)
    print(f"\n{n_ok}/{len(res)} cases as expected")
    json.dump(res, open(os.path.join(a.out, "phase_2a_mutation_results.json"), "w"), indent=1)
    sys.exit(0 if n_ok == len(res) else 1)


if __name__ == "__main__":
    main()
