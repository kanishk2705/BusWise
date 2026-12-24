"""Phase 2A final audit (read-only on frozen outputs): non-positive upper-bound targets, bootstrap robustness,
service-date sensitivity, route dominance. Writes only into --audit. Never refits or re-predicts the test set."""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
import phase_2a_common as C  # noqa: E402
import phase_2a_models as M  # noqa: E402

CORE = ["historical_average", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]
ALL = CORE + ["achar_nnkf", "achar_nnkf_constrained", "historical_average_paper"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metrics(pred, lo, up):
    v = np.maximum(np.maximum(lo - pred, 0.0), pred - up)
    return {"n": int(len(v)), "coverage": float((v == 0).mean()) if len(v) else np.nan, "mean_violation_s": float(v.mean()) if len(v) else np.nan,
            "median_violation_s": float(np.median(v)) if len(v) else np.nan, "mae_vs_midpoint_s": float(np.abs(pred - (lo + up) / 2).mean()) if len(v) else np.nan}


def route_bootstrap(D, models, B, seed):
    """Independent re-implementation. Resample routes with replacement (all rows of a sampled route kept); every model
    is evaluated on the same resampled rows (paired). Returns per-model CIs of mean violation and coverage, and paired
    differences versus the historical average."""
    rng = np.random.default_rng(seed)
    ur, inv = np.unique(D.route_code.to_numpy(), return_inverse=True)
    n_r = np.bincount(inv, minlength=len(ur)).astype(float)
    idx = rng.integers(0, len(ur), size=(B, len(ur)))
    nb = n_r[idx].sum(1)
    S = {}
    for m in models:
        v = D["viol_" + m].to_numpy()
        S[m] = (np.bincount(inv, weights=v, minlength=len(ur)), np.bincount(inv, weights=(v == 0).astype(float), minlength=len(ur)))
    out = {}
    ref_v, ref_c = S["historical_average"]
    for m in models:
        sv, sc = S[m]
        mv = sv[idx].sum(1) / nb
        cv = sc[idx].sum(1) / nb
        dv = (sv - ref_v)[idx].sum(1) / nb
        dc = (sc - ref_c)[idx].sum(1) / nb
        q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))  # noqa: E731
        out[m] = {"mean_violation_ci": q(mv), "coverage_ci": q(cv), "diff_violation_vs_HA_ci": q(dv), "diff_coverage_vs_HA_ci": q(dc),
                  "share_resamples_diff_violation_below_0": float((dv < 0).mean())}
    return out, len(ur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--p13c", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.audit, exist_ok=True)
    cfg = C.load_cfg()
    frozen = {f: sha(os.path.join(a.results, "artifacts", f)) for f in ("test_predictions_all.parquet", "test_predictions_core.parquet", "achar_test_predictions.parquet")}

    # ------------------------------------------------------------------ 1. non-positive upper bounds: trace
    p13c = os.path.join(a.p13c, "stop_to_stop_passage_travel_times.parquet")
    T = pq.read_table(p13c, filters=[("travel_time_upper_s", "<=", 0)]).to_pandas()
    rid_all = pq.read_table(p13c, columns=["travel_time_upper_s"]).column(0).to_numpy()
    T["rid"] = np.flatnonzero(rid_all <= 0)
    inv = pd.read_csv(os.path.join(a.p13c, "evidence", "phase_1_3b_midpoint_inverted_pairs.csv"))
    T = T.merge(inv[["run", "from_scheduled_order", "treatment"]].rename(columns={"treatment": "phase_1_3c_inversion_trace"}), on=["run", "from_scheduled_order"], how="left")
    part = C.partition_of(cfg)
    T["partition"] = T.service_date.astype(str).map(part)
    T["to_upper_minus_from_lower_s"] = T.to_upper_ts - T.from_lower_ts
    T["to_upper_before_from_upper"] = T.to_upper_ts < T.from_upper_ts
    T["to_lower_before_from_lower"] = T.to_lower_ts < T.from_lower_ts
    keep = ["rid", "pair_id", "partition", "service_date", "route_id", "pattern_id", "run", "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id",
            "to_gtfs_stop_id", "segment_length_m", "travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "quality_tier", "midpoint_order_inverted",
            "from_category", "to_category", "from_event_id", "to_event_id", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts",
            "to_upper_before_from_upper", "to_lower_before_from_lower", "run_class", "route_confidence", "phase_1_3c_inversion_trace"]
    T[keep].sort_values(["service_date", "run"]).to_csv(os.path.join(a.audit, "phase_2a_nonpositive_targets_trace.csv"), index=False)
    trace = {"rows": int(len(T)), "by_partition": T.partition.value_counts().to_dict(), "all_midpoint_order_inverted": bool(T.midpoint_order_inverted.all()),
             "all_in_phase_1_3b_inversion_list": bool(T.phase_1_3c_inversion_trace.notna().all()), "tiers": T.quality_tier.value_counts().to_dict(),
             "upper_s_range": [float(T.travel_time_upper_s.min()), float(T.travel_time_upper_s.max())],
             "lower_s_range": [float(T.travel_time_lower_s.min()), float(T.travel_time_lower_s.max())],
             "segment_length_m_median": float(T.segment_length_m.median()), "segment_length_m_range": [float(T.segment_length_m.min()), float(T.segment_length_m.max())],
             "share_to_upper_before_from_upper": float(T.to_upper_before_from_upper.mean()), "routes": int(T.route_id.nunique()), "patterns": int(T.pattern_id.nunique()),
             "from_to_categories": T.groupby(["from_category", "to_category"]).size().to_dict()}
    trace["from_to_categories"] = {f"{k[0]}->{k[1]}": int(v) for k, v in trace["from_to_categories"].items()}

    # AFT floor: share of the training likelihood and gradient at the initial score (fold V training sample)
    Tr = M.lgb_training_rows(a.work, ["train"], cfg["split"]["validation"][0], cfg)
    Tr["ha_init"] = M.ha_init(Tr)
    lo_log = np.where(Tr.travel_time_lower_s > 0, np.log(np.maximum(Tr.travel_time_lower_s, 1e-9)), -np.inf)
    up_log = np.log(np.maximum(Tr.travel_time_upper_s, 1.0))
    gh = M.aft_objective(lo_log, up_log, 0.25)
    g, h, nll = gh(np.log(Tr.ha_init.to_numpy()))
    bad = (Tr.travel_time_upper_s <= 0).to_numpy()
    trace["aft_floor"] = {"training_rows_fold_V": int(len(Tr)), "nonpositive_rows_in_fold_V_training_sample": int(bad.sum()),
                          "share_of_total_abs_gradient_at_init": float(np.abs(g[bad]).sum() / np.abs(g).sum()),
                          "share_of_total_nll_at_init": float(nll[bad].sum() / nll.sum()),
                          "mean_abs_gradient_ratio_bad_vs_other": float(np.abs(g[bad]).mean() / np.abs(g[~bad]).mean()) if bad.any() else None,
                          "init_prediction_s_median_bad_rows": float(np.median(Tr.ha_init.to_numpy()[bad])) if bad.any() else None}
    del Tr, g, h, nll, lo_log, up_log
    Tr2 = M.load_rows(a.work, ["train", "validation"])
    Tr2 = Tr2[Tr2.service_date > cfg["split"]["train"][0]]
    keep2 = (pd.util.hash_pandas_object(Tr2.run, index=False).to_numpy() % 1000) < 500
    trace["aft_floor"]["nonpositive_rows_in_final_refit_sample"] = int(((Tr2.travel_time_upper_s <= 0).to_numpy() & keep2).sum())
    trace["aft_floor"]["final_refit_rows"] = int(keep2.sum())
    del Tr2

    # validation selection: recompute HA candidates and the selected Kalman on validation with and without the rows
    cap = cfg["split"]["validation"][0]
    V = M.attach_hist(M.load_rows(a.work, ["validation"]), a.work, cap)
    V7 = M.attach_hist(V[[c for c in V.columns if not c.startswith("h_") and c not in ("pace_q50", "lag7_segh_q50", "H")]].copy(), a.work, cap, window=7)
    lo_v, up_v = V.travel_time_lower_s.to_numpy(), V.travel_time_upper_s.to_numpy()
    okv = up_v > 0
    sel_rows = []
    hm = cfg["models"]["historical_average"]
    for cand in hm["candidates"]:
        for mc in hm["min_count_candidates"]:
            for w in hm["window_candidates_days"]:
                pr, _ = M.ha_predict(V if w is None else V7, cand["chain"], mc)
                sel_rows.append({"model": "historical_average", "config": json.dumps({"variant": cand["name"], "min_count": mc, "window_days": w}),
                                 "val_mean_violation_all": metrics(pr, lo_v, up_v)["mean_violation_s"],
                                 "val_mean_violation_positive_upper": metrics(pr[okv], lo_v[okv], up_v[okv])["mean_violation_s"]})
    S = pd.DataFrame(sel_rows)
    S["rank_all"] = S.val_mean_violation_all.rank(method="first")
    S["rank_positive_upper"] = S.val_mean_violation_positive_upper.rank(method="first")
    S.to_csv(os.path.join(a.audit, "phase_2a_nonpositive_validation_selection_check.csv"), index=False)
    lgbv = pd.read_csv(os.path.join(a.results, "validation_results.csv"))
    lgbv = lgbv[lgbv.model.str.startswith("lightgbm")].sort_values("mean_violation_s")
    gaps = {k: float(np.diff(np.sort(g.mean_violation_s.to_numpy()))[0]) for k, g in lgbv.groupby("model")}
    trace["validation"] = {"rows": int(len(V)), "nonpositive_rows": int((~okv).sum()),
                           "ha_selected_rank_all": int(S.loc[S.config == json.dumps({"variant": "HA_segment_hour", "min_count": 3, "window_days": None}), "rank_all"].iloc[0]),
                           "ha_selected_rank_positive_upper": int(S.loc[S.config == json.dumps({"variant": "HA_segment_hour", "min_count": 3, "window_days": None}), "rank_positive_upper"].iloc[0]),
                           "lightgbm_gap_best_to_second_s": gaps,
                           "max_possible_shift_of_a_validation_mean_from_5_rows_if_each_missed_by_3600s": float(5 * 3600 / len(V))}
    del V, V7

    # ------------------------------------------------------------------ test metrics: three views
    cols = ["rid", "partition", "service_date", "seg", "route_code", "pattern_id", "travel_time_lower_s", "travel_time_upper_s"]
    R = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=cols, filters=[("partition", "in", ["test_in_period", "test_post_gap"])]).to_pandas()
    for c in ("partition", "service_date", "pattern_id"):
        R[c] = R[c].astype(str)
    Pd = pd.read_parquet(os.path.join(a.results, "artifacts", "test_predictions_all.parquet"))
    D = R.merge(Pd.drop(columns="partition"), on="rid", how="inner")
    assert len(D) == len(R) == len(Pd)
    lo, up = D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy()
    for m in ALL:
        D["viol_" + m] = C.violation(D[m].to_numpy(), lo, up)
    rows = []
    for P_ in ("test_in_period", "test_post_gap"):
        G = D[D.partition == P_]
        common = G[G.achar_nnkf.notna()]
        for es, X, models in (("full_test_set", G, CORE), ("common_subset_all_models", common, ALL)):
            for view, mask in (("all_records_as_originally_evaluated", np.ones(len(X), bool)), ("positive_upper_only", (X.travel_time_upper_s > 0).to_numpy()),
                               ("nonpositive_upper_only", (X.travel_time_upper_s <= 0).to_numpy())):
                Y = X[mask]
                for m in models:
                    mt = metrics(Y[m].to_numpy(), Y.travel_time_lower_s.to_numpy(), Y.travel_time_upper_s.to_numpy()) if len(Y) else {"n": 0}
                    rows.append({"test_set": P_, "evaluation_set": es, "view": view, "model": m, **mt})
    NS = pd.DataFrame(rows)
    NS.to_csv(os.path.join(a.audit, "phase_2a_nonpositive_target_sensitivity.csv"), index=False)
    # check: view 'all' equals the frozen comparison table
    CMP = pd.read_csv(os.path.join(a.results, "model_comparison.csv"))
    chk = NS[NS.view == "all_records_as_originally_evaluated"].merge(CMP, on=["test_set", "evaluation_set", "model"], suffixes=("", "_frozen"))
    trace["sensitivity_all_view_matches_frozen_table"] = bool(np.allclose(chk.mean_violation_s, chk.mean_violation_s_frozen) and np.allclose(chk.coverage, chk.coverage_frozen))
    json.dump(trace, open(os.path.join(a.audit, "phase_2a_nonpositive_summary.json"), "w"), indent=1, default=str)

    # ------------------------------------------------------------------ 2. bootstrap robustness
    br = []
    # (a) reproduce the frozen B=200 numbers with the original implementation as a check of what was reported
    import phase_2a_evaluate as E
    for P_ in ("test_in_period", "test_post_gap"):
        G = D[D.partition == P_]
        common = G[G.achar_nnkf.notna()]
        for es, X, models in (("full_test_set", G, CORE), ("common_subset_all_models", common, ALL)):
            orig = E.boot_diff(X, models, "historical_average", 200, cfg["seeds"]["bootstrap"])
            new, nroutes = route_bootstrap(X, models, a.B, cfg["seeds"]["bootstrap"])
            for m in models:
                fr = CMP[(CMP.test_set == P_) & (CMP.evaluation_set == es) & (CMP.model == m)].iloc[0]
                pt = metrics(X[m].to_numpy(), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy())
                ha = metrics(X.historical_average.to_numpy(), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy())
                br.append({"test_set": P_, "evaluation_set": es, "model": m, "n_rows": pt["n"], "n_routes": nroutes, "B": a.B,
                           "mean_violation_s": pt["mean_violation_s"], "coverage": pt["coverage"],
                           "diff_violation_vs_HA_s": pt["mean_violation_s"] - ha["mean_violation_s"], "diff_coverage_vs_HA": pt["coverage"] - ha["coverage"],
                           "mean_violation_ci95_lo": new[m]["mean_violation_ci"][0], "mean_violation_ci95_hi": new[m]["mean_violation_ci"][1],
                           "coverage_ci95_lo": new[m]["coverage_ci"][0], "coverage_ci95_hi": new[m]["coverage_ci"][1],
                           "diff_violation_ci95_lo": new[m]["diff_violation_vs_HA_ci"][0], "diff_violation_ci95_hi": new[m]["diff_violation_vs_HA_ci"][1],
                           "diff_coverage_ci95_lo": new[m]["diff_coverage_vs_HA_ci"][0], "diff_coverage_ci95_hi": new[m]["diff_coverage_vs_HA_ci"][1],
                           "share_resamples_violation_better_than_HA": new[m]["share_resamples_diff_violation_below_0"],
                           "B200_frozen_diff_ci_lo": fr.diff_vs_HA_mean_violation_ci95_lo, "B200_frozen_diff_ci_hi": fr.diff_vs_HA_mean_violation_ci95_hi,
                           "B200_recomputed_original_code_diff_ci_lo": orig[m][0], "B200_recomputed_original_code_diff_ci_hi": orig[m][1],
                           "B200_recomputation_matches_frozen": bool(np.isclose(orig[m][0], fr.diff_vs_HA_mean_violation_ci95_lo) and np.isclose(orig[m][1], fr.diff_vs_HA_mean_violation_ci95_hi))})
    BR = pd.DataFrame(br)
    BR.to_csv(os.path.join(a.audit, "phase_2a_bootstrap_robustness.csv"), index=False)

    # route dominance of the LightGBM - HA difference
    dom = []
    for P_ in ("test_in_period", "test_post_gap"):
        G = D[D.partition == P_]
        rs = G.groupby("route_code").agg(n=("rid", "size"), v_ha=("viol_historical_average", "sum"), v_lgb=("viol_lightgbm_interval", "sum")).sort_values("n", ascending=False)
        rs["gain"] = rs.v_ha - rs.v_lgb
        tot = rs.gain.sum()
        for k in (0, 1, 5, 10, 25, 50, 100, int(np.ceil(0.1 * len(rs)))):
            rest = rs.iloc[k:]
            dom.append({"test_set": P_, "excluded_top_routes_by_rows": k, "rows_left": int(rest.n.sum()), "share_rows_excluded": float(1 - rest.n.sum() / rs.n.sum()),
                        "share_of_total_violation_reduction_from_excluded": float(1 - rest.gain.sum() / tot) if tot else np.nan,
                        "lgb_minus_ha_mean_violation_s_remaining": float((rest.v_lgb.sum() - rest.v_ha.sum()) / rest.n.sum())})
        dom.append({"test_set": P_, "excluded_top_routes_by_rows": -1, "rows_left": int(rs.n.sum()), "share_rows_excluded": 0.0,
                    "share_of_total_violation_reduction_from_excluded": np.nan,
                    "lgb_minus_ha_mean_violation_s_remaining": float(np.nan),
                    "share_routes_where_lgb_better": float((rs.gain > 0).mean()), "share_routes_where_lgb_better_weighted_by_rows": float(rs.n[rs.gain > 0].sum() / rs.n.sum())})
    pd.DataFrame(dom).to_csv(os.path.join(a.audit, "phase_2a_route_dominance.csv"), index=False)

    # service-date sensitivity
    ds = []
    for P_ in ("test_in_period", "test_post_gap"):
        G = D[D.partition == P_]
        dates = sorted(G.service_date.unique())
        for d in dates:
            X = G[G.service_date == d]
            for m in CORE:
                mt = metrics(X[m].to_numpy(), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy())
                ds.append({"test_set": P_, "analysis": "single_date", "service_date": d, "model": m, **mt,
                           "diff_violation_vs_HA_s": mt["mean_violation_s"] - metrics(X.historical_average.to_numpy(), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy())["mean_violation_s"]})
            if len(dates) > 1:
                X = G[G.service_date != d]
                for m in CORE:
                    mt = metrics(X[m].to_numpy(), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy())
                    ds.append({"test_set": P_, "analysis": "leave_one_date_out", "service_date": d, "model": m, **mt,
                               "diff_violation_vs_HA_s": mt["mean_violation_s"] - metrics(X.historical_average.to_numpy(), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy())["mean_violation_s"]})
    pd.DataFrame(ds).to_csv(os.path.join(a.audit, "phase_2a_service_date_sensitivity.csv"), index=False)

    after = {f: sha(os.path.join(a.results, "artifacts", f)) for f in frozen}
    json.dump({"frozen_prediction_hashes_before": frozen, "after": after, "unchanged": frozen == after}, open(os.path.join(a.audit, "phase_2a_audit_frozen_check.json"), "w"), indent=1)
    print(json.dumps(trace, indent=1, default=str))
    print(BR[["test_set", "evaluation_set", "model", "diff_violation_ci95_lo", "diff_violation_ci95_hi", "diff_coverage_ci95_lo", "diff_coverage_ci95_hi", "B200_recomputation_matches_frozen"]].round(4).to_string())


if __name__ == "__main__":
    main()
