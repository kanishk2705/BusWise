"""Phase 2A evaluation: the same test rows for every model, interval metrics first, breakdowns, dominance, charts.

Reads the frozen test predictions (core models and Achar NNKF) and the Phase 1.3C labels; never refits anything."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_2a_common as C  # noqa: E402
import phase_2a_models as M  # noqa: E402

MODELS = ["historical_average", "kalman", "achar_nnkf", "achar_nnkf_constrained", "lightgbm_interval", "lightgbm_midpoint_l1"]
ROLE = {"historical_average": "primary", "kalman": "primary", "achar_nnkf": "primary: faithful paper method (point-trained, paper requires point times)",
        "achar_nnkf_constrained": "adaptation (v2a.2): NNKF with state projected to the training range",
        "lightgbm_interval": "primary (interval-censored objective)", "lightgbm_midpoint_l1": "SECONDARY (midpoint-trained approximation)",
        "historical_average_paper": "reference (paper HA: same weekday, +/-30 min)"}


def paper_ha(Q, H, fallback):
    """Achar et al. HA: same weekday, trips within +/-30 min, interval median of the pooled bounds; else fallback."""
    out = fallback.copy()
    Hg = {k: g.sort_values("min_of_day") for k, g in H.groupby(["seg", "cutoff_weekday"])}
    for i, (sg, wd, mn) in enumerate(zip(Q.seg.to_numpy(), Q.cutoff_weekday.to_numpy(), Q.min_of_day.to_numpy())):
        g = Hg.get((sg, wd))
        if g is None:
            continue
        mm = g.min_of_day.to_numpy()
        a, b = np.searchsorted(mm, mn - 30, "left"), np.searchsorted(mm, mn + 30, "right")
        if b > a:
            v = np.concatenate([g.travel_time_lower_s.to_numpy()[a:b], g.travel_time_upper_s.to_numpy()[a:b]])
            out[i] = max(float(np.median(v)), 1.0)
    return out


def boot_diff(df, models, ref, B, seed):
    """Paired cluster bootstrap over routes: CI of mean violation (model - ref)."""
    rng = np.random.default_rng(seed)
    routes = df.route_code.to_numpy()
    ur, inv = np.unique(routes, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(ur)).astype(float)
    idx = rng.integers(0, len(ur), size=(B, len(ur)))
    nb = cnt[idx].sum(1)
    out = {}
    vref = np.bincount(inv, weights=df["viol_" + ref].to_numpy(), minlength=len(ur))
    for m in models:
        vm = np.bincount(inv, weights=df["viol_" + m].to_numpy(), minlength=len(ur))
        d = (vm - vref)[idx].sum(1) / nb
        mb = vm[idx].sum(1) / nb
        out[m] = (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.quantile(mb, 0.025)), float(np.quantile(mb, 0.975)))
    return out


def summarise(df, models, keys):
    rows = []
    for k, g in (df.groupby(keys, observed=True) if keys else [((), df)]):
        for m in models:
            ok = g[m].notna().to_numpy()
            if not ok.any():
                continue
            mt = C.interval_metrics(g[m].to_numpy()[ok], g.travel_time_lower_s.to_numpy()[ok], g.travel_time_upper_s.to_numpy()[ok])
            r = dict(zip(keys, k if isinstance(k, tuple) else (k,))) if keys else {}
            r.update({"model": m, **mt, "denominator_rows_in_stratum": int(len(g))})
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = C.load_cfg()
    import pyarrow.parquet as pq
    cols = ["rid", "partition", "service_date", "seg", "route_code", "route_id", "pattern_id", "cutoff_hour_ist", "cutoff_weekday", "min_of_day",
            "travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "quality_tier", "run_class", "route_confidence", "run", "vehicle_id"]
    R = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=cols).to_pandas()
    for c in ("partition", "service_date", "route_id", "pattern_id", "quality_tier", "run_class", "route_confidence", "vehicle_id"):
        R[c] = R[c].astype(str)
    out = a.out
    os.makedirs(os.path.join(out, "charts"), exist_ok=True)

    # ------------------------------------------------ dataset split summary (all partitions, before any model)
    seen_train = set(R.loc[R.partition == "train", "seg"]); seen_tv = set(R.loc[R.partition.isin(["train", "validation"]), "seg"])
    veh_tv = set(R.loc[R.partition.isin(["train", "validation"]), "vehicle_id"])
    runs = {p: set(g.run) for p, g in R.groupby("partition")}
    ss = []
    for p in ["train", "validation", "test_in_period", "test_post_gap"]:
        g = R[R.partition == p]
        segs = set(g.seg)
        ref = seen_train if p == "validation" else seen_tv
        ss.append({"partition": p, "first_date": g.service_date.min(), "last_date": g.service_date.max(), "n_service_dates": g.service_date.nunique(),
                   "rows": len(g), "rows_positive_tier": int((g.quality_tier == "passage_interval").sum()),
                   "rows_overlapping_tier": int((g.quality_tier != "passage_interval").sum()), "runs": g.run.nunique(), "vehicles": g.vehicle_id.nunique(),
                   "routes": g.route_id.nunique(), "segments": len(segs),
                   "segments_seen_in_history": (len(segs & ref) if p != "train" else np.nan),
                   "rows_on_segments_unseen_in_history": (int((~g.seg.isin(ref)).sum()) if p != "train" else np.nan),
                   "vehicles_seen_in_train_val": (g.vehicle_id.isin(veh_tv).mean() if p.startswith("test") else np.nan),
                   "runs_shared_with_other_partitions": sum(len(runs[p] & runs[o]) for o in runs if o != p)})
    pd.DataFrame(ss).to_csv(os.path.join(out, "dataset_split_summary.csv"), index=False)

    # ------------------------------------------------ predictions
    P = pd.read_parquet(os.path.join(out, "artifacts", "test_predictions_core.parquet"))
    A = pd.read_parquet(os.path.join(out, "artifacts", "achar_test_predictions.parquet"))
    D = R[R.partition.isin(["test_in_period", "test_post_gap"])].merge(P.drop(columns="partition"), on="rid", how="left")
    D = D.merge(A[["rid", "achar_nnkf", "achar_nnkf_constrained", "achar_K", "achar_reason"]], on="rid", how="left")
    assert D[["historical_average", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]].notna().all().all(), "missing core predictions"
    # paper HA on the Achar patterns, from train + validation history only
    sel = json.load(open(os.path.join(out, "achar_selection.json")))
    Hh = R[R.partition.isin(["train", "validation"]) & R.pattern_id.isin(sel["patterns"])]
    on = D.pattern_id.isin(sel["patterns"]).to_numpy()
    D["historical_average_paper"] = np.nan
    D.loc[on, "historical_average_paper"] = paper_ha(D[on], Hh, D.loc[on, "historical_average"].to_numpy())
    allm = MODELS + ["historical_average_paper"]
    for m in allm:
        D["viol_" + m] = C.violation(D[m].to_numpy(), D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy())
    # strata
    freq = R[R.partition.isin(["train", "validation"])].groupby("seg").size()
    D["seg_history_rows"] = D.seg.map(freq).fillna(0)
    D["segment_frequency"] = pd.cut(D.seg_history_rows, [-1, 0, 19, 99, 499, np.inf], labels=["0 (unseen)", "1-19", "20-99", "100-499", ">=500"]).astype(str)
    D["interval_width_bin"] = pd.cut(D.interval_width_s, [0, 60, 90, 120, 180, np.inf], right=False, labels=["<60", "60-90", "90-120", "120-180", ">=180"]).astype(str)
    D["eval_set"] = "full"

    # ------------------------------------------------ comparison: full set and the common (Achar-applicable) subset
    comp = []
    B, seed = 200, cfg["seeds"]["bootstrap"]
    for P_ in ["test_in_period", "test_post_gap"]:
        G = D[D.partition == P_]
        common = G[G.achar_nnkf.notna()]
        for name, S, models in (("full_test_set", G, ["historical_average", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]),
                                ("achar_patterns_all_rows", G[G.pattern_id.isin(sel["patterns"])], ["historical_average", "historical_average_paper", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]),
                                ("common_subset_all_models", common, allm)):
            if len(S) == 0:
                continue
            ci = boot_diff(S, models, "historical_average", B, seed)
            for m in models:
                mt = C.interval_metrics(S[m], S.travel_time_lower_s, S.travel_time_upper_s)
                comp.append({"test_set": P_, "evaluation_set": name, "model": m, "role": ROLE[m], **mt,
                             "mean_violation_ci95_lo": ci[m][2], "mean_violation_ci95_hi": ci[m][3],
                             "diff_vs_HA_mean_violation_ci95_lo": ci[m][0], "diff_vs_HA_mean_violation_ci95_hi": ci[m][1],
                             "segment_macro_mean_violation_s": float(S.groupby("seg")["viol_" + m].mean().mean())})
    CMP = pd.DataFrame(comp)
    CMP.to_csv(os.path.join(out, "model_comparison.csv"), index=False)

    core = ["historical_average", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]
    for P_ in ["test_in_period", "test_post_gap"]:
        pass
    by = []
    for keys, fname in ((["partition", "route_confidence"], "performance_by_route_confidence.csv"),
                        (["partition", "cutoff_hour_ist"], "performance_by_time_of_day.csv"),
                        (["partition", "segment_frequency"], "performance_by_segment_frequency.csv")):
        S = summarise(D, core, keys)
        S2 = summarise(D[D.achar_nnkf.notna()], allm, keys)
        S2["evaluation_set"] = "common_subset_all_models"
        S["evaluation_set"] = "full_test_set"
        pd.concat([S, S2]).to_csv(os.path.join(out, fname), index=False)
    oth = []
    for k in ("run_class", "interval_width_bin", "quality_tier"):
        S = summarise(D, core, ["partition", k]).rename(columns={k: "stratum_value"})
        S.insert(1, "stratum", k)
        oth.append(S)
    pd.concat(oth).to_csv(os.path.join(out, "performance_by_run_class_width_tier.csv"), index=False)

    # ------------------------------------------------ dominance
    dom = []
    for P_ in ["test_in_period", "test_post_gap"]:
        G = D[D.partition == P_]
        rc = G.route_code.value_counts()
        top_r = rc.index[: max(1, int(np.ceil(0.1 * len(rc))))]
        sc = G.seg.value_counts()
        top_s = sc.index[: max(1, int(np.ceil(0.1 * len(sc))))]
        base = {"test_set": P_, "routes": len(rc), "segments": len(sc), "share_rows_top10pct_routes": float(G.route_code.isin(top_r).mean()),
                "share_rows_top10pct_segments": float(G.seg.isin(top_s).mean())}
        for m in core:
            v = G["viol_" + m]
            dom.append({**base, "model": m, "micro_mean_violation_s": float(v.mean()),
                        "segment_macro_mean_violation_s": float(G.groupby("seg")["viol_" + m].mean().mean()),
                        "route_macro_mean_violation_s": float(G.groupby("route_code")["viol_" + m].mean().mean()),
                        "mean_violation_without_top10pct_routes_s": float(v[~G.route_code.isin(top_r)].mean()),
                        "mean_violation_top10pct_routes_only_s": float(v[G.route_code.isin(top_r)].mean()),
                        "coverage_without_top10pct_routes": float((v[~G.route_code.isin(top_r)] == 0).mean())})
    pd.DataFrame(dom).to_csv(os.path.join(out, "dominance_analysis.csv"), index=False)
    D[["rid", "partition"] + allm + ["achar_K", "achar_reason", "ha_level"]].to_parquet(os.path.join(out, "artifacts", "test_predictions_all.parquet"), index=False)
    json.dump({"rows_scored": int(len(D)), "achar_applicable_rows": int(D.achar_nnkf.notna().sum()),
               "achar_reasons": D.loc[D.pattern_id.isin(sel["patterns"]), "achar_reason"].value_counts(dropna=False).to_dict()},
              open(os.path.join(out, "evaluation_counts.json"), "w"), indent=1, default=str)
    print(CMP[["test_set", "evaluation_set", "model", "n", "coverage", "mean_violation_s", "median_violation_s", "mae_vs_midpoint_s"]].to_string())


if __name__ == "__main__":
    main()
