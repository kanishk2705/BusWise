"""Phase 2A audit: LightGBM route feature. Read-only on frozen models and predictions; the representation diagnostic
uses training and validation data only (no test scoring).

1. Code path: route_code = route_id dictionary code (sorted IDs of the whole table); passed as categorical_feature.
2. Frozen models: categorical split count, category list, rows whose route is outside that list (validation/test).
3. Validation-only diagnostic: same 1M-row training sample, interval objective, 300 rounds, three route
   representations: categorical (as frozen), numeric/ordinal (bug simulation), no route feature."""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
import phase_2a_common as C  # noqa: E402
import phase_2a_models as M  # noqa: E402


def model_categories(path):
    s = open(path).read()
    names = re.search(r"^feature_names=(.*)$", s, re.M).group(1).split(" ")
    i = names.index("route_code")
    info = re.search(r"^feature_infos=(.*)$", s, re.M).group(1).split(" ")[i]
    cats = set(int(x) for x in info.split(":"))
    dt = re.findall(r"^decision_type=(.*)$", s, re.M)
    sf = re.findall(r"^split_feature=(.*)$", s, re.M)
    n = c = 0
    for d, f in zip(dt, sf):
        for dd, ff in zip(d.split(), f.split()):
            if int(ff) == i:
                n += 1
                c += int(dd) & 1
    return cats, n, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", required=True, help="npz from the determinism probe (training sample + validation)")
    ap.add_argument("--audit", required=True)
    a = ap.parse_args()
    out = {}
    cfg = C.load_cfg()
    R = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=["rid", "partition", "route_id", "route_code", "run", "service_date", "travel_time_lower_s", "travel_time_upper_s"]).to_pandas()
    for c in ("partition", "route_id", "service_date"):
        R[c] = R[c].astype(str)
    # mapping consistency: one code per route ID across every partition, and codes = rank of the sorted ID
    m = R.groupby("route_id").route_code.nunique()
    srt = sorted(R.route_id.unique())
    out["mapping"] = {"route_ids": len(srt), "one_code_per_route_id": bool((m == 1).all()),
                      "code_equals_rank_of_sorted_id": bool((R.drop_duplicates("route_id").set_index("route_id").route_code.reindex(srt).to_numpy() == np.arange(len(srt))).all()),
                      "mapping_built_from": "the dictionary of route IDs in all Phase 1.3C rows (all partitions); IDs only, no labels",
                      "routes_only_in_test_partitions": int(len(set(R[R.partition.str.startswith("test")].route_id) - set(R[~R.partition.str.startswith("test")].route_id))),
                      "routes_only_in_validation": int(len(set(R[R.partition == "validation"].route_id) - set(R[R.partition == "train"].route_id)))}
    # final-refit sample (what the frozen model saw)
    tv = R[R.partition.isin(["train", "validation"]) & (R.service_date > cfg["split"]["train"][0])]
    keep = (pd.util.hash_pandas_object(tv.run, index=False).to_numpy() % 1000) < 500
    seen_refit = set(tv.route_code[keep])
    for f in ("lightgbm_interval", "lightgbm_midpoint_l1"):
        cats, n, c = model_categories(os.path.join(a.results, "artifacts", f + ".txt"))
        out[f] = {"route_split_count": n, "categorical_route_splits": c, "categories_in_model": len(cats),
                  "routes_in_refit_sample": len(seen_refit), "model_categories_subset_of_refit_routes": cats <= seen_refit}
        out[f + "_categories"] = cats
    cats = out.pop("lightgbm_interval_categories")
    out.pop("lightgbm_midpoint_l1_categories")
    # rows whose route is outside the model's category list: frozen test predictions only (no re-scoring)
    P = pd.read_parquet(os.path.join(a.results, "artifacts", "test_predictions_all.parquet"), columns=["rid", "historical_average", "lightgbm_interval", "lightgbm_midpoint_l1"])
    D = R[R.partition.str.startswith("test")].merge(P, on="rid")
    D["route_in_model"] = D.route_code.isin(cats)
    D["route_in_refit"] = D.route_code.isin(seen_refit)
    rows = []
    for (pt, inm, inr), g in D.groupby(["partition", "route_in_model", "route_in_refit"]):
        for mdl in ("historical_average", "lightgbm_interval", "lightgbm_midpoint_l1"):
            v = C.violation(g[mdl].to_numpy(), g.travel_time_lower_s.to_numpy(), g.travel_time_upper_s.to_numpy())
            rows.append({"test_set": pt, "route_in_model_category_list": inm, "route_in_refit_sample": inr, "model": mdl, "n_rows": len(g), "n_routes": g.route_id.nunique(),
                         "coverage": float((v == 0).mean()), "mean_violation_s": float(v.mean())})
    pd.DataFrame(rows).to_csv(os.path.join(a.audit, "phase_2a_route_coverage_frozen_test.csv"), index=False)

    # validation-only representation diagnostic
    import lightgbm as lgb
    d = np.load(a.data)
    feats = list(d["features"])
    lo_log = np.where(d["lo_tr"] > 0, np.log(np.maximum(d["lo_tr"], 1e-9)), -np.inf)
    gh = M.aft_objective(lo_log, np.log(np.maximum(d["up_tr"], 1.0)), 0.25)
    fx = dict(cfg["models"]["lightgbm"]["fixed"])
    fx.pop("max_rounds"); fx.pop("early_stopping_rounds")
    base = {**fx, "num_leaves": 63, "verbose": -1, "metric": "None", "force_col_wise": True}
    va_cats = pd.Series(d["Xva"][:, feats.index("route_code")]).astype(int)
    tr_routes = set(pd.Series(d["Xtr"][:, feats.index("route_code")]).astype(int))
    unseen = ~va_cats.isin(tr_routes).to_numpy()
    diag = []
    for rep, fl, catf in (("categorical (as frozen)", feats, ["route_code"]), ("numeric ordinal code", feats, []), ("no route feature", [f for f in feats if f != "route_code"], [])):
        ix = [feats.index(f) for f in fl]
        Xtr = pd.DataFrame(d["Xtr"][:, ix], columns=fl)
        Xva = pd.DataFrame(d["Xva"][:, ix], columns=fl)
        p = {**base, "objective": lambda preds, data: gh(preds)[:2]}
        ds = lgb.Dataset(Xtr, label=np.zeros(len(Xtr)), init_score=np.log(d["init_tr"]), categorical_feature=catf if catf else "auto")
        b = lgb.train(p, ds, num_boost_round=300)
        for it in (100, 200, 300):
            pr = np.maximum(np.exp(np.log(d["init_va"]) + b.predict(Xva, raw_score=True, num_iteration=it)), 1.0)
            v = C.violation(pr, d["lo_va"], d["up_va"])
            diag.append({"representation": rep, "rounds": it, "val_rows": len(v), "val_coverage": float((v == 0).mean()), "val_mean_violation_s": float(v.mean()),
                         "val_mean_violation_rows_route_unseen_in_sample_s": float(v[unseen].mean()) if unseen.any() else None,
                         "val_rows_route_unseen_in_sample": int(unseen.sum())})
        imp = pd.Series(b.feature_importance("gain"), index=fl)
        diag[-1]["route_gain_share"] = float(imp.get("route_code", 0) / imp.sum())
        print(diag[-1], flush=True)
    pd.DataFrame(diag).to_csv(os.path.join(a.audit, "phase_2a_route_representation_validation.csv"), index=False)
    json.dump(out, open(os.path.join(a.audit, "phase_2a_route_audit.json"), "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
