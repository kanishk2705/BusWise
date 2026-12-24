"""Phase 2B: deterministic, memory-lean LightGBM (interval-censored) training on Phase 2A's past-only features.

Stages
  fit     : one experiment (fit dates, validation dates, history cap, route variant, exclusion policy, fraction);
            early stopping on validation mean violation; writes model, validation predictions, metrics, breakdowns.
  refit   : final model on given fit dates for a fixed number of rounds (no validation set).
  predict : apply a saved model + route dictionary to rows of given partitions (history capped).

Nothing here reads Phase 2A test predictions, and the fit stage never loads test partitions."""
import argparse
import gc
import hashlib
import json
import logging
import os
import resource
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
import phase_2a_common as C  # noqa: E402
import phase_2a_models as M  # noqa: E402

BASE_FEATURES = [f for f in M.FEATURES if f != "route_code"]
META = ["rid", "seg", "route_id", "service_date", "cutoff_hour_ist", "route_confidence", "run_class", "quality_tier", "interval_width_s"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:8.1f}s] rss_peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f}GB", *a, flush=True)


def load_cfg():
    return json.load(open(os.path.join(HERE, "phase_2b_config.json")))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dates(a, b):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(a, b)]


def build_rows(work, day_list, cap, fraction=1.0, need_meta=False, route_ref=False):
    """Feature matrix for the given service dates, built date by date (memory-lean). History for a row on date d
    comes from tables of dates < min(d, cap) (Phase 2A attach_hist)."""
    X, lo, up, ha, rid, rte, rc, meta = [], [], [], [], [], [], [], []
    cols = M.ROW_COLS + ["route_id"] + ([c for c in META if c not in M.ROW_COLS + ["route_id"]] if need_meta else [])
    for d in day_list:
        t = pq.read_table(os.path.join(work, "rows.parquet"), columns=cols, filters=[("service_date", "==", d)])
        if t.num_rows == 0:
            continue
        R = t.to_pandas()
        for c in ("service_date", "partition", "route_id"):
            R[c] = R[c].astype(str)
        R = R.sort_values("rid").reset_index(drop=True)
        if fraction < 1.0:
            keep = (pd.util.hash_pandas_object(R.run, index=False).to_numpy() % 1000) < int(round(fraction * 1000))
            R = R[keep].reset_index(drop=True)
        R = M.attach_hist(R, work, cap)
        R["ha_init"] = M.ha_init(R)
        X.append(R[BASE_FEATURES].to_numpy(np.float32))
        lo.append(R.travel_time_lower_s.to_numpy())
        up.append(R.travel_time_upper_s.to_numpy())
        ha.append(R.ha_init.to_numpy())
        rid.append(R.rid.to_numpy())
        rte.append(R.route_id.to_numpy(dtype=object))
        if route_ref:
            rc.append(R.route_code.to_numpy(np.float32))
        if need_meta:
            m = R[[c for c in META if c in R.columns]].copy()
            for c in ("route_confidence", "run_class", "quality_tier"):
                if c in m:
                    m[c] = m[c].astype(str)
            meta.append(m)
        del R, t
        gc.collect()
    rid_all = np.concatenate(rid)
    order = np.argsort(rid_all, kind="stable")      # global rid order, as Phase 2A's load_rows (row order affects bagging)
    out = {"X": np.vstack(X)[order], "lo": np.concatenate(lo)[order], "up": np.concatenate(up)[order], "ha": np.concatenate(ha)[order],
           "rid": rid_all[order], "route_id": np.concatenate(rte)[order]}
    if route_ref:
        out["route_code_2a"] = np.concatenate(rc)[order]
    if need_meta:
        m = pd.concat(meta, ignore_index=True).iloc[order].reset_index(drop=True)
        m["travel_time_lower_s"] = out["lo"]
        m["travel_time_upper_s"] = out["up"]
        out["meta"] = m
    return out


def route_dictionary(route_ids, variant, cfg):
    """Training-only dictionary. Returns mapping route_id -> code and the reserved codes."""
    vc = pd.Series(route_ids).value_counts()
    ids = sorted(vc.index)
    if variant == "categorical_train_dict":
        mp = {r: i for i, r in enumerate(ids)}
        return {"map": mp, "unseen_code": len(ids), "rare_code": None, "n_routes": len(ids)}
    if variant == "grouped_regularised":
        thr = 1000
        keep = [r for r in ids if vc[r] >= thr]
        mp = {r: i for i, r in enumerate(keep)}
        rare = len(keep)
        for r in ids:
            if r not in mp:
                mp[r] = rare
        return {"map": mp, "unseen_code": rare + 1, "rare_code": rare, "n_routes": len(ids), "n_own_code": len(keep), "rare_threshold_rows": thr}
    raise ValueError(variant)


def route_feature(route_ids, rd):
    return np.array([rd["map"].get(r, rd["unseen_code"]) for r in route_ids], dtype=np.float32)


def matrix(D, variant, rd):
    if variant == "none":
        return D["X"], list(BASE_FEATURES), []
    if variant == "phase_2a_reference":
        return np.hstack([D["X"], D["route_code_2a"][:, None]]), BASE_FEATURES + ["route_code"], ["route_code"]
    return np.hstack([D["X"], route_feature(D["route_id"], rd)[:, None]]), BASE_FEATURES + ["route_feature"], ["route_feature"]


class ModeLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, rec):
        self.lines.append(rec.getMessage())


def lgb_params(cfg, variant):
    import lightgbm as lgb
    assert lgb.__version__ == cfg["lightgbm"]["version_required"], f"LightGBM {lgb.__version__} != pinned {cfg['lightgbm']['version_required']}"
    p = {**cfg["lightgbm"]["fixed"], "metric": "None"}
    if variant == "grouped_regularised":
        p.update({"min_data_per_group": 500, "cat_smooth": 50, "max_cat_threshold": 16})
    return p


def objective(lo, up, sigma=0.25):
    """Phase 2A AFT objective. When the exclusion policy is on, upper <= 0 rows were removed before this call, so the
    1 s floor never binds; when off (E0), it reproduces Phase 2A's floored treatment."""
    lo_log = np.where(lo > 0, np.log(np.maximum(lo, 1e-9)), -np.inf)
    up_log = np.log(np.maximum(up, 1.0))
    gh = M.aft_objective(lo_log, up_log, sigma)
    return lambda preds, data: gh(preds)[:2]


def strata(meta, pred, seg_hist_rows, train_routes):
    lo = meta.travel_time_lower_s.to_numpy()
    up = meta.travel_time_upper_s.to_numpy()
    v = C.violation(pred, lo, up)
    m = meta.assign(viol=v, cov=(v == 0).astype(float))
    m["segment_frequency"] = pd.cut(m.seg.map(seg_hist_rows).fillna(0), [-1, 0, 19, 99, 499, np.inf], labels=["0 (unseen)", "1-19", "20-99", "100-499", ">=500"]).astype(str)
    m["route_seen_in_fit"] = np.where(m.route_id.isin(train_routes), "seen", "unseen")
    m["interval_width_bin"] = pd.cut(m.interval_width_s, [0, 60, 90, 120, 180, np.inf], right=False, labels=["<60", "60-90", "90-120", "120-180", ">=180"]).astype(str)
    rows = []
    for k in ("segment_frequency", "cutoff_hour_ist", "route_confidence", "route_seen_in_fit", "run_class", "interval_width_bin", "quality_tier"):
        for val, g in m.groupby(k):
            rows.append({"stratum": k, "value": str(val), "n": len(g), "coverage": g["cov"].mean(), "mean_violation_s": g.viol.mean()})
    return pd.DataFrame(rows)


def fit(a, cfg):
    import lightgbm as lgb
    ml = ModeLog()
    lg = logging.getLogger("lgb2b")
    lg.setLevel(logging.INFO)
    lg.addHandler(ml)
    lgb.register_logger(lg)
    os.makedirs(a.out, exist_ok=True)
    fit_days = [d for d in dates(*a.fit) if d > "2026-11-14"]
    val_days = dates(*a.validate)
    variant = a.route
    Tr = build_rows(a.work, fit_days, a.cap, a.fraction, route_ref=(variant == "phase_2a_reference"))
    log("fit rows built", len(Tr["lo"]))
    excl = Tr["up"] <= 0
    n_excl = int(excl.sum())
    if a.exclude_nonpositive:
        for k in ("X", "lo", "up", "ha", "rid", "route_id") + (("route_code_2a",) if "route_code_2a" in Tr else ()):
            Tr[k] = Tr[k][~excl]
    rd = route_dictionary(Tr["route_id"], variant, cfg) if variant in ("categorical_train_dict", "grouped_regularised") else None
    Xtr, names, cats = matrix(Tr, variant, rd)
    p = lgb_params(cfg, variant)
    p["objective"] = objective(Tr["lo"], Tr["up"])
    dtr = lgb.Dataset(Xtr, label=np.zeros(len(Xtr)), init_score=np.log(Tr["ha"]), feature_name=names, categorical_feature=cats or "auto", free_raw_data=True)
    dtr.construct()
    n_fit = len(Tr["lo"])
    train_routes = set(Tr["route_id"])
    del Xtr
    gc.collect()
    log("train dataset constructed", n_fit, "excluded nonpositive in fit dates", n_excl, "excluded from likelihood", n_excl if a.exclude_nonpositive else 0)
    Va = build_rows(a.work, val_days, a.cap, 1.0, need_meta=True, route_ref=(variant == "phase_2a_reference"))
    Xva, _, _ = matrix(Va, variant, rd)
    dva = lgb.Dataset(Xva, label=np.zeros(len(Xva)), init_score=np.log(Va["ha"]), feature_name=names, categorical_feature=cats or "auto", reference=dtr)
    lo_va, up_va = Va["lo"], Va["up"]
    log("validation rows", len(lo_va))

    def feval(preds, data):
        return "mean_violation", float(C.violation(np.maximum(np.exp(preds), 1.0), lo_va, up_va).mean()), False

    curve = {}
    bst = lgb.train(p, dtr, num_boost_round=a.max_rounds or cfg["lightgbm"]["max_rounds"], valid_sets=[dva], valid_names=["val"], feval=feval,
                    callbacks=[lgb.early_stopping(cfg["lightgbm"]["early_stopping_rounds"], verbose=False), lgb.record_evaluation(curve)])
    it = bst.best_iteration
    pred = np.maximum(np.exp(np.log(Va["ha"]) + bst.predict(Xva, raw_score=True, num_iteration=it)), 1.0)
    mt = C.interval_metrics(pred, lo_va, up_va)
    pos = up_va > 0
    mt_pos = C.interval_metrics(pred[pos], lo_va[pos], up_va[pos])
    mf = os.path.join(a.out, "model.txt")
    bst.save_model(mf, num_iteration=it)
    pd.DataFrame({"rid": Va["rid"], "pred": pred}).to_parquet(os.path.join(a.out, "validation_predictions.parquet"), index=False)
    # history rows per segment from the fit dates (for the frequency stratum)
    segh = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=["seg", "service_date"], filters=[("service_date", "in", fit_days)]).to_pandas().groupby("seg").size()
    S = strata(Va["meta"], pred, segh, train_routes)
    S.to_csv(os.path.join(a.out, "validation_breakdowns.csv"), index=False)
    imp = pd.DataFrame({"feature": bst.feature_name(), "gain": bst.feature_importance("gain", iteration=it)})
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.to_csv(os.path.join(a.out, "feature_importance.csv"), index=False)
    res = {"experiment": a.name, "route": variant, "exclude_nonpositive": a.exclude_nonpositive, "fraction": a.fraction, "fit_dates": [fit_days[0], fit_days[-1]],
           "validate_dates": [val_days[0], val_days[-1]], "history_cap": a.cap, "fit_rows": n_fit, "max_rounds": a.max_rounds or cfg["lightgbm"]["max_rounds"], "nonpositive_rows_in_fit_dates_sample": n_excl,
           "validation_rows": int(len(lo_va)), "best_iteration": int(it), "rounds_run": len(curve["val"]["mean_violation"]),
           "val_mean_violation_s": mt["mean_violation_s"], "val_coverage": mt["coverage"], "val_median_violation_s": mt["median_violation_s"],
           "val_mean_violation_outside_s": mt["mean_violation_outside_s"], "val_mae_vs_midpoint_s": mt["mae_vs_midpoint_s"],
           "val_mean_violation_positive_upper_s": mt_pos["mean_violation_s"], "val_coverage_positive_upper": mt_pos["coverage"],
           "route_gain_share": float(imp.gain_share[imp.feature.isin(["route_code", "route_feature"])].sum()),
           "route_dictionary": {k: v for k, v in (rd or {}).items() if k != "map"}, "model_sha256": sha_file(mf),
           "prediction_sha256": hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest(),
           "lightgbm_mode_log": [l for l in ml.lines if "wise" in l or "multi-threading" in l][:5], "lgb_params": {k: v for k, v in p.items() if k != "objective"},
           "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "seconds": round(time.time() - T0, 1),
           "validation_curve": curve["val"]["mean_violation"]}
    if rd:
        json.dump({"map": rd["map"], "unseen_code": rd["unseen_code"], "rare_code": rd["rare_code"]}, open(os.path.join(a.out, "route_dictionary.json"), "w"))
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    log("done", {k: res[k] for k in ("experiment", "best_iteration", "val_mean_violation_s", "val_coverage", "route_gain_share")})


def refit(a, cfg):
    import lightgbm as lgb
    ml = ModeLog()
    lg = logging.getLogger("lgb2b")
    lg.setLevel(logging.INFO)
    lg.addHandler(ml)
    lgb.register_logger(lg)
    os.makedirs(a.out, exist_ok=True)
    fit_days = [d for d in dates(*a.fit) if d > "2026-11-14"]
    Tr = build_rows(a.work, fit_days, a.cap, a.fraction)
    excl = Tr["up"] <= 0
    n_excl = int(excl.sum())
    if a.exclude_nonpositive:
        for k in ("X", "lo", "up", "ha", "rid", "route_id"):
            Tr[k] = Tr[k][~excl]
    variant = a.route
    rd = route_dictionary(Tr["route_id"], variant, cfg) if variant in ("categorical_train_dict", "grouped_regularised") else None
    Xtr, names, cats = matrix(Tr, variant, rd)
    p = lgb_params(cfg, variant)
    p["objective"] = objective(Tr["lo"], Tr["up"])
    dtr = lgb.Dataset(Xtr, label=np.zeros(len(Xtr)), init_score=np.log(Tr["ha"]), feature_name=names, categorical_feature=cats or "auto", free_raw_data=True)
    bst = lgb.train(p, dtr, num_boost_round=a.rounds)
    mf = os.path.join(a.out, "model.txt")
    bst.save_model(mf)
    if rd:
        json.dump({"map": rd["map"], "unseen_code": rd["unseen_code"], "rare_code": rd["rare_code"]}, open(os.path.join(a.out, "route_dictionary.json"), "w"), sort_keys=True)
    imp = pd.DataFrame({"feature": bst.feature_name(), "gain": bst.feature_importance("gain")})
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.to_csv(os.path.join(a.out, "feature_importance.csv"), index=False)
    res = {"fit_dates": [fit_days[0], fit_days[-1]], "fit_rows": int(len(Tr["lo"])), "nonpositive_rows_in_fit_dates_sample": n_excl, "rounds": a.rounds,
           "route": variant, "fraction": a.fraction, "exclude_nonpositive": a.exclude_nonpositive, "model_sha256": sha_file(mf),
           "lightgbm_mode_log": [l for l in ml.lines if "wise" in l or "multi-threading" in l][:5], "lgb_params": {k: v for k, v in p.items() if k != "objective"},
           "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "seconds": round(time.time() - T0, 1)}
    json.dump(res, open(os.path.join(a.out, "refit.json"), "w"), indent=1)
    log("refit done", res["model_sha256"][:12], res["fit_rows"])


def predict(a, cfg):
    import lightgbm as lgb
    bst = lgb.Booster(model_file=a.model)
    variant = a.route
    rd = None
    if variant in ("categorical_train_dict", "grouped_regularised"):
        rd = json.load(open(a.route_dict))
    out = []
    for P in a.partitions.split(","):
        days = sorted(pq.read_table(os.path.join(a.work, "rows.parquet"), columns=["service_date"], filters=[("partition", "==", P)]).column(0).to_pandas().astype(str).unique())
        D = build_rows(a.work, days, a.cap, 1.0)
        X, _, _ = matrix(D, variant, rd)
        pred = np.maximum(np.exp(np.log(D["ha"]) + bst.predict(X, raw_score=True)), 1.0)
        unseen = ~pd.Series(D["route_id"]).isin(set(rd["map"])).to_numpy() if rd else np.zeros(len(pred), bool)
        out.append(pd.DataFrame({"rid": D["rid"], "partition": P, "pred": pred, "route_unseen_in_fit": unseen}))
    O = pd.concat(out, ignore_index=True)
    O.to_parquet(a.pred_out, index=False)
    print(json.dumps({"rows": len(O), "prediction_sha256": hashlib.sha256(np.ascontiguousarray(O.pred.to_numpy()).tobytes()).hexdigest(), "file_sha256": sha_file(a.pred_out)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "refit", "predict"], required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out")
    ap.add_argument("--name", default="")
    ap.add_argument("--fit", nargs=2)
    ap.add_argument("--validate", nargs=2)
    ap.add_argument("--cap")
    ap.add_argument("--route", default="none")
    ap.add_argument("--fraction", type=float, default=0.5)
    ap.add_argument("--exclude-nonpositive", action="store_true")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--max-rounds", type=int, default=None, help="smoke/determinism tests only; experiments use the config value")
    ap.add_argument("--model")
    ap.add_argument("--route-dict")
    ap.add_argument("--partitions")
    ap.add_argument("--pred-out")
    a = ap.parse_args()
    cfg = load_cfg()
    {"fit": fit, "refit": refit, "predict": predict}[a.stage](a, cfg)


if __name__ == "__main__":
    main()
