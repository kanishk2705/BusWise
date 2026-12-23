"""Phase 2A models: historical average, Kalman filter and LightGBM (interval-censored primary, L1-midpoint secondary).

--stage select : fold V (history capped at the first validation date). Fits on train, scores validation, selects.
--stage final  : fold T (history capped at the first test date). Refits selected configurations on train + validation,
                 predicts both test sets once. The selection file must exist; nothing is re-tuned here."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_2a_common as C  # noqa: E402

T0 = time.time()
FEATURES = ["segment_length_m", "from_scheduled_order", "pattern_n_stops", "rel_position", "route_code", "min_of_day", "cutoff_weekday",
            "h_seg_q25", "h_seg_q50", "h_seg_q75", "h_seg_n", "h_segh_q50", "h_segh_n", "h_segdh_q50", "h_segdh_n", "h_pace_len", "lag7_segh_q50",
            "pb_mid", "pb_width", "pb_age_s", "pb_avail_age_s", "pb3_mid", "pb3_age_s",
            "up_ratio1", "up_gap_stops", "up_n_avail", "up_pace_ratio", "run_elapsed_s"]
CATEGORICAL = ["route_code"]


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ history join
def attach_hist(R, work, cap, window=None):
    """Attach past-only historical statistics. Row on date d uses tables built from dates < min(d, cap)."""
    R["H"] = np.minimum(R.service_date.to_numpy(dtype=object), cap) if window is None else cap
    cols = ["h_seg_q25", "h_seg_q50", "h_seg_q75", "h_seg_n", "h_segh_q50", "h_segh_n", "h_segdh_q50", "h_segdh_n", "pace_q50", "up_h_seg_q50"]
    for c in cols:
        R[c] = np.nan
    base = "hist" if window is None else "hist7"
    for H, idx in R.groupby("H").groups.items():
        d = os.path.join(work, base, f"H={H}")
        if not os.path.isdir(d):
            continue   # first date: no history exists
        X = R.loc[idx, ["seg", "cutoff_hour_ist", "daytype", "up_seg"]].copy()
        X["segh"] = X.seg * 24 + X.cutoff_hour_ist
        X["segdh"] = X.seg * 72 + X.daytype.astype(np.int64) * 24 + X.cutoff_hour_ist
        s = pd.read_parquet(os.path.join(d, "seg.parquet")).set_index("seg")
        sh = pd.read_parquet(os.path.join(d, "segh.parquet")).set_index("segh")
        sd = pd.read_parquet(os.path.join(d, "segdh.parquet")).set_index("segdh")
        pc = pd.read_parquet(os.path.join(d, "pace.parquet")).set_index("hour")
        R.loc[idx, "h_seg_q25"] = s.q25.reindex(X.seg).to_numpy()
        R.loc[idx, "h_seg_q50"] = s.q50.reindex(X.seg).to_numpy()
        R.loc[idx, "h_seg_q75"] = s.q75.reindex(X.seg).to_numpy()
        R.loc[idx, "h_seg_n"] = s.n.reindex(X.seg).to_numpy()
        R.loc[idx, "h_segh_q50"] = sh.q50.reindex(X.segh).to_numpy()
        R.loc[idx, "h_segh_n"] = sh.n.reindex(X.segh).to_numpy()
        R.loc[idx, "h_segdh_q50"] = sd.q50.reindex(X.segdh).to_numpy()
        R.loc[idx, "h_segdh_n"] = sd.n.reindex(X.segdh).to_numpy()
        pv = pc.pace_q50.reindex(X.cutoff_hour_ist).to_numpy()
        R.loc[idx, "pace_q50"] = np.where(np.isnan(pv), float(pc.pace_q50.median()), pv)
        R.loc[idx, "up_h_seg_q50"] = s.q50.reindex(X.up_seg).to_numpy()
    for c in ("h_seg_n", "h_segh_n", "h_segdh_n"):
        R[c] = R[c].fillna(0)
    R["h_pace_len"] = R.pace_q50 * np.maximum(R.segment_length_m, 1.0)
    # weekly lag: same segment and hour on date d-7, only if that date is earlier than the cap
    R["lag7_segh_q50"] = np.nan
    if window is None:
        d7 = (pd.to_datetime(R.service_date) - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
        for D, idx in R.groupby(d7.to_numpy()).groups.items():
            f = os.path.join(work, "lag7", f"D={D}.parquet")
            if D >= cap or not os.path.exists(f):
                continue
            L7 = pd.read_parquet(f).set_index("segh")
            R.loc[idx, "lag7_segh_q50"] = L7.lag7_segh_q50.reindex(R.loc[idx, "seg"] * 24 + R.loc[idx, "cutoff_hour_ist"]).to_numpy()
    R["rel_position"] = R.from_scheduled_order / R.pattern_n_stops
    R["up_ratio1"] = R.up_mid / R.up_h_seg_q50
    R["up_pace_ratio"] = R.up_pace_mean / R.pace_q50
    return R


def ha_predict(R, chain, m):
    """Fallback chain; returns prediction (s) and the level used."""
    pred = np.full(len(R), np.nan)
    level = np.full(len(R), "none", dtype=object)
    for lv in chain:
        if lv == "pace":
            v, ok = R.h_pace_len.to_numpy(), np.ones(len(R), bool)
        else:
            col = {"segment x day-type x hour": "h_segdh", "segment x hour": "h_segh", "segment": "h_seg"}[lv]
            v, ok = R[col + "_q50"].to_numpy(), R[col + "_n"].to_numpy() >= m
        take = np.isnan(pred) & ok & ~np.isnan(v)
        pred[take] = v[take]
        level[take] = lv
    return np.maximum(pred, 1.0), level


# ------------------------------------------------------------------------------------------------ Kalman filter
def kalman_predict(R, base, tau_s, q, r0):
    """Per-segment OU-state Kalman filter on multiplicative deviations. Measurements enter at label_available_ts."""
    from numba import njit

    @njit(cache=False)
    def run(seg, t, kind, y, Rm, idx, n_out, tau, q, r0):
        out = np.zeros(n_out)
        last_seg = -1
        s = 0.0
        P = q
        tl = 0
        for e in range(len(seg)):
            if seg[e] != last_seg:
                last_seg = seg[e]
                s = 0.0
                P = q
                tl = t[e]
            dt = t[e] - tl
            if dt > 0:
                phi = np.exp(-dt / tau)
                s = phi * s
                P = phi * phi * P + q * (1.0 - phi * phi)
                tl = t[e]
            if kind[e] == 1:
                out[idx[e]] = s
            else:
                K = P / (P + r0 + Rm[e])
                s = s + K * (y[e] - s)
                P = (1.0 - K) * P
        return out

    n = len(R)
    lo = np.maximum(R.travel_time_lower_s.to_numpy(), 0.0)
    up = R.travel_time_upper_s.to_numpy()
    y = (lo + up) / 2.0 / base - 1.0
    Rm = ((up - lo) / base) ** 2 / 12.0
    segv = R.seg.to_numpy(np.int64)
    # measurement events (kind 0) before queries (kind 1) at equal times: label_available_ts <= cutoff_ts is usable
    seg_e = np.concatenate([segv, segv])
    t_e = np.concatenate([R.label_available_ts.to_numpy(np.int64), R.cutoff_ts.to_numpy(np.int64)])
    kind = np.concatenate([np.zeros(n, np.int64), np.ones(n, np.int64)])
    idx = np.concatenate([np.arange(n), np.arange(n)])
    o = np.lexsort((kind, t_e, seg_e))
    s = run(seg_e[o], t_e[o], kind[o], np.concatenate([y, y])[o], np.concatenate([Rm, Rm])[o], idx[o], n, float(tau_s), float(q), float(r0))
    return np.maximum(base * (1.0 + s), 1.0)


# ------------------------------------------------------------------------------------------------ LightGBM
def aft_objective(lo_log, up_log, sigma):
    from scipy.special import log_ndtr

    LOG2PI = 0.5 * np.log(2 * np.pi)

    def logdiff(za, zb):
        # log(Phi(zb) - Phi(za)) computed on the stable side
        out = np.empty_like(zb)
        pos = za > 0
        a1 = log_ndtr(-za[pos]); b1 = log_ndtr(-zb[pos])
        out[pos] = a1 + np.log1p(-np.exp(np.minimum(b1 - a1, 0.0)) + 1e-300)
        a2 = log_ndtr(za[~pos]); b2 = log_ndtr(zb[~pos])
        out[~pos] = b2 + np.log1p(-np.exp(np.minimum(a2 - b2, 0.0)) + 1e-300)
        return out

    def grad_hess(eta):
        zb = (up_log - eta) / sigma
        za = (lo_log - eta) / sigma            # -inf where lower <= 0
        logL = logdiff(za, zb)
        B = np.exp(-0.5 * zb * zb - LOG2PI - logL)
        A = np.where(np.isfinite(za), np.exp(-0.5 * np.where(np.isfinite(za), za, 0) ** 2 - LOG2PI - logL), 0.0)
        zaA = np.where(np.isfinite(za), za * A, 0.0)
        g = (B - A) / sigma
        h = ((zb * B - zaA) + (B - A) ** 2) / sigma ** 2
        return g, np.maximum(h, 1e-6), -logL

    return grad_hess


def lgb_features(R):
    X = R[FEATURES].astype("float32")
    return X


def fit_lgb(Rtr, Rva, kind, params, cfg, rounds=None):
    import lightgbm as lgb
    fx = dict(cfg["models"]["lightgbm"]["fixed"])
    max_rounds = fx.pop("max_rounds")
    esr = fx.pop("early_stopping_rounds")
    p = {**fx, "num_leaves": params["num_leaves"], "verbose": -1, "metric": "None"}
    Xtr = lgb_features(Rtr)
    if kind == "interval":
        init_tr = np.log(Rtr.ha_init.to_numpy())
        lo_log = np.where(Rtr.travel_time_lower_s.to_numpy() > 0, np.log(np.maximum(Rtr.travel_time_lower_s.to_numpy(), 1e-9)), -np.inf)
        up_log = np.log(np.maximum(Rtr.travel_time_upper_s.to_numpy(), cfg["models"]["lightgbm"]["upper_bound_floor_for_likelihood_s"]))
        gh = aft_objective(lo_log, up_log, params["aft_sigma"])
        p["objective"] = lambda preds, data: gh(preds)[:2]
        dtr = lgb.Dataset(Xtr, label=np.zeros(len(Rtr)), init_score=init_tr, categorical_feature=CATEGORICAL, free_raw_data=False)
    else:
        init_tr = Rtr.ha_init.to_numpy()
        p["objective"] = "l1"
        dtr = lgb.Dataset(Xtr, label=Rtr.mid_c.to_numpy(), init_score=init_tr, categorical_feature=CATEGORICAL, free_raw_data=False)
    if Rva is None:
        bst = lgb.train(p, dtr, num_boost_round=rounds)
        return bst, rounds, None
    Xva = lgb_features(Rva)
    init_va = np.log(Rva.ha_init.to_numpy()) if kind == "interval" else Rva.ha_init.to_numpy()
    dva = lgb.Dataset(Xva, label=np.zeros(len(Rva)), init_score=init_va, reference=dtr, categorical_feature=CATEGORICAL)
    lo_va, up_va = Rva.travel_time_lower_s.to_numpy(), Rva.travel_time_upper_s.to_numpy()

    def feval(preds, data):
        pr = np.exp(preds) if kind == "interval" else preds
        return "mean_violation", float(C.violation(np.maximum(pr, 1.0), lo_va, up_va).mean()), False

    hist = {}

    def progress(env):
        if env.iteration % 50 == 0:
            log("round", env.iteration, env.evaluation_result_list[0][2] if env.evaluation_result_list else None)

    bst = lgb.train(p, dtr, num_boost_round=max_rounds, valid_sets=[dva], valid_names=["val"], feval=feval,
                    callbacks=[lgb.early_stopping(esr, verbose=False), lgb.record_evaluation(hist), progress])
    return bst, bst.best_iteration, hist["val"]["mean_violation"]


def lgb_predict(bst, R, kind, it):
    raw = bst.predict(lgb_features(R), raw_score=True, num_iteration=it)
    if kind == "interval":
        return np.maximum(np.exp(np.log(R.ha_init.to_numpy()) + raw), 1.0)
    return np.maximum(R.ha_init.to_numpy() + raw, 1.0)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ stages
ROW_COLS = ["rid", "run", "seg", "partition", "service_date", "route_code", "cutoff_ts", "label_available_ts", "cutoff_hour_ist",
            "cutoff_weekday", "daytype", "min_of_day", "travel_time_lower_s", "travel_time_upper_s", "mid_c", "segment_length_m",
            "from_scheduled_order", "pattern_n_stops", "pb_mid", "pb_width", "pb_age_s", "pb_avail_age_s", "pb3_mid", "pb3_age_s",
            "up_mid", "up_seg", "up_gap_stops", "up_n_avail", "up_pace_mean", "run_elapsed_s"]


def load_rows(work, parts, extra=()):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(work, "rows.parquet"), columns=ROW_COLS + list(extra), filters=[("partition", "in", list(parts))])
    R = t.to_pandas()
    R["service_date"] = R.service_date.astype(str)
    R["partition"] = R.partition.astype(str)
    return R.sort_values("rid").reset_index(drop=True)


def lgb_training_rows(work, parts, cap, cfg):
    """Training rows: given partitions, dates after the first train date (the first date has no history), and a
    deterministic fraction of whole runs."""
    R = load_rows(work, parts)
    R = R[R.service_date > cfg["split"]["train"][0]]
    frac = cfg["models"]["lightgbm"].get("train_run_fraction", 1.0)
    if frac < 1.0:
        keep = (pd.util.hash_pandas_object(R.run, index=False).to_numpy() % 1000) < frac * 1000
        R = R[keep]
    return attach_hist(R.reset_index(drop=True), work, cap)


def ha_init(R):
    p, _ = ha_predict(R, ["segment x hour", "segment", "pace"], 3)
    return p


def stage_select(a, cfg):
    import gc
    cap = cfg["split"]["validation"][0]
    V = attach_hist(load_rows(a.work, ["validation"]), a.work, cap)
    log("validation rows", len(V))
    res = []
    # --- HA candidates
    V7 = attach_hist(V[[c for c in V.columns if not c.startswith("h_") and c not in ("pace_q50", "lag7_segh_q50", "H")]].copy(), a.work, cap, window=7)
    hm = cfg["models"]["historical_average"]
    best_ha = None
    for cand in hm["candidates"]:
        for m in hm["min_count_candidates"]:
            for w in hm["window_candidates_days"]:
                X = V if w is None else V7
                pred, level = ha_predict(X, cand["chain"], m)
                mt = C.interval_metrics(pred, V.travel_time_lower_s, V.travel_time_upper_s)
                mt.update({"model": "historical_average", "config": json.dumps({"variant": cand["name"], "min_count": m, "window_days": w}), "n_params": len(cand["chain"]) + (w is not None)})
                res.append(mt)
                log("HA", cand["name"], m, w, round(mt["mean_violation_s"], 2), round(mt["coverage"], 4))
    HA = pd.DataFrame([r for r in res if r["model"] == "historical_average"])
    bestv = HA.mean_violation_s.min()
    best_ha = json.loads(HA[HA.mean_violation_s <= bestv + 0.5].sort_values(["n_params", "mean_violation_s"]).iloc[0].config)
    log("selected HA", best_ha)
    cand = {c["name"]: c for c in hm["candidates"]}[best_ha["variant"]]
    Xb = V if best_ha["window_days"] is None else V7
    base, _ = ha_predict(Xb, cand["chain"], best_ha["min_count"])
    # --- Kalman grid
    kg = cfg["models"]["kalman"]["grid"]
    best_kf = None
    for tau in kg["tau_min"]:
        for q in kg["q"]:
            for r0 in kg["r0"]:
                pred = kalman_predict(V, base, tau * 60, q, r0)
                mt = C.interval_metrics(pred, V.travel_time_lower_s, V.travel_time_upper_s)
                mt.update({"model": "kalman", "config": json.dumps({"tau_min": tau, "q": q, "r0": r0})})
                res.append(mt)
                if best_kf is None or mt["mean_violation_s"] < best_kf[0]:
                    best_kf = (mt["mean_violation_s"], {"tau_min": tau, "q": q, "r0": r0})
                log("KF", tau, q, r0, round(mt["mean_violation_s"], 2), round(mt["coverage"], 4))
    os.makedirs(os.path.join(a.out, "selection_parts"), exist_ok=True)
    pd.DataFrame(res).to_csv(os.path.join(a.out, "selection_parts", "ha_kalman.csv"), index=False)
    json.dump({"historical_average": best_ha, "kalman": best_kf[1]}, open(os.path.join(a.out, "selection_parts", "ha_kalman.json"), "w"), indent=1)
    log("HA/Kalman selection", best_ha, best_kf[1])


def lgb_grid(cfg):
    g = cfg["models"]["lightgbm"]["grid"]
    out = []
    for nl in g["num_leaves"]:
        for sg in g["aft_sigma"]:
            out.append(("interval", {"num_leaves": nl, "aft_sigma": sg}))
    for nl in g["num_leaves"]:
        out.append(("midpoint_l1", {"num_leaves": nl, "aft_sigma": None}))
    return out


def stage_select_lgb(a, cfg):
    """One LightGBM grid point per call (resumable); result saved to selection_parts/."""
    kind, prm = lgb_grid(cfg)[a.grid_index]
    f = os.path.join(a.out, "selection_parts", f"lgb_{a.grid_index}.json")
    if os.path.exists(f):
        log("already done", f)
        return
    cap = cfg["split"]["validation"][0]
    V = attach_hist(load_rows(a.work, ["validation"]), a.work, cap)
    V["ha_init"] = ha_init(V)
    Tr = lgb_training_rows(a.work, ["train"], cap, cfg)
    Tr["ha_init"] = ha_init(Tr)
    log("LightGBM", kind, prm, "training rows", len(Tr), "validation rows", len(V))
    bst, it, curve = fit_lgb(Tr, V, kind, prm, cfg)
    pred = lgb_predict(bst, V, kind, it)
    mt = C.interval_metrics(pred, V.travel_time_lower_s, V.travel_time_upper_s)
    mt.update({"model": "lightgbm_" + kind, "config": json.dumps({**prm, "best_iteration": it}), "training_rows": int(len(Tr)),
               "rounds_run": len(curve), "validation_curve_mean_violation": curve})
    json.dump(mt, open(f, "w"), indent=1)
    log("LGB", kind, prm, it, round(mt["mean_violation_s"], 3), round(mt["coverage"], 4))


def stage_select_merge(a, cfg):
    d = os.path.join(a.out, "selection_parts")
    hk = json.load(open(os.path.join(d, "ha_kalman.json")))
    res = pd.read_csv(os.path.join(d, "ha_kalman.csv")).to_dict("records")
    best = {}
    ntr = None
    for i, (kind, prm) in enumerate(lgb_grid(cfg)):
        mt = json.load(open(os.path.join(d, f"lgb_{i}.json")))
        ntr = mt["training_rows"]
        res.append({k: v for k, v in mt.items() if k != "validation_curve_mean_violation"})
        if kind not in best or mt["mean_violation_s"] < best[kind][0]:
            best[kind] = (mt["mean_violation_s"], json.loads(mt["config"]))
    out = {**hk, "lightgbm_interval": best["interval"][1], "lightgbm_midpoint_l1": best["midpoint_l1"][1], "lightgbm_training_rows_fold_V": ntr}
    pd.DataFrame(res).to_csv(os.path.join(a.out, "validation_results.csv"), index=False)
    json.dump(out, open(os.path.join(a.out, "model_selection.json"), "w"), indent=1)
    log("selection", out)


def stage_final(a, cfg):
    import gc
    sel = json.load(open(os.path.join(a.out, "model_selection.json")))
    cap = cfg["split"]["test_in_period"][0]
    hm = {c["name"]: c for c in cfg["models"]["historical_average"]["candidates"]}
    art = os.path.join(a.out, "artifacts")
    os.makedirs(art, exist_ok=True)
    Tr = lgb_training_rows(a.work, ["train", "validation"], cap, cfg)
    Tr["ha_init"] = ha_init(Tr)
    log("refit rows", len(Tr))
    boosters = {}
    for kind in ("interval", "midpoint_l1"):
        s = sel["lightgbm_" + kind]
        bst, _, _ = fit_lgb(Tr, None, kind, s, cfg, rounds=s["best_iteration"])
        bst.save_model(os.path.join(art, f"lightgbm_{kind}.txt"))
        boosters[kind] = (bst, s["best_iteration"])
        log("refit", kind, s)
    del Tr
    gc.collect()
    imp = []
    for kind, (bst, it) in boosters.items():
        for fn, gain, split in zip(bst.feature_name(), bst.feature_importance("gain", iteration=it), bst.feature_importance("split", iteration=it)):
            imp.append({"model": "lightgbm_" + kind, "feature": fn, "gain": float(gain), "split": int(split)})
    pd.DataFrame(imp).to_csv(os.path.join(a.out, "feature_importance.csv"), index=False)
    preds = []
    for P in ("test_in_period", "test_post_gap"):
        X = attach_hist(load_rows(a.work, [P]), a.work, cap)
        if sel["historical_average"]["window_days"]:
            X7 = attach_hist(X[[c for c in X.columns if not c.startswith("h_") and c not in ("pace_q50", "lag7_segh_q50", "H")]].copy(), a.work, cap, window=7)
        else:
            X7 = X
        ha, lvl = ha_predict(X7, hm[sel["historical_average"]["variant"]]["chain"], sel["historical_average"]["min_count"])
        k = sel["kalman"]
        kf = kalman_predict(X, ha, k["tau_min"] * 60, k["q"], k["r0"])
        X["ha_init"] = ha_init(X)
        out = pd.DataFrame({"rid": X.rid, "partition": P, "historical_average": ha, "ha_level": lvl, "kalman": kf,
                            "lightgbm_interval": lgb_predict(boosters["interval"][0], X, "interval", boosters["interval"][1]),
                            "lightgbm_midpoint_l1": lgb_predict(boosters["midpoint_l1"][0], X, "midpoint_l1", boosters["midpoint_l1"][1])})
        preds.append(out)
        log("predicted", P, len(out))
        del X, X7
        gc.collect()
    pd.concat(preds).to_parquet(os.path.join(art, "test_predictions_core.parquet"), index=False)
    json.dump({f: sha(os.path.join(art, f)) for f in sorted(os.listdir(art)) if f.endswith(".txt")},
              open(os.path.join(art, "model_fingerprints.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["select", "select_lgb", "select_merge", "final"], required=True)
    ap.add_argument("--grid-index", type=int, default=0)
    a = ap.parse_args()
    cfg = C.load_cfg()
    np.random.seed(cfg["seeds"]["global"])
    {"select": stage_select, "select_lgb": stage_select_lgb, "select_merge": stage_select_merge, "final": stage_final}[a.stage](a, cfg)


if __name__ == "__main__":
    main()
