"""Phase 2A, benchmark C: Achar et al. (2022) NNKF adapted to BusWise passage-to-passage segments.

Paper (Transportation Research Part C 144, 103875):
  * sections = uniform 400 m pieces of a route; section travel time Z_n (running + dwell), log-transformed (Remark 1, App. C)
  * spatial map  f_n(Z_{n-1}, ..., Z_{n-Q}, T_en(n)) -> Z_n, feed-forward ANN per section, Q from PACF (Alg. 1)
  * temporal maps g_pv(Z_n, T_cu_en(n), T_pv_en(n)) -> Z_n^pv (previous bus) and g_pw (closest trip, same weekday, previous week) (Alg. 2)
  * NLDS state X = [Z_{m+k}, ..., Z_{m+k-Q+1}, T_ex(m+k), T_en(m+k)]; EKF K-step prediction with exact Jacobians (Alg. 3, 4; App. C)
BusWise adaptations (all documented in the report):
  * sections are Phase 1.3A pattern segments (consecutive stops), which the paper says the method supports
  * Z_n is the point approximation mid_c of the Phase 1.3C passage interval (the paper needs point travel times)
  * entry time T_en(n) := the row's cutoff_ts (last GPS observation before stop n), seconds of day IST
  * the current bus's last Q sections must have labels available at the cutoff, so m is the last such section and K = t - m >= 1
  * Q from a pooled within-trip partial autocorrelation (trips have gaps, so the paper's concatenation cannot be formed)
  * a section without enough training rows uses the HA_segment_hour chain (log) as its spatial prediction, with the
    residual variance of the trained sections of that pattern
  * per-pattern architecture chosen on the validation period (paper: separate validation set)"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_2a_common as C  # noqa: E402
import phase_2a_models as M  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ small ANN
class Net:
    """MLPRegressor wrapper with standardisation and an exact input Jacobian (forward recursion, paper Sec. 6.2.1)."""

    def __init__(self, arch, seed):
        from sklearn.neural_network import MLPRegressor
        self.m = MLPRegressor(hidden_layer_sizes=tuple(arch), activation="tanh", solver="lbfgs", alpha=1e-3, max_iter=500, random_state=seed)

    def fit(self, X, y):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-9
        self.my, self.sy = y.mean(), y.std() + 1e-9
        self.m.fit((X - self.mx) / self.sx, (y - self.my) / self.sy)
        r = self.predict(X) - y
        self.var = float(np.mean(r ** 2))
        return self

    def predict(self, X):
        return self.m.predict((X - self.mx) / self.sx) * self.sy + self.my

    def value_grad(self, x):
        """Single input vector -> (value, d value / d x)."""
        a = (x - self.mx) / self.sx
        J = np.eye(len(x))
        W, B = self.m.coefs_, self.m.intercepts_
        for i in range(len(W) - 1):
            a = np.tanh(a @ W[i] + B[i])
            J = (J @ W[i]) * (1 - a ** 2)
        out = a @ W[-1] + B[-1]
        g = (J @ W[-1])[:, 0]
        return float(out[0]) * self.sy + self.my, g * self.sy / self.sx


# ------------------------------------------------------------------------------------------------ data shaping
def pattern_frames(R, pat):
    P = R[R.pattern_id == pat]
    runs = P.run.unique()
    return P, runs


def choose_Q(P, qmax):
    """Pooled within-trip PACF of per-section standardised log travel times, per hour of trip start (adapted Alg. 1)."""
    P = P.copy()
    P["lz"] = np.log(P.mid_c.clip(lower=1.0))
    P["z"] = (P.lz - P.groupby("seg").lz.transform("mean")) / P.groupby("seg").lz.transform("std").replace(0, np.nan)
    P["start_hour"] = P.groupby("run").cutoff_hour_ist.transform("min")
    Q = 1
    for h, G in P.groupby("start_hour"):
        piv = G.pivot_table(index="run", columns="from_scheduled_order", values="z")
        Z = piv.to_numpy()
        r = []
        npairs = []
        for k in range(1, qmax + 2):
            a, b = Z[:, k:].ravel(), Z[:, :-k].ravel()
            ok = ~np.isnan(a) & ~np.isnan(b)
            npairs.append(ok.sum())
            r.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 30 else 0.0)
        # Durbin-Levinson PACF
        pac = []
        phi = []
        for k in range(1, len(r) + 1):
            if k == 1:
                ph = [r[0]]
            else:
                num = r[k - 1] - sum(phi[j] * r[k - 2 - j] for j in range(k - 1))
                den = 1 - sum(phi[j] * r[j] for j in range(k - 1))
                pk = num / den if abs(den) > 1e-9 else 0.0
                ph = [phi[j] - pk * phi[k - 2 - j] for j in range(k - 1)] + [pk]
            phi = ph
            pac.append(phi[-1])
        qs = 0
        for k in range(len(pac)):
            if npairs[k] > 30 and abs(pac[k]) > 1.96 / np.sqrt(npairs[k]):
                qs = k + 1
            else:
                break
        Q = max(Q, qs)
    return int(min(max(Q, 1), qmax))


def run_table(P):
    """run x section matrices of log Z, entry time (s of day), label availability and service date."""
    P = P.assign(lz=np.log(P.mid_c.clip(lower=1.0)), en=((P.cutoff_ts + C.IST) % 86400).astype(float))
    return P


def build_training(P, Q, d_cut):
    """Training rows for f_n, g_pv, g_pw from rows with service_date < d_cut."""
    P = P[P.service_date < d_cut]
    lz = P.pivot_table(index="run", columns="from_scheduled_order", values="lz")
    en = P.pivot_table(index="run", columns="from_scheduled_order", values="en")
    secs = sorted(lz.columns)
    F = {}
    for n in secs:
        prev = [n - j for j in range(1, Q + 1)]
        if prev[-1] < 1 or any(p not in lz.columns for p in prev):
            continue
        X = np.column_stack([lz[p].to_numpy() for p in prev] + [en[n].to_numpy()])
        y = lz[n].to_numpy()
        ok = ~np.isnan(X).any(1) & ~np.isnan(y)
        F[n] = (X[ok], y[ok])
    # previous bus at section n: latest other run of the same date whose label at n was available before this run's cutoff at n
    G = {}
    S = P[["run", "service_date", "from_scheduled_order", "lz", "en", "cutoff_ts", "label_available_ts"]]
    for n, g in S.groupby("from_scheduled_order"):
        g = g.sort_values("cutoff_ts")
        ev = g.sort_values("label_available_ts")[["service_date", "label_available_ts", "lz", "en", "run"]].rename(columns={"lz": "lz_pv", "en": "en_pv", "run": "run_pv"})
        m = pd.merge_asof(g, ev, left_on="cutoff_ts", right_on="label_available_ts", by="service_date", direction="backward", suffixes=("", "_e"))
        m = m[m.run_pv.notna() & (m.run_pv != m.run)]
        G[n] = (np.column_stack([m.lz, m.en, m.en_pv]), m.lz_pv.to_numpy())
    return F, G


def prev_week_pairs(P, d_cut, d_lo):
    """For runs on dates in [d_lo, d_cut): the run of the same pattern on date - 7 with the closest start time."""
    st = P.groupby("run").agg(service_date=("service_date", "first"), start=("en", "min"))
    st = st.reset_index()
    out = {}
    for d, g in st[(st.service_date >= d_lo) & (st.service_date < d_cut)].groupby("service_date"):
        d7 = (pd.Timestamp(d) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        h = st[st.service_date == d7].sort_values("start")
        if h.empty:
            continue
        pos = np.searchsorted(h.start.to_numpy(), g.start.to_numpy())
        lo_ = np.clip(pos - 1, 0, len(h) - 1)
        hi_ = np.clip(pos, 0, len(h) - 1)
        pick = np.where(np.abs(h.start.to_numpy()[lo_] - g.start.to_numpy()) <= np.abs(h.start.to_numpy()[hi_] - g.start.to_numpy()), lo_, hi_)
        for r, pr in zip(g.run.to_numpy(), h.run.to_numpy()[pick]):
            out[r] = pr
    return out


def train_pattern(P, Q, arch, d_cut, d_lo_train, min_rows, seed):
    F, G = build_training(P, Q, d_cut)
    f, gpv, gpw = {}, {}, {}
    for n, (X, y) in F.items():
        if len(y) >= min_rows:
            f[n] = Net(arch, seed).fit(X, y)
    for n, (X, y) in G.items():
        if len(y) >= min_rows:
            gpv[n] = Net(arch, seed).fit(X, y)
    # previous-week pairs from training dates that have a date - 7 inside the history
    pw = prev_week_pairs(P, d_cut, d_lo_train)
    L = P[P.service_date < d_cut].set_index(["run", "from_scheduled_order"])[["lz", "en"]]
    W = {}
    rows = P[(P.service_date < d_cut) & P.run.isin(list(pw.keys()))]
    for n, g in rows.groupby("from_scheduled_order"):
        prv = [pw[r] for r in g.run]
        key = pd.MultiIndex.from_arrays([prv, np.full(len(prv), n)])
        o = L.reindex(key)
        ok = o.lz.notna().to_numpy()
        if ok.sum() >= min_rows:
            X = np.column_stack([g.lz.to_numpy()[ok], g.en.to_numpy()[ok], o.en.to_numpy()[ok]])
            gpw[n] = Net(arch, seed).fit(X, o.lz.to_numpy()[ok])
    resid = np.mean([m.var for m in f.values()]) if f else 0.1
    rng_ = P[P.service_date < d_cut].groupby("from_scheduled_order").lz.agg(["min", "max"])
    return {"Q": Q, "arch": arch, "f": f, "gpv": gpv, "gpw": gpw, "fallback_var": float(resid),
            "lz_range": {int(n): (float(r["min"]), float(r["max"])) for n, r in rng_.iterrows()}}


# ------------------------------------------------------------------------------------------------ EKF
def _project(model, x, n, Q):
    """State constraint (variant achar_nnkf_constrained): log time of section n within its training range."""
    r = model["lz_range"].get(int(n))
    if r is not None:
        x[0] = min(max(x[0], r[0]), r[1])
        x[Q] = x[Q + 1] + np.exp(x[0])
    return x


def ekf_predict(model, x0, steps, ha_log, obs, constrained=False):
    """x0: [lz_m .. lz_{m-Q+1}, T_ex(m), T_en(m)]; steps: list of sections n; ha_log[n]: fallback; obs[n]: list of
    (net, y, u) for the available previous-bus / previous-week observations at section n."""
    Q = model["Q"]
    x = np.array(x0, float)
    P = np.zeros((Q + 2, Q + 2))
    for n in steps:
        f = model["f"].get(n)
        A = np.zeros((Q + 2, Q + 2))
        if f is not None:
            H, g = f.value_grad(np.concatenate([x[:Q], [x[Q]]]))
            sw = f.var
        else:
            H, g = ha_log[n], np.zeros(Q + 1)
            sw = model["fallback_var"]
        eH = np.exp(H)
        A[0, :Q + 1] = g
        for i in range(1, Q):
            A[i, i - 1] = 1.0
        A[Q, :Q + 1] = eH * g
        A[Q, Q] += 1.0
        A[Q + 1, Q] = 1.0
        xn = np.concatenate([[H], x[:Q - 1], [x[Q] + eH, x[Q]]])
        Rw = np.zeros((Q + 2, Q + 2))
        Rw[0, 0] = sw
        P = A @ P @ A.T + Rw
        x = xn
        if constrained:
            x = _project(model, x, n, Q)
        ob = obs.get(n, [])
        if ob:
            Cm = np.zeros((len(ob), Q + 2))
            resid = np.zeros(len(ob))
            Rv = np.zeros((len(ob), len(ob)))
            for i, (net, y, u) in enumerate(ob):
                gv, gg = net.value_grad(np.array([x[0], x[Q + 1], u]))
                Cm[i, 0] = gg[0]
                Cm[i, Q + 1] = gg[1]
                resid[i] = y - gv
                Rv[i, i] = net.var
            S = Cm @ P @ Cm.T + Rv
            K = P @ Cm.T @ np.linalg.inv(S)
            x = x + K @ resid
            P = (np.eye(Q + 2) - K @ Cm) @ P
            if constrained:
                x = _project(model, x, n, Q)
    return float(np.exp(x[0]))


def predict_rows(model, P_all, queries, d_hist_cut, cfg, ha_log_by_seg):
    """queries: rows (of P_all) to predict. Returns arrays pred (NaN where not applicable), K, reason."""
    Q = model["Q"]
    kmax = cfg["models"]["achar_2022"]["K_max"]
    by_run = {r: g.set_index("from_scheduled_order") for r, g in P_all.groupby("run")}
    # previous-bus candidates by section and date
    sec = {}
    for n, g in P_all.groupby("from_scheduled_order"):
        g = g.sort_values(["service_date", "label_available_ts"])
        sec[n] = (g.service_date.to_numpy(), g.label_available_ts.to_numpy(), g.run.to_numpy(), g.lz.to_numpy(), g.en.to_numpy())
    pw = prev_week_pairs(P_all, "9999", "0000")
    preds = np.full(len(queries), np.nan)
    preds_c = np.full(len(queries), np.nan)
    Ks = np.zeros(len(queries), int)
    why = np.full(len(queries), "ok", dtype=object)
    in_ts = np.full(len(queries), np.nan)      # latest label_available_ts among all real-time inputs (provenance)
    segmap = P_all.drop_duplicates("from_scheduled_order").set_index("from_scheduled_order").seg
    for qi, row in enumerate(queries.itertuples()):
        t, c, r = row.from_scheduled_order, row.cutoff_ts, row.run
        g = by_run[r]
        avail = g[(g.label_available_ts <= c) & (g.index < t)]
        if avail.empty:
            why[qi] = "no_available_upstream"
            continue
        m = int(avail.index.max())
        need = [m - j for j in range(Q)]
        if need[-1] < 1 or any(n not in avail.index for n in need):
            why[qi] = "upstream_history_shorter_than_Q"
            continue
        K = t - m
        if K > kmax:
            why[qi] = "K_above_max"
            continue
        x0 = [avail.lz[n] for n in need] + [avail.en[m] + np.exp(avail.lz[m]), avail.en[m]]
        latest = float(avail.label_available_ts[need].max())
        steps = list(range(m + 1, t + 1))
        obs = {}
        for n in steps:
            ob = []
            sv = sec.get(n)
            if sv is not None and n in model["gpv"]:
                sd, la, rr, lzv, env = sv
                d0, d1 = np.searchsorted(sd, row.service_date, "left"), np.searchsorted(sd, row.service_date, "right")
                j = d0 + np.searchsorted(la[d0:d1], c, "right") - 1
                while j >= d0 and rr[j] == r:
                    j -= 1
                if j >= d0:
                    ob.append((model["gpv"][n], lzv[j], env[j]))
                    latest = max(latest, float(la[j]))
            if n in model["gpw"] and r in pw and pw[r] in by_run:
                gp = by_run[pw[r]]
                if n in gp.index:
                    ob.append((model["gpw"][n], gp.lz[n], gp.en[n]))
            if ob:
                obs[n] = ob
        ha_log = {n: ha_log_by_seg.get(segmap.get(n, -1), np.nan) for n in steps}
        if any(np.isnan(ha_log[n]) and n not in model["f"] for n in steps):
            why[qi] = "section_without_map_or_history"
            continue
        preds[qi] = ekf_predict(model, x0, steps, ha_log, obs)
        preds_c[qi] = ekf_predict(model, x0, steps, ha_log, obs, constrained=True)
        Ks[qi] = K
        in_ts[qi] = latest
    return {"achar_nnkf": preds, "achar_nnkf_constrained": preds_c}, Ks, why, in_ts


# ------------------------------------------------------------------------------------------------ stages
def select_patterns(R, cfg):
    Tr = R[R.partition == "train"]
    cnt = Tr.groupby(["pattern_id", "route_id"], observed=True).size().reset_index(name="n").sort_values(["n", "pattern_id"], ascending=[False, True])
    chosen, routes = [], set()
    for p, rt, n in cnt.itertuples(index=False):
        if rt in routes:
            continue
        chosen.append(p)
        routes.add(rt)
        if len(chosen) == 10:
            break
    return chosen


def ha_log_table(R):
    p, _ = M.ha_predict(R, ["segment x hour", "segment", "pace"], 3)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["select", "final"], required=True)
    a = ap.parse_args()
    cfg = C.load_cfg()
    ac = cfg["models"]["achar_2022"]
    seed = cfg["seeds"]["global"]
    import pyarrow.parquet as pq
    meta = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=["pattern_id", "route_id", "partition"]).to_pandas()
    for c in meta.columns:
        meta[c] = meta[c].astype(str)
    pats = select_patterns(meta, cfg)
    del meta
    t = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=M.ROW_COLS + ["pattern_id", "route_id"], filters=[("pattern_id", "in", pats)])
    R0 = t.to_pandas()
    for c in ("service_date", "partition", "pattern_id", "route_id"):
        R0[c] = R0[c].astype(str)
    R0 = R0.sort_values("rid").reset_index(drop=True)
    R0 = run_table(R0)
    os.makedirs(os.path.join(a.out, "artifacts"), exist_ok=True)
    if a.stage == "select":
        cap = cfg["split"]["validation"][0]
        parts = ["train", "validation"]
        score_parts = ["validation"]
        lo_train = (pd.Timestamp(cfg["split"]["train"][0]) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    else:
        cap = cfg["split"]["test_in_period"][0]
        parts = ["train", "validation", "test_in_period", "test_post_gap"]
        score_parts = ["test_in_period", "test_post_gap"]
        lo_train = (pd.Timestamp(cfg["split"]["train"][0]) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        sel = json.load(open(os.path.join(a.out, "achar_selection.json")))
    R = M.attach_hist(R0[R0.partition.isin(parts)].reset_index(drop=True), a.work, cap)
    res, allp = [], []
    selection = {"patterns": pats, "per_pattern": {}}
    for pat in pats:
        P = R[R.pattern_id == pat]
        Q = choose_Q(P[P.service_date < cap], ac["Q_max"]) if a.stage == "select" else sel["per_pattern"][pat]["Q"]
        Sq = P[P.partition.isin(score_parts)].sort_values("cutoff_ts")
        # HA (log) per segment for fallback sections, from the scored rows' own past-only tables
        hal = dict(zip(Sq.seg, np.log(ha_log_table(Sq))))
        variants = ("achar_nnkf", "achar_nnkf_constrained")
        best = {}
        for arch in (ac["architectures"] if a.stage == "select" else sorted({json.dumps(sel["per_pattern"][pat][v]["arch"]) for v in variants})):
            arch = json.loads(arch) if isinstance(arch, str) else arch
            if a.stage == "final" and not any(sel["per_pattern"][pat][v]["arch"] == arch for v in variants):
                continue
            mdl = train_pattern(P, Q, arch, cap, lo_train, ac["min_section_training_rows"], seed)
            prs, Ks, why, in_ts = predict_rows(mdl, P, Sq, cap, cfg, hal)
            for v in variants:
                if a.stage == "final" and sel["per_pattern"][pat][v]["arch"] != arch:
                    continue
                pr = prs[v]
                ok = ~np.isnan(pr)
                mt = C.interval_metrics(pr[ok], Sq.travel_time_lower_s.to_numpy()[ok], Sq.travel_time_upper_s.to_numpy()[ok])
                mt.update({"variant": v, "pattern_id": pat, "Q": Q, "arch": json.dumps(arch), "n_sections_f": len(mdl["f"]), "n_sections_gpv": len(mdl["gpv"]),
                           "n_sections_gpw": len(mdl["gpw"]), "applicable_share": float(ok.mean()) if len(ok) else 0.0})
                res.append(mt)
                log(pat, v, "Q", Q, "arch", arch, "f", len(mdl["f"]), "gpv", len(mdl["gpv"]), "gpw", len(mdl["gpw"]), "applicable", round(mt["applicable_share"], 3), "viol", round(mt["mean_violation_s"], 2))
                if v not in best or mt["mean_violation_s"] < best[v][0]:
                    best[v] = (mt["mean_violation_s"], arch, pr, Ks, why, in_ts)
        selection["per_pattern"][pat] = {"Q": Q, **{v: {"arch": best[v][1]} for v in variants}}
        b0 = best[variants[0]]
        allp.append(pd.DataFrame({"rid": Sq.rid.to_numpy(), "partition": Sq.partition.astype(str).to_numpy(), "pattern_id": pat,
                                  "achar_nnkf": b0[2], "achar_nnkf_constrained": best[variants[1]][2], "achar_K": b0[3], "achar_reason": b0[4],
                                  "achar_input_max_label_ts": b0[5], "cutoff_ts": Sq.cutoff_ts.to_numpy()}))
    tag = "validation" if a.stage == "select" else "test"
    pd.DataFrame(res).to_csv(os.path.join(a.out, f"achar_{tag}_results.csv"), index=False)
    pd.concat(allp).to_parquet(os.path.join(a.out, "artifacts", f"achar_{tag}_predictions.parquet"), index=False)
    if a.stage == "select":
        json.dump(selection, open(os.path.join(a.out, "achar_selection.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
