"""Phase 2A: leakage-safe inputs for passage-to-passage travel-time prediction.

Writes to --work:
  rows.parquet            one row per Phase 1.3C passage target: identity, partition, label (kept apart), static and
                          time context, real-time features with their source timestamps (provenance for the tests)
  hist/H=<date>/*.parquet past-only interval-median tables built from service dates < H
  hist7/H=<date>/*.parquet same, but only from the 7 dates before H (HA window candidate)
  lag7/D=<date>.parquet   segment x hour interval medians of the single date D (weekly-lag feature)

Real-time rule: another row may feed a feature only if its label_available_ts <= this row's cutoff_ts.
Historical rule: tables only from service dates strictly before the row's date, capped per fold (see the config)."""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_2a_common as C  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def hist_tables(D, out):
    """D: rows of the history (all their labels are past for the rows that will use the table)."""
    os.makedirs(out, exist_ok=True)
    lo, up = D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy()
    seg = D.seg.to_numpy(np.int64)
    hr = D.cutoff_hour_ist.to_numpy(np.int64)
    dt = D.daytype.to_numpy(np.int64)
    C.pooled_stats(seg, lo, up).rename(columns={"key": "seg"}).to_parquet(os.path.join(out, "seg.parquet"), index=False)
    C.pooled_stats(seg * 24 + hr, lo, up, (0.5,)).rename(columns={"key": "segh"}).to_parquet(os.path.join(out, "segh.parquet"), index=False)
    C.pooled_stats(seg * 72 + dt * 24 + hr, lo, up, (0.5,)).rename(columns={"key": "segdh"}).to_parquet(os.path.join(out, "segdh.parquet"), index=False)
    L = D.segment_length_m.to_numpy()
    ok = L > 0
    C.pooled_stats(hr[ok], lo[ok] / L[ok], up[ok] / L[ok], (0.5,)).rename(columns={"key": "hour", "q50": "pace_q50"}).to_parquet(os.path.join(out, "pace.parquet"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p13c", required=True)
    ap.add_argument("--p13a", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    cfg = C.load_cfg()
    os.makedirs(a.work, exist_ok=True)
    T = C.load_targets(a.p13c, a.p13a)
    part = C.partition_of(cfg)
    T["partition"] = T.service_date.astype(str).map(part).fillna("unassigned").astype("category")
    log("rows", len(T), T.partition.value_counts().to_dict())

    # ---------------- real-time: previous traversal(s) of the same segment, available before the cutoff ----------
    ev = T[["seg", "label_available_ts", "cutoff_ts", "mid_c", "interval_width_s", "run", "rid"]].sort_values(["seg", "label_available_ts", "rid"], kind="stable")
    # last three traversals in availability order (vectorised rolling window within segment)
    sgv, mv, cv = ev.seg.to_numpy(), ev.mid_c.to_numpy(), ev.cutoff_ts.to_numpy()
    acc, cnt, oldest = mv.copy(), np.ones(len(ev)), cv.copy()
    for k in (1, 2):
        same = np.zeros(len(ev), bool)
        same[k:] = sgv[k:] == sgv[:-k]
        acc[k:] += np.where(same[k:], mv[:-k], 0.0)
        cnt[k:] += same[k:]
        oldest[k:] = np.where(same[k:], np.minimum(oldest[k:], cv[:-k]), oldest[k:])
    ev["pb3_mid"] = acc / cnt
    ev["pb3_oldest_cutoff"] = oldest
    ev = ev.rename(columns={"label_available_ts": "src_pb_label_ts", "cutoff_ts": "pb_cutoff_ts", "mid_c": "pb_mid",
                            "interval_width_s": "pb_width", "run": "pb_run", "rid": "pb_rid"}).sort_values("src_pb_label_ts", kind="stable")
    q = T[["rid", "seg", "cutoff_ts", "run"]].sort_values("cutoff_ts", kind="stable")
    m = pd.merge_asof(q, ev[["seg", "src_pb_label_ts", "pb_cutoff_ts", "pb_mid", "pb_width", "pb_run", "pb_rid", "pb3_mid", "pb3_oldest_cutoff"]],
                      left_on="cutoff_ts", right_on="src_pb_label_ts", by="seg", direction="backward", allow_exact_matches=True)
    del ev, q
    gc.collect()
    assert (m.pb_run.isna() | (m.pb_run != m.run)).all(), "previous traversal from the same run"
    rid = m.rid.to_numpy()
    cut = m.cutoff_ts.to_numpy().astype("float64")

    def put(name, values, dtype="float64"):
        arr = np.full(len(T), np.nan, dtype=dtype)
        arr[rid] = values
        T[name] = arr

    put("pb_mid", m.pb_mid.to_numpy())
    put("pb_width", m.pb_width.to_numpy())
    put("pb_age_s", cut - m.pb_cutoff_ts.to_numpy())
    put("pb_avail_age_s", cut - m.src_pb_label_ts.to_numpy())
    put("pb3_mid", m.pb3_mid.to_numpy())
    put("pb3_age_s", cut - m.pb3_oldest_cutoff.to_numpy())
    put("src_pb_label_ts", m.src_pb_label_ts.to_numpy())
    put("src_pb_rid", m.pb_rid.to_numpy())
    del m, rid, cut
    gc.collect()
    log("previous-traversal features")

    # ---------------- real-time: the same run's upstream segments whose labels are already available ------------
    S = T[["rid", "run", "from_scheduled_order", "to_scheduled_order", "cutoff_ts", "label_available_ts", "mid_c", "segment_length_m", "seg"]].sort_values(["run", "from_scheduled_order"], kind="stable").reset_index(drop=True)
    run, cut, la = S.run.to_numpy(), S.cutoff_ts.to_numpy(), S.label_available_ts.to_numpy()
    fo, to = S.from_scheduled_order.to_numpy(), S.to_scheduled_order.to_numpy()
    mid, L, sg = S.mid_c.to_numpy(), S.segment_length_m.to_numpy(), S.seg.to_numpy()
    n = len(S)
    up1 = np.full(n, -1, np.int64)
    navail = np.zeros(n, np.int64)
    pace_sum = np.zeros(n)
    for k in range(1, 7):
        j = np.arange(k, n)
        i = j - k
        ok = (run[i] == run[j]) & (la[i] <= cut[j]) & (to[i] <= fo[j])
        first = ok & (up1[j] < 0)
        up1[j[first]] = i[first]
        take = ok & (navail[j] < 3)
        pace_sum[j[take]] += mid[i[take]] / np.maximum(L[i[take]], 1.0)
        navail[j[take]] += 1
    has = up1 >= 0
    u = np.maximum(up1, 0)
    srid = S.rid.to_numpy()
    first_cut = pd.Series(cut).groupby(run).cummin().to_numpy()
    cols = {"up_mid": np.where(has, mid[u], np.nan), "up_len": np.where(has, L[u], np.nan), "up_seg": np.where(has, sg[u], -1),
            "up_gap_stops": np.where(has, fo - to[u], np.nan), "src_up_label_ts": np.where(has, la[u], np.nan),
            "src_up_rid": np.where(has, srid[u], -1), "up_n_avail": navail,
            "up_pace_mean": np.where(navail > 0, pace_sum / np.maximum(navail, 1), np.nan),
            # elapsed time since the run's first observed passage cutoff among rows at or before this one (cumulative min)
            "run_elapsed_s": (cut - first_cut).astype("float64")}
    del S
    for c, v in cols.items():
        arr = np.empty(len(T), dtype=v.dtype)
        arr[srid] = v
        T[c] = arr
    del cols
    gc.collect()
    log("upstream features")

    T.to_parquet(os.path.join(a.work, "rows.parquet"), index=False)
    log("rows.parquet written")

    # ---------------- past-only historical tables ----------------
    T["service_date"] = T.service_date.astype(str)
    dates = sorted(T.service_date.unique())
    dix = {d: i for i, d in enumerate(dates)}
    lohi = pd.DataFrame({"di": T.service_date.map(dix).astype(np.int16).to_numpy(), "seg": T.seg.to_numpy(),
                         "cutoff_hour_ist": T.cutoff_hour_ist.to_numpy(), "daytype": T.daytype.to_numpy(),
                         "segment_length_m": T.segment_length_m.to_numpy(), "travel_time_lower_s": T.travel_time_lower_s.to_numpy(),
                         "travel_time_upper_s": T.travel_time_upper_s.to_numpy()})
    del T
    gc.collect()
    first_test = cfg["split"]["test_in_period"][0]
    Hs = [d for d in dates if d <= first_test][1:]
    for H in Hs:
        out = os.path.join(a.work, "hist", f"H={H}")
        if not os.path.exists(os.path.join(out, "pace.parquet")):
            hist_tables(lohi[lohi.di < dix[H]], out)
            gc.collect()
        log("hist", H)
    for H in (cfg["split"]["validation"][0], first_test):
        lo7 = (pd.Timestamp(H) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        lo7i = min(i for d, i in dix.items() if d >= lo7)
        hist_tables(lohi[(lohi.di < dix[H]) & (lohi.di >= lo7i)], os.path.join(a.work, "hist7", f"H={H}"))
        log("hist7", H)
    os.makedirs(os.path.join(a.work, "lag7"), exist_ok=True)
    for D in [d for d in dates if d < first_test]:
        X = lohi[lohi.di == dix[D]]
        C.pooled_stats(X.seg.to_numpy(np.int64) * 24 + X.cutoff_hour_ist.to_numpy(np.int64), X.travel_time_lower_s.to_numpy(), X.travel_time_upper_s.to_numpy(), (0.5,)).rename(columns={"key": "segh", "q50": "lag7_segh_q50", "n": "lag7_n"}).to_parquet(os.path.join(a.work, "lag7", f"D={D}.parquet"), index=False)
    log("done")


if __name__ == "__main__":
    main()
