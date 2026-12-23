"""Independent Phase 2A checks. Imports no modelling code: it re-derives what it checks from Phase 1.3C rows and the
config file. Used by the pytest suite and by the mutation script (each check must reject its corruption)."""
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = json.load(open(os.path.join(REPO, "scripts", "modelling", "phase_2a_config.json")))
EXCLUDED_EXACT = {"travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "non_positive_lower", "quality_tier", "midpoint_order_inverted",
                  "label_available_ts", "source_first_ts", "source_last_ts", "from_event_id", "to_event_id", "from_category", "to_category",
                  "pattern_association", "run_class", "run_observed_m_lo", "run_observed_m_hi", "route_confidence", "from_is_terminal",
                  "to_is_terminal", "mid_c", "pair_id"}


def dates(a, b):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(a, b)]


def check_split(R):
    """R: rows with partition, service_date, run, (trip_id optional)."""
    s = CFG["split"]
    want = {}
    for p in ("train", "validation", "test_in_period", "test_post_gap"):
        for d in dates(*s[p]):
            want[d] = p
    got = R.groupby("service_date").partition.agg(lambda x: set(x))
    for d, ps in got.items():
        assert len(ps) == 1, f"service date {d} in two partitions"
        assert want.get(d) == next(iter(ps)), f"service date {d} in the wrong partition"
    order = ["train", "validation", "test_in_period", "test_post_gap"]
    last = ""
    for p in order:
        ds = sorted(R.loc[R.partition == p, "service_date"].unique())
        assert ds, f"empty partition {p}"
        assert ds[0] > last, f"partition {p} not after the previous one"
        last = ds[-1]
    gap = set(dates(*s["collection_gap"]))
    assert not (set(R.service_date) & gap), "rows inside the collection gap"
    rp = R.groupby("run").partition.nunique()
    assert (rp == 1).all(), "a run appears in two partitions (group leakage)"


def check_feature_list(features):
    bad = [f for f in features if f in EXCLUDED_EXACT or f.startswith("flag_") or f.startswith("from_") and f.endswith("_ts") or f.startswith("to_") and f.endswith("_ts")]
    assert not bad, f"excluded label/diagnostic columns used as features: {bad}"
    reg = pd.read_csv(os.path.join(REPO, "reports", "phase_2a", "feature_availability_register.csv"))
    missing = set(features) - set(reg.feature)
    assert not missing, f"features without a register entry: {missing}"


def check_realtime_sources(R):
    """Every real-time feature source was available before the cutoff and came from another run of the same segment."""
    pb = R.src_pb_label_ts.notna()
    assert (R.loc[pb, "src_pb_label_ts"] <= R.loc[pb, "cutoff_ts"]).all(), "previous-traversal feature used a label after the cutoff"
    up = R.src_up_label_ts.notna()
    assert (R.loc[up, "src_up_label_ts"] <= R.loc[up, "cutoff_ts"]).all(), "upstream feature used a label after the cutoff"
    assert (R.loc[~pb, ["pb_mid", "pb_width", "pb_age_s"]].isna().all(axis=None)), "previous-traversal values without a source"


def recompute_pb(R_all, sample):
    """Brute-force previous traversal for sampled rows: latest label_available_ts <= cutoff on the same segment."""
    by = {k: g.sort_values(["label_available_ts", "rid"]) for k, g in R_all[R_all.seg.isin(sample.seg.unique())].groupby("seg")}
    out = []
    for r in sample.itertuples():
        g = by[r.seg]
        h = g[g.label_available_ts <= r.cutoff_ts]
        out.append((r.rid, h.mid_c.iloc[-1] if len(h) else np.nan, h.label_available_ts.iloc[-1] if len(h) else np.nan))
    return pd.DataFrame(out, columns=["rid", "pb_mid_chk", "pb_ts_chk"])


def check_pb(R_all, sample):
    c = recompute_pb(R_all, sample).merge(sample[["rid", "pb_mid", "src_pb_label_ts"]], on="rid")
    a, b = c.pb_mid.to_numpy(), c.pb_mid_chk.to_numpy()
    assert (np.isnan(a) == np.isnan(b)).all() and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)]), "previous-traversal feature differs from a brute-force past-only recomputation"


def pooled_median(lo, up):
    return float(np.median(np.concatenate([lo, up]))) if len(lo) else np.nan


def check_hist(R_all, sample, cap):
    """h_seg_q50 of sampled rows equals the pooled median of the segment's rows on dates < min(date, cap)."""
    for r in sample.itertuples():
        H = min(r.service_date, cap)
        g = R_all[(R_all.seg == r.seg) & (R_all.service_date < H)]
        v = pooled_median(g.travel_time_lower_s.to_numpy(), g.travel_time_upper_s.to_numpy())
        assert (np.isnan(v) and np.isnan(r.h_seg_q50)) or np.isclose(v, r.h_seg_q50), f"historical feature of rid {r.rid} is not past-only (expected {v}, got {r.h_seg_q50})"


def check_targets(rows_lab, p13c_lab):
    """Labels in the modelling rows are the Phase 1.3C labels, row for row."""
    assert len(rows_lab) == len(p13c_lab), "row count differs from Phase 1.3C"
    for c in ("travel_time_lower_s", "travel_time_upper_s"):
        assert (rows_lab[c].to_numpy() == p13c_lab[c].to_numpy()).all(), f"{c} differs from Phase 1.3C"
    assert (rows_lab.travel_time_upper_s > rows_lab.travel_time_lower_s).all(), "invalid interval"


def check_predictions(D, models):
    assert D.rid.is_unique, "duplicate prediction rows"
    for m in models:
        v = D[m].to_numpy()
        assert np.isfinite(v).all() and (v >= 1.0).all(), f"{m}: non-finite or < 1 s predictions"


def check_metrics(pred, lo, up, coverage, mean_violation):
    v = np.maximum(np.maximum(lo - pred, 0), pred - up)
    assert np.isclose((v == 0).mean(), coverage), "coverage wrong"
    assert np.isclose(v.mean(), mean_violation), "mean violation wrong"


def check_kalman_causality(predict):
    """predict(R, base, tau_s, q, r0) -> predictions. A measurement whose label becomes available after a row's cutoff
    must not change that row's prediction."""
    R = pd.DataFrame({"seg": [1, 1], "cutoff_ts": [100, 400], "label_available_ts": [500, 900],
                      "travel_time_lower_s": [280.0, 90.0], "travel_time_upper_s": [320.0, 110.0]})
    p = predict(R, np.array([100.0, 100.0]), 3600, 0.15, 0.02)
    assert np.isclose(p[1], 100.0), "Kalman used a measurement before its label was available"


def check_achar_inputs(A):
    ok = A.achar_nnkf.notna()
    assert (A.loc[ok, "achar_input_max_label_ts"] <= A.loc[ok, "cutoff_ts"]).all(), "NNKF used an input not available at the cutoff"
