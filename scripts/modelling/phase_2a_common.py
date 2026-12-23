"""Phase 2A shared helpers: loading, segment keys, past-only interval-median tables, interval metrics.

Nothing here reads a row's own label to build that row's inputs; see phase_2a_features.py for the availability rules."""
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
IST = 19800

TARGET_COLS = ["travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "non_positive_lower", "quality_tier",
               "run", "vehicle_id", "service_date", "route_id", "pattern_id", "run_class", "route_confidence",
               "from_scheduled_order", "to_scheduled_order", "segment_length_m",
               "cutoff_ts", "cutoff_hour_ist", "cutoff_weekday", "label_available_ts"]
CATS = ["quality_tier", "vehicle_id", "service_date", "route_id", "pattern_id", "run_class", "route_confidence"]


def load_cfg(path=None):
    return json.load(open(path or os.path.join(HERE, "phase_2a_config.json")))


def date_range(a, b):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(a, b, freq="D")]


def partition_of(cfg):
    s = cfg["split"]
    m = {}
    for name in ("train", "validation", "test_in_period", "test_post_gap"):
        for d in date_range(*s[name]):
            m[d] = name
    return m


def load_targets(p13c, p13a):
    """Passage-to-passage targets (row id = row position in the Phase 1.3C parquet) with deterministic segment codes
    and the static pattern length. String columns stay dictionary-encoded to fit in memory."""
    T = pq.read_table(os.path.join(p13c, "stop_to_stop_passage_travel_times.parquet"), columns=TARGET_COLS, read_dictionary=CATS).to_pandas()
    T["rid"] = np.arange(len(T), dtype=np.int64)
    for c in CATS:
        T[c] = T[c].cat.set_categories(sorted(T[c].cat.categories))
    seq = pd.read_csv(os.path.join(p13a, "reconstructed_stop_sequences.csv"), usecols=["pattern_id", "scheduled_order"], dtype={"pattern_id": str})
    nst = seq.groupby("pattern_id").scheduled_order.max()
    T["pattern_n_stops"] = T.pattern_id.map(nst).astype("float64")
    # deterministic segment code: rank of (pattern_id sorted, from_scheduled_order)
    key = T.pattern_id.cat.codes.to_numpy(np.int64) * 10000 + T.from_scheduled_order.to_numpy(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    T["seg"] = inv.astype(np.int64)
    T["route_code"] = T.route_id.cat.codes.astype(np.int32)
    T["min_of_day"] = (((T.cutoff_ts + IST) % 86400) // 60).astype(np.int32)
    T["daytype"] = np.select([T.cutoff_weekday.to_numpy() == 6, T.cutoff_weekday.to_numpy() == 5], [2, 1], 0).astype(np.int8)
    T["mid_c"] = (np.maximum(T.travel_time_lower_s.to_numpy(), 0.0) + T.travel_time_upper_s.to_numpy()) / 2.0
    return T


def pooled_stats(keys, lo, up, quantiles=(0.25, 0.5, 0.75)):
    """Per key: interval median (and other quantiles) of the pooled lower and upper bounds, and the number of intervals.

    The median of the pooled bounds minimises the summed distance from a constant to the group's intervals."""
    k = np.concatenate([keys, keys]).astype(np.int64)
    v = np.concatenate([lo, up]).astype(np.float64)
    o = np.lexsort((v, k))
    k, v = k[o], v[o]
    uk, start, cnt = np.unique(k, return_index=True, return_counts=True)
    out = {"key": uk, "n": (cnt // 2).astype(np.int64)}
    for q in quantiles:
        pos = q * (cnt - 1)
        f = np.floor(pos).astype(np.int64)
        c = np.minimum(f + 1, cnt - 1)
        w = pos - f
        out[f"q{int(q * 100):02d}"] = v[start + f] * (1 - w) + v[start + c] * w
    return pd.DataFrame(out)


def interval_metrics(pred, lower, upper):
    """Primary interval metrics and secondary midpoint metrics. lower <= 0 rows are covered whenever pred <= upper."""
    pred = np.asarray(pred, np.float64)
    lower = np.asarray(lower, np.float64)
    upper = np.asarray(upper, np.float64)
    viol = np.maximum(np.maximum(lower - pred, 0.0), pred - upper)
    cov = viol == 0
    mid = (lower + upper) / 2.0
    err = pred - mid
    n = len(pred)
    return {"n": int(n), "coverage": float(cov.mean()) if n else np.nan,
            "mean_violation_s": float(viol.mean()) if n else np.nan,
            "median_violation_s": float(np.median(viol)) if n else np.nan,
            "p90_violation_s": float(np.quantile(viol, 0.9)) if n else np.nan,
            "n_outside": int((~cov).sum()),
            "mean_violation_outside_s": float(viol[~cov].mean()) if (~cov).any() else 0.0,
            "share_below_lower": float((pred < lower).mean()) if n else np.nan,
            "share_above_upper": float((pred > upper).mean()) if n else np.nan,
            "mae_vs_midpoint_s": float(np.abs(err).mean()) if n else np.nan,
            "rmse_vs_midpoint_s": float(np.sqrt((err ** 2).mean())) if n else np.nan}


def violation(pred, lower, upper):
    return np.maximum(np.maximum(lower - pred, 0.0), pred - upper)
