"""Independent validation checks for Phase 1.3C. Imports nothing from scripts/traveltimes: every rule is restated
from phase_1_3c_config.json and checked against the Phase 1.3B visit rows (events + visit-level exceptions)."""

import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = json.load(open(os.path.join(ROOT, "scripts", "traveltimes", "phase_1_3c_config.json")))
ARR = {"strong_arrival", "moderate_arrival"}
SRC = ["run", "vehicle_id", "trip_id", "service_date", "route_id", "pattern_id", "scheduled_order", "gtfs_stop_id", "stop_sequence", "visit_occurrence",
       "arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts", "passage_lower_ts", "passage_upper_ts", "evidence_last_ts"]
PAIR_SCHEMA = {"pair_id": "string", "target_type": "string", "quality_group": "string", "quality_tier": "string", "travel_time_lower_s": "double",
               "travel_time_upper_s": "double", "interval_width_s": "double", "non_positive_lower": "bool", "flag_implausibly_fast": "bool",
               "flag_very_slow": "bool", "flag_outlier": "bool", "midpoint_order_inverted": "bool", "from_event_id": "string", "to_event_id": "string",
               "from_category": "string", "to_category": "string", "from_lower_ts": "double", "from_upper_ts": "double", "to_lower_ts": "double",
               "to_upper_ts": "double", "run": "int64", "vehicle_id": "string", "trip_id": "string", "service_date": "string", "route_id": "string",
               "route_short_name": "string", "pattern_id": "string", "pattern_association": "string", "run_class": "string", "run_observed_m_lo": "double",
               "run_observed_m_hi": "double", "from_scheduled_order": "int64", "to_scheduled_order": "int64", "from_gtfs_stop_id": "string",
               "to_gtfs_stop_id": "string", "from_stop_sequence": "int64", "to_stop_sequence": "int64", "from_visit_occurrence": "int64",
               "to_visit_occurrence": "int64", "from_is_terminal": "bool", "to_is_terminal": "bool", "segment_length_m": "double",
               "route_confidence": "string", "cutoff_ts": "int64", "cutoff_hour_ist": "int64", "cutoff_weekday": "int64", "label_available_ts": "int64",
               "source_first_ts": "int64", "source_last_ts": "int64"}
# roles: everything that is not a label, provenance, quality or flag column must be knowable at the cutoff
LABEL = {"travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "non_positive_lower", "quality_group", "quality_tier", "flag_implausibly_fast",
         "flag_very_slow", "flag_outlier", "midpoint_order_inverted", "target_type", "pair_id"}
PROVENANCE = {"from_event_id", "to_event_id", "from_category", "to_category", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts",
              "label_available_ts", "source_first_ts", "source_last_ts", "run_observed_m_lo", "run_observed_m_hi", "pattern_association", "run_class",
              "route_confidence", "from_is_terminal", "to_is_terminal"}


def visits(p13b, b):
    E = pd.read_parquet(os.path.join(p13b, "evidence", f"events_b{b:02d}.parquet"), columns=["event_id", "evidence_category", "event_ts_repr"] + SRC)
    X = pd.read_parquet(os.path.join(p13b, "evidence", f"exceptions_b{b:02d}.parquet"), columns=["visit_id", "exception_type", "event_ts_repr"] + SRC)
    E = E.rename(columns={"event_id": "vid", "evidence_category": "cat"})
    X = X.rename(columns={"visit_id": "vid", "exception_type": "cat"})
    return pd.concat([E, X], ignore_index=True).set_index("vid")


def bucket_row_groups(path, p13b, nb):
    """Map each row group of a target parquet to its Phase 1.3B bucket (row groups never mix buckets)."""
    run_bucket = {}
    for b in range(nb):
        for f in ("events", "exceptions"):
            for r in pd.read_parquet(os.path.join(p13b, "evidence", f"{f}_b{b:02d}.parquet"), columns=["run"]).run.unique():
                run_bucket[int(r)] = b
    pf = pq.ParquetFile(path)
    out = {b: [] for b in range(nb)}
    for g in range(pf.num_row_groups):
        runs = pf.read_row_group(g, columns=["run"]).column("run").to_numpy()
        if len(runs) == 0:
            continue
        bs = {run_bucket[int(r)] for r in np.unique(runs)}
        assert len(bs) == 1, "a row group mixes buckets"
        out[bs.pop()].append(g)
    return out


def check_schema(path):
    s = pq.ParquetFile(path).schema_arrow
    got = {f.name: str(f.type) for f in s}
    assert got == PAIR_SCHEMA, f"schema differs: {set(got.items()) ^ set(PAIR_SCHEMA.items())}"
    ctx = set(CFG["prediction_cutoff"]["context_columns_available_at_cutoff"])
    other = set(got) - LABEL - PROVENANCE
    assert other == ctx, f"columns that are neither label/provenance nor declared available at the cutoff: {sorted(other - ctx)}; missing {sorted(ctx - other)}"


def check_pairs(T, V, kind):
    """All target rows of one bucket against that bucket's Phase 1.3B visit rows."""
    t = CFG["targets"][kind]
    lo_c, hi_c = ("arrival_lower_ts", "arrival_upper_ts") if kind == "arrival_to_arrival" else ("passage_lower_ts", "passage_upper_ts")
    assert (T.target_type == kind).all()
    assert T.pair_id.is_unique, "duplicate target pair_id"
    assert not T.duplicated(["run", "from_scheduled_order"]).any(), "two targets for the same run and stop pair"
    enc = np.array([f"P{r}-{x:03d}-{y:03d}" for r, x, y in zip(T.run.to_numpy(np.int64), T.from_scheduled_order.to_numpy(np.int64), T.to_scheduled_order.to_numpy(np.int64))], dtype=object)
    assert (T.pair_id.to_numpy(dtype=object) == enc).all(), "pair_id does not encode run and stops"
    assert T.from_event_id.isin(V.index).all() and T.to_event_id.isin(V.index).all(), "source event id not in Phase 1.3B"
    a, b = V.loc[T.from_event_id], V.loc[T.to_event_id]
    for c in ["run", "vehicle_id", "trip_id", "service_date", "route_id", "pattern_id"]:
        assert (a[c].to_numpy() == T[c].to_numpy()).all() and (b[c].to_numpy() == T[c].to_numpy()).all(), f"endpoint {c} differs (wrong run or pairing)"
    assert (T.pattern_id.str.split("|").str[0] == T.route_id).all(), "pattern of another route (opposite direction)"
    assert (b.scheduled_order.to_numpy() == a.scheduled_order.to_numpy() + CFG["pairing"]["consecutive_order_step"]).all(), "stops not consecutive in pattern order"
    for side, s in (("from", a), ("to", b)):
        assert (s.scheduled_order.to_numpy() == T[f"{side}_scheduled_order"].to_numpy()).all(), f"{side}_scheduled_order differs"
        assert (s.gtfs_stop_id.to_numpy() == T[f"{side}_gtfs_stop_id"].to_numpy()).all(), f"{side}_gtfs_stop_id differs"
        assert (s.stop_sequence.to_numpy() == T[f"{side}_stop_sequence"].to_numpy()).all(), f"{side}_stop_sequence differs"
        assert (s.visit_occurrence.to_numpy() == T[f"{side}_visit_occurrence"].to_numpy()).all(), f"{side}_visit_occurrence differs"
        assert s.cat.isin(t["endpoint_categories"]).all() and (s.cat.to_numpy() == T[f"{side}_category"].to_numpy()).all(), "endpoint category not allowed for this target (excluded visit promoted)"
    assert (a[lo_c].to_numpy() == T.from_lower_ts.to_numpy()).all() and (a[hi_c].to_numpy() == T.from_upper_ts.to_numpy()).all(), "from bounds differ from Phase 1.3B"
    assert (b[lo_c].to_numpy() == T.to_lower_ts.to_numpy()).all() and (b[hi_c].to_numpy() == T.to_upper_ts.to_numpy()).all(), "to bounds differ from Phase 1.3B"
    lo = b[lo_c].to_numpy() - a[hi_c].to_numpy()
    hi = b[hi_c].to_numpy() - a[lo_c].to_numpy()
    assert (T.travel_time_lower_s.to_numpy() == lo).all() and (T.travel_time_upper_s.to_numpy() == hi).all(), "interval arithmetic wrong"
    assert (T.interval_width_s.to_numpy() == hi - lo).all() and (T.travel_time_upper_s > T.travel_time_lower_s).all(), "invalid interval bounds"
    assert (T.non_positive_lower.to_numpy() == (lo <= 0)).all(), "overlap flag wrong"
    exp_tier = np.where(lo <= 0, "overlapping_or_non_positive_bounds",
                        np.where(T.quality_group == "strong_strong", "strong_arrival_interval", "moderate_arrival_interval") if kind == "arrival_to_arrival" else "passage_interval")
    assert (T.quality_tier.to_numpy() == exp_tier).all(), "quality tier wrong"
    if kind == "arrival_to_arrival":
        ns = (a.cat.to_numpy() == "strong_arrival").astype(int) + (b.cat.to_numpy() == "strong_arrival").astype(int)
        assert (T.quality_group.to_numpy() == np.select([ns == 2, ns == 1], ["strong_strong", "strong_moderate"], "moderate_moderate")).all(), "quality group wrong"
    mid_a, mid_b = (a[lo_c].to_numpy() + a[hi_c].to_numpy()) / 2, (b[lo_c].to_numpy() + b[hi_c].to_numpy()) / 2
    assert not np.isclose(T.travel_time_lower_s.to_numpy(), mid_b - mid_a).all() or len(T) == 0, "targets equal midpoint differences"
    assert (T.midpoint_order_inverted.to_numpy() == (b.event_ts_repr.to_numpy() < a.event_ts_repr.to_numpy())).all(), "midpoint inversion flag wrong"
    # leakage: the cutoff is the earliest bound, the label becomes known only afterwards, context is derived from the cutoff
    assert (T.cutoff_ts.to_numpy() == a[lo_c].to_numpy()).all(), "cutoff is not the from-stop lower bound"
    bnd = T[["from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts"]].to_numpy(np.float64)
    assert (T.source_first_ts.to_numpy() == np.round(bnd.min(axis=1))).all() and (T.source_last_ts.to_numpy() == np.round(bnd.max(axis=1))).all(), "source timestamps are not the bound extremes"
    assert (T.label_available_ts >= T.source_last_ts).all() and (T.source_last_ts > T.cutoff_ts).all(), "label timestamps before the cutoff"
    # The to-stop's LOWER bound can precede the cutoff only when the two endpoint intervals overlap with the to-stop
    # starting first (Phase 1.3B midpoint-inverted pairs). That observation is label evidence, never a feature, and such a
    # row must carry a non-positive lower bound and the inversion flag.
    early = (T.source_first_ts < T.cutoff_ts).to_numpy()
    assert (T.non_positive_lower.to_numpy()[early]).all() and (T.midpoint_order_inverted.to_numpy()[early]).all(), "label timestamps before the cutoff"
    lab = np.fmax(np.fmax(a.evidence_last_ts.to_numpy(), b.evidence_last_ts.to_numpy()), np.fmax(b[hi_c].to_numpy(), a[hi_c].to_numpy()))
    assert (T.label_available_ts.to_numpy() == np.round(lab)).all(), "label_available_ts wrong"
    loc = pd.to_datetime(T.cutoff_ts.astype("int64") + 19800, unit="s")
    assert (loc.dt.hour.to_numpy() == T.cutoff_hour_ist.to_numpy()).all() and (loc.dt.weekday.to_numpy() == T.cutoff_weekday.to_numpy()).all(), "context time not derived from the cutoff"
    return len(T)


def check_dwell(D, V):
    assert D.visit_id.is_unique, "duplicate dwell row"
    assert D.visit_id.isin(V.index).all(), "dwell visit not in Phase 1.3B"
    s = V.loc[D.visit_id]
    assert s.cat.isin(ARR).all() and (s.cat.to_numpy() == D.category.to_numpy()).all(), "dwell from a non-arrival visit"
    for c in ["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts"]:
        assert (s[c].to_numpy() == D[c].to_numpy()).all(), f"dwell {c} differs from Phase 1.3B"
    lo = s.departure_lower_ts.to_numpy() - s.arrival_upper_ts.to_numpy()
    hi = s.departure_upper_ts.to_numpy() - s.arrival_lower_ts.to_numpy()
    assert (D.dwell_lower_s.to_numpy() == lo).all() and (D.dwell_upper_s.to_numpy() == hi).all(), "dwell arithmetic wrong"
    assert (D.dwell_upper_s > D.dwell_lower_s).all() and (D.dwell_lower_s >= 0).all(), "invalid dwell bounds"
    assert (D.zero_lower_bound.to_numpy() == (lo <= 0)).all(), "zero-lower flag wrong"
    assert (D.cutoff_ts.to_numpy() == s.arrival_lower_ts.to_numpy()).all() and (D.label_available_ts >= D.source_last_ts).all(), "dwell cutoff/label time wrong"
    return len(D)


def expected_pairs(V):
    """Independent recount of adjacent visits of each run, with the status rule restated from the config."""
    v = V.reset_index().sort_values(["run", "scheduled_order"])
    same = v.run.to_numpy()[1:] == v.run.to_numpy()[:-1]
    a, b = v.iloc[:-1][same], v.iloc[1:][same]
    step = b.scheduled_order.to_numpy() - a.scheduled_order.to_numpy()
    ca, cb = a.cat.to_numpy(), b.cat.to_numpy()
    arr = (step == 1) & np.isin(ca, list(ARR)) & np.isin(cb, list(ARR))
    pas = (step == 1) & (ca == "passage_only") & (cb == "passage_only")
    m, order = CFG["pair_status_priority"]["map"], CFG["pair_status_priority"]["order"]
    rk = {s: i for i, s in enumerate(order)}

    def st(x, y, k):
        if k > 1:
            return "skipped_stop_not_bridged"
        sx, sy = m.get(x, ""), m.get(y, "")
        if not sx and not sy:
            return m["arrival_vs_passage"]
        return sx if rk.get(sx, 99) <= rk.get(sy, 99) else sy

    rest = ~(arr | pas)
    status = pd.Series([st(x, y, k) for x, y, k in zip(ca[rest], cb[rest], step[rest])]).value_counts()
    return {"adjacent": int(len(a)), "consecutive": int((step == 1).sum()), "arrival": int(arr.sum()), "passage": int(pas.sum()),
            "dwell_candidates": int(np.isin(v.cat, list(ARR)).sum()), "status": status.to_dict(),
            "pair_ids": np.array([f"P{r}-{x:03d}-{y:03d}" for r, x, y in zip(a.run.to_numpy(np.int64), a.scheduled_order.to_numpy(np.int64), b.scheduled_order.to_numpy(np.int64))], dtype=object)}
