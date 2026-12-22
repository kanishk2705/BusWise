"""Independent validation checks for the Phase 1.3B event dataset.

Imports nothing from scripts/arrivals: every rule is re-stated here from phase_1_3b_config.json and checked against
the delivered rows, the Phase 1.3A stop sequences and runs, the approved Phase 1.2F inventory and the raw run
observations (Phase 1.3A segmentation files). Each check raises AssertionError with a message naming the rule.
Used by tests/arrivals/test_phase_1_3b_outputs.py and scripts/audit/phase_1_3b_mutations.py.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = json.load(open(os.path.join(ROOT, "scripts", "arrivals", "phase_1_3b_config.json")))
EVENT_CATS = {"strong_arrival", "moderate_arrival", "departure_only", "passage_only"}
EXC_VISIT_CATS = {"ambiguous_stop_or_traffic", "ambiguous_stop_association", "ambiguous_pattern", "insufficient_gps_evidence",
                  "no_observed_passage", "invalid_or_excluded"}
BOUNDS = ["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts", "passage_lower_ts", "passage_upper_ts"]


def load_context(p13a, p13a_work, inventory, gtfs):
    S = pd.read_csv(os.path.join(p13a, "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str}, float_precision="round_trip")
    REC = pd.read_csv(os.path.join(p13a, "route_id_reconciliation.csv"), dtype=str)
    RR = pd.read_parquet(os.path.join(p13a, "evidence", "route_runs.parquet"), columns=["run", "route_id", "vehicle_id", "trip_id", "date", "run_class", "t0", "t1"])
    inv = pd.read_csv(inventory, dtype={"gtfs_stop_id": str}, float_precision="round_trip").set_index("gtfs_stop_id")
    routes = set(pd.read_csv(os.path.join(gtfs, "routes.txt"), dtype=str).route_id)
    S = S[["pattern_id", "scheduled_order", "route_id", "gtfs_stop_id", "stop_sequence", "visit_occurrence", "route_order_status"]]
    inv = inv[["working_lat", "working_lon", "official_lat", "official_lon", "coordinate_decision", "proposed_lat", "proposed_lon"]]
    return dict(S=S.set_index(["pattern_id", "scheduled_order"]), RR=RR.set_index("run"), inv=inv, routes=routes,
                live_only=set(REC[REC.match_status == "unmatched_live_only"].live_route_id), p13a_work=p13a_work)


def point_keys(ctx, bucket):
    """Sorted run*1e10+ts keys of every observation of the bucket's runs (Phase 1.3A segmentation)."""
    ks = []
    for f in sorted(glob.glob(os.path.join(ctx["p13a_work"], "segments", f"b{bucket:02d}_*.parquet"))):
        g = pd.read_parquet(f, columns=["run", "ts"])
        ks.append(g.run.to_numpy().astype(np.int64) * 10_000_000_000 + g.ts.to_numpy().astype(np.int64))
    return np.sort(np.concatenate(ks))


def _is_obs(keys, run, ts):
    k = run.astype(np.int64) * 10_000_000_000 + ts.astype(np.int64)
    pos = np.clip(np.searchsorted(keys, k), 0, len(keys) - 1)
    return keys[pos] == k


def check_events(E, ctx, keys=None):
    """All rules on the event rows of one bucket. Returns counts checked."""
    Z, T, Pz = CFG["stop_zone"], CFG["timing"], CFG["passage"]
    assert set(E.evidence_category) <= EVENT_CATS, f"unknown event category {set(E.evidence_category) - EVENT_CATS}"
    # unique IDs and one row per (run, pattern stop)
    assert E.event_id.notna().all() and E.event_id.is_unique, "duplicate or empty event_id"
    assert not E.duplicated(["run", "pattern_id", "scheduled_order"]).any(), "duplicate event for the same run and pattern stop"
    assert (E.event_id == "V" + E.run.astype(str) + "-" + E.scheduled_order.astype(int).map("{:03d}".format)).all(), "event_id does not encode run and stop order"
    # references
    S, RR, inv = ctx["S"], ctx["RR"], ctx["inv"]
    assert E.route_id.isin(ctx["routes"]).all() and not E.route_id.isin(ctx["live_only"]).any(), "event on a route without a GTFS stop sequence"
    assert (E.pattern_id.str.split("|").str[0] == E.route_id).all(), "pattern belongs to another route (direction/route merge)"
    key = pd.MultiIndex.from_arrays([E.pattern_id, E.scheduled_order.astype(int)])
    assert key.isin(S.index).all(), "pattern stop not in the Phase 1.3A stop sequences"
    s = S.loc[key]
    assert (s.gtfs_stop_id.to_numpy() == E.gtfs_stop_id.astype(str).to_numpy()).all(), "gtfs_stop_id differs from the pattern's stop at that order"
    assert (s.stop_sequence.to_numpy() == E.stop_sequence.to_numpy()).all(), "stop_sequence differs from GTFS"
    assert (s.visit_occurrence.to_numpy() == E.visit_occurrence.to_numpy()).all(), "visit_occurrence differs"
    assert (s.route_order_status.to_numpy() == "in_order").all(), "event on a stop not placed in order on the reference"
    assert E.run.isin(RR.index).all(), "unknown run"
    r = RR.loc[E.run]
    assert (r.route_id.to_numpy() == E.route_id.to_numpy()).all(), "run belongs to another route"
    assert (r.vehicle_id.to_numpy() == E.vehicle_id.to_numpy()).all() and (r.trip_id.to_numpy() == E.trip_id.to_numpy()).all(), "vehicle/trip differ from the run"
    assert (r.date.to_numpy() == E.service_date.to_numpy()).all(), "service date differs from the run"
    assert r.run_class.isin(CFG["inputs"]["run_classes"]).all(), "event from a run class that is not scanned"
    # working coordinates = approved inventory; deferred stops use official coordinates
    iv = inv.loc[E.gtfs_stop_id.astype(str)]
    assert (iv.working_lat.to_numpy() == E.stop_working_lat.to_numpy()).all() and (iv.working_lon.to_numpy() == E.stop_working_lon.to_numpy()).all(), "stop coordinates differ from the approved inventory"
    dfr = (iv.coordinate_decision == "defer").to_numpy()
    assert (E.stop_working_lat.to_numpy()[dfr] == iv.official_lat.to_numpy()[dfr]).all(), "deferred stop not at its official coordinate"
    # time bounds
    for lo, hi in [("arrival_lower_ts", "arrival_upper_ts"), ("departure_lower_ts", "departure_upper_ts"), ("passage_lower_ts", "passage_upper_ts")]:
        both = E[lo].notna() & E[hi].notna()
        assert (E.loc[both, lo] < E.loc[both, hi]).all(), f"{lo} not before {hi}"
    ad = E.arrival_upper_ts.notna() & E.departure_lower_ts.notna()
    assert (E.loc[ad, "arrival_upper_ts"] <= E.loc[ad, "departure_lower_ts"]).all(), "departure before arrival"
    for c in BOUNDS:
        v = E[c].notna()
        assert ((E.loc[v, c] >= r.t0.to_numpy()[v.to_numpy()]) & (E.loc[v, c] <= r.t1.to_numpy()[v.to_numpy()])).all(), f"{c} outside its run (run boundary crossed)"
        if keys is not None:
            assert _is_obs(keys, E.run[v].to_numpy(), E.loc[v, c].to_numpy()).all(), f"{c} is not an observation of the same run (fabricated or shifted time)"
    kind = E.event_ts_kind
    for k, lo, hi in [("arrival_interval_midpoint", "arrival_lower_ts", "arrival_upper_ts"), ("departure_interval_midpoint", "departure_lower_ts", "departure_upper_ts"),
                      ("passage_interval_midpoint", "passage_lower_ts", "passage_upper_ts")]:
        q = kind == k
        assert (E.loc[q, "event_ts_repr"] == (E.loc[q, lo] + E.loc[q, hi]) / 2).all(), f"event_ts_repr is not the {k}"
    assert E.event_ts_repr.notna().all() and E.event_ts_kind.isin(["arrival_interval_midpoint", "departure_interval_midpoint", "passage_interval_midpoint"]).all(), "event without a bounded representative time"
    # direction: the bus moves the way of the route where the event's observation lies on the route
    hdiff = E.heading_diff_deg
    assert (hdiff[hdiff.notna()] <= 90.0 + 1e-6).all(), "event observed with the bus heading against the route (direction mismatch)"
    assert E.lateral_offset_m.dropna().map(np.isfinite).all() and (E.lateral_offset_m.dropna() <= 100.0 + 1e-6).all(), "event observation off the route (lateral offset)"
    # classification rules (predeclared), re-checked from the row's own evidence
    cat = E.evidence_category
    st = E[cat == "strong_arrival"]
    tm = st.is_terminal.astype(bool)
    assert (st.evidence_item_kind == "episode").all() and (st.evidence_item_zone == "inner").all() and (st.n_supporting_obs >= 2).all(), "strong arrival without a stationary episode at the stop"
    assert (st.along_offset_m.abs() <= Z["inner_along_m"]).all() and (st.min_dist_to_stop_m <= Z["inner_dist_m"]).all(), "strong arrival outside the stop zone"
    assert ((st.arrival_upper_ts - st.arrival_lower_ts) <= T["max_bound_interval_s"]).all(), "strong arrival with an interval wider than max_bound_interval_s"
    assert (st.freeflow_context.astype(bool) | tm).all(), "strong arrival without free-flow context at a non-terminal stop"
    assert ((st.dwell_min_s <= T["max_intermediate_dwell_s"]) | tm).all(), "strong arrival with a long intermediate dwell"
    assert (st.arrival_censored.fillna("") == "").all(), "strong arrival with a censored arrival"
    mo = E[cat == "moderate_arrival"]
    assert (mo.evidence_item_zone == "inner").all() and mo.evidence_item_kind.isin(["episode", "slow_point"]).all(), "moderate arrival without stop-zone evidence"
    assert (mo.along_offset_m.abs() <= Z["inner_along_m"]).all() and mo.arrival_lower_ts.notna().all(), "moderate arrival outside the stop zone or unbounded"
    assert (mo.freeflow_context.astype(bool) | mo.is_terminal.astype(bool)).all(), "moderate arrival without free-flow context"
    do = E[cat == "departure_only"]
    assert (do.arrival_censored == "left_censored_run_start").all() and do.arrival_lower_ts.isna().all() and do.departure_upper_ts.notna().all(), "departure_only without a censored arrival and bounded departure"
    pa = E[cat == "passage_only"]
    assert pa.arrival_lower_ts.isna().all() and pa.arrival_upper_ts.isna().all() and pa.departure_lower_ts.isna().all(), "passage carries an arrival or departure label"
    assert ((pa.passage_upper_ts - pa.passage_lower_ts) <= Pz["max_bracket_gap_s"]).all(), "passage bracket wider than max_bracket_gap_s"
    assert (pa.min_dist_to_stop_m <= Pz["near_dist_m"]).all(), "passage without an observation near the stop"
    # one stationary episode -> at most one stop (per run)
    ep = E[E.evidence_category.isin(["strong_arrival", "moderate_arrival", "departure_only"]) & (E.evidence_item_kind == "episode")]
    assert not ep.duplicated(["run", "departure_lower_ts", "arrival_upper_ts"]).any(), "one stationary episode assigned to two stops"
    # chronological order along the run: a later stop's event interval never lies entirely before an earlier stop's
    o = E.sort_values(["run", "scheduled_order"])
    same = o.run.to_numpy()[1:] == o.run.to_numpy()[:-1]
    lo = o[["arrival_lower_ts", "departure_lower_ts", "passage_lower_ts", "arrival_upper_ts", "passage_upper_ts"]].min(axis=1).to_numpy()
    hi = o[["arrival_upper_ts", "departure_upper_ts", "passage_upper_ts", "departure_lower_ts", "arrival_lower_ts"]].max(axis=1).to_numpy()
    strict = (hi[1:] < lo[:-1]) & same
    assert not strict.any(), f"{int(strict.sum())} later stops observed entirely before an earlier stop of the same run (order violation)"
    back = (np.diff(o.event_ts_repr.to_numpy()) < 0) & same
    return {"rows": len(E), "out_of_order_pairs": int(back.sum())}


def check_exceptions(X):
    assert set(X.exception_type[X.exception_level == "visit"]) <= EXC_VISIT_CATS, "unknown exception category"
    assert X.event_ts_repr.isna().all() and (X.event_ts_kind.fillna("") == "").all(), "exception row carries a representative event time"
    nolab = X.exception_type.isin(["no_observed_passage", "invalid_or_excluded", "ambiguous_pattern"])
    for c in BOUNDS[:4]:
        assert X.loc[nolab, c].isna().all(), f"unobserved/excluded visit carries {c}"
    ins = X.exception_type == "insufficient_gps_evidence"
    assert X.loc[ins, "arrival_lower_ts"].isna().all(), "insufficient-evidence visit carries an arrival bound"
    v = X[X.exception_level == "visit"]
    assert v.visit_id.is_unique, "duplicate visit_id in exceptions"
    return {"rows": len(X)}
