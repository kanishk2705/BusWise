"""Synthetic edge cases for Phase 1.3C pairing and interval arithmetic (no data files needed)."""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "traveltimes"))
import phase_1_3c as T  # noqa: E402

CFG = json.load(open(os.path.join(ROOT, "scripts", "traveltimes", "phase_1_3c_config.json")))
NAN = np.nan


def visit(run, order, cat, arr=(NAN, NAN), dep=(NAN, NAN), pas=(NAN, NAN), m=None, stop=None, occ=1, pattern="R|p", repr_=None):
    lo = [v for v in (arr[0], pas[0], dep[0]) if not pd.isna(v)]
    hi = [v for v in (arr[1], pas[1], dep[1]) if not pd.isna(v)]
    return {"visit_id": f"V{run}-{order:03d}", "category": cat, "run": run, "vehicle_id": f"bus{run}", "trip_id": f"t{run}", "service_date": "2026-11-20",
            "route_id": pattern.split("|")[0], "run_class": "full_trip", "pattern_id": pattern, "pattern_association": "unique", "scheduled_order": order,
            "stop_sequence": order - 1, "gtfs_stop_id": stop or f"S{order}", "visit_occurrence": occ, "is_terminal": False,
            "stop_measure_m": m if m is not None else 500.0 * order, "route_confidence": "high",
            "arrival_lower_ts": arr[0], "arrival_upper_ts": arr[1], "departure_lower_ts": dep[0], "departure_upper_ts": dep[1],
            "passage_lower_ts": pas[0], "passage_upper_ts": pas[1], "evidence_first_ts": (min(lo) - 60) if lo else NAN,
            "evidence_last_ts": (max(hi) + 60) if hi else NAN,
            "event_ts_repr": repr_ if repr_ is not None else ((arr[0] + arr[1]) / 2 if not pd.isna(arr[0]) else ((pas[0] + pas[1]) / 2 if not pd.isna(pas[0]) else NAN))}


def run_all(rows):
    V = pd.DataFrame(rows).sort_values(["run", "scheduled_order"]).reset_index(drop=True)
    ext = pd.DataFrame({"m_lo": [0.0], "m_hi": [1e5]}, index=pd.Index(sorted(V.run.unique()), name="run")).reindex(sorted(V.run.unique())).fillna({"m_lo": 0.0, "m_hi": 1e5})
    P, A, B = T.build_pairs(V, CFG, pd.Series({"R": "R1UP"}), ext)
    TA, TP, done = T.pair_targets(P, A, B, CFG)
    X = T.pair_status(P, done, CFG)
    return P, TA, TP, X


def test_arrival_interval_arithmetic_and_groups():
    rows = [visit(1, 1, "strong_arrival", arr=(100, 130), dep=(160, 190)), visit(1, 2, "moderate_arrival", arr=(220, 250), dep=(250, 280)),
            visit(1, 3, "strong_arrival", arr=(400, 433), dep=(466, 499))]
    P, TA, TP, X = run_all(rows)
    a = TA.set_index("from_scheduled_order")
    assert a.loc[1, "travel_time_lower_s"] == 220 - 130 and a.loc[1, "travel_time_upper_s"] == 250 - 100
    assert a.loc[1, "quality_group"] == "strong_moderate" and a.loc[1, "quality_tier"] == "moderate_arrival_interval"
    assert a.loc[2, "travel_time_lower_s"] == 400 - 250 and a.loc[2, "travel_time_upper_s"] == 433 - 220
    assert a.loc[1, "from_event_id"] == "V1-001" and a.loc[1, "to_event_id"] == "V1-002"
    assert len(TP) == 0 and len(X) == 0


def test_strong_strong_tier_and_overlap_flag():
    rows = [visit(1, 1, "strong_arrival", arr=(100, 130), dep=(160, 190)), visit(1, 2, "strong_arrival", arr=(220, 250), dep=(280, 300)),
            visit(2, 1, "passage_only", pas=(100, 133)), visit(2, 2, "passage_only", pas=(100, 133))]      # same bracket: overlap
    P, TA, TP, X = run_all(rows)
    assert TA.quality_tier.iloc[0] == "strong_arrival_interval"
    p = TP.iloc[0]
    assert p.travel_time_lower_s == 100 - 133 and p.non_positive_lower and p.quality_tier == "overlapping_or_non_positive_bounds"
    assert p.travel_time_upper_s == 133 - 100                        # kept, not replaced by a midpoint


def test_skipped_stop_is_never_bridged():
    rows = [visit(1, 1, "passage_only", pas=(100, 133)), visit(1, 3, "passage_only", pas=(200, 233))]   # order 2 missing
    P, TA, TP, X = run_all(rows)
    assert len(TP) == 0 and X.pair_status.tolist() == ["skipped_stop_not_bridged"]


def test_mixed_event_types_and_departure_only_give_no_target():
    rows = [visit(1, 1, "departure_only", dep=(100, 130)), visit(1, 2, "strong_arrival", arr=(200, 230), dep=(260, 290)),
            visit(1, 3, "passage_only", pas=(330, 363))]
    P, TA, TP, X = run_all(rows)
    assert len(TA) == 0 and len(TP) == 0
    assert X.set_index("from_scheduled_order").pair_status.to_dict() == {1: "missing_endpoint_evidence", 2: "endpoint_type_mismatch"}


def test_status_priority_worst_endpoint_wins():
    rows = [visit(1, 1, "invalid_or_excluded"), visit(1, 2, "ambiguous_stop_or_traffic"), visit(1, 3, "insufficient_gps_evidence"),
            visit(1, 4, "no_observed_passage"), visit(1, 5, "passage_only", pas=(500, 530))]
    P, TA, TP, X = run_all(rows)
    assert X.set_index("from_scheduled_order").pair_status.to_dict() == {
        1: "invalid_route_or_order_association", 2: "ambiguous_endpoint_association", 3: "insufficient_gps_evidence", 4: "insufficient_gps_evidence"}


def test_runs_never_pair_with_each_other_and_loops_stay_distinct():
    rows = [visit(1, 1, "passage_only", pas=(100, 133)), visit(2, 2, "passage_only", pas=(150, 183)),
            visit(3, 1, "strong_arrival", arr=(100, 130), dep=(160, 190), stop="X", occ=1),
            visit(3, 2, "strong_arrival", arr=(300, 330), dep=(360, 390), stop="Y"),
            visit(3, 3, "strong_arrival", arr=(600, 630), dep=(660, 690), stop="X", occ=2)]
    P, TA, TP, X = run_all(rows)
    assert len(TP) == 0 and set(P.run) == {3}                         # runs 1 and 2 are never paired
    assert TA.to_visit_occurrence.tolist() == [1, 2] and TA.from_visit_occurrence.tolist() == [1, 1]
    assert TA.to_gtfs_stop_id.tolist() == ["Y", "X"]


def test_midpoint_inversion_is_only_flagged_and_bounds_overlap():
    # B's midpoint earlier than A's, with overlapping intervals -> lower bound <= 0, kept and flagged
    rows = [visit(1, 1, "moderate_arrival", arr=(100, 200), dep=(200, 230)), visit(1, 2, "moderate_arrival", arr=(110, 150), dep=(150, 180))]
    P, TA, TP, X = run_all(rows)
    t = TA.iloc[0]
    assert t.midpoint_order_inverted and t.non_positive_lower and t.quality_tier == "overlapping_or_non_positive_bounds"
    assert t.travel_time_lower_s == 110 - 200 and t.travel_time_upper_s == 150 - 100


def test_cutoff_and_label_time():
    rows = [visit(1, 1, "passage_only", pas=(1000, 1033)), visit(1, 2, "passage_only", pas=(1066, 1099))]
    P, TA, TP, X = run_all(rows)
    t = TP.iloc[0]
    assert t.cutoff_ts == 1000 and t.label_available_ts >= t.source_last_ts >= t.cutoff_ts
    assert t.source_first_ts == 1000 and t.source_last_ts == 1099


def test_speed_flags_use_the_whole_interval():
    rows = [visit(1, 1, "passage_only", pas=(100, 110), m=0.0), visit(1, 2, "passage_only", pas=(120, 130), m=1000.0),     # 1 km in 10-30 s
            visit(2, 1, "passage_only", pas=(100, 110), m=0.0), visit(2, 2, "passage_only", pas=(3000, 3010), m=100.0)]       # 100 m in ~48 min
    P, TA, TP, X = run_all(rows)
    a = TP.set_index("run")
    assert a.loc[1, "flag_implausibly_fast"] and not a.loc[1, "flag_very_slow"]
    assert a.loc[2, "flag_very_slow"] and not a.loc[2, "flag_implausibly_fast"]
