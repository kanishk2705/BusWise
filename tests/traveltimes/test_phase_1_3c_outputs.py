"""Output tests for Phase 1.3C. Set BUSWISE_P13C (output folder), BUSWISE_P13B and BUSWISE_P13C_SOURCES.
Checks every target row against the Phase 1.3B rows, bucket by bucket."""

import gc
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checks_1_3c as C  # noqa: E402

ENV = {k: os.environ.get(f"BUSWISE_{k}") for k in ["P13C", "P13B", "P13C_SOURCES"]}
pytestmark = pytest.mark.skipif(not all(ENV.values()), reason="set BUSWISE_P13C, BUSWISE_P13B, BUSWISE_P13C_SOURCES")
NB = C.CFG["buckets"]
FILES = {"arrival_to_arrival": "stop_to_stop_arrival_travel_times.parquet", "passage_to_passage": "stop_to_stop_passage_travel_times.parquet"}


@pytest.fixture(scope="module")
def groups():
    return {k: C.bucket_row_groups(os.path.join(ENV["P13C"], f), ENV["P13B"], NB) for k, f in FILES.items()} | \
           {"dwell": C.bucket_row_groups(os.path.join(ENV["P13C"], "stop_dwell_intervals.parquet"), ENV["P13B"], NB)}


def test_schemas_are_stable_and_hold_no_undeclared_feature():
    for f in FILES.values():
        C.check_schema(os.path.join(ENV["P13C"], f))


def test_every_target_row_and_reconciliation(groups):
    chk = json.load(open(os.path.join(ENV["P13C"], "phase_1_3c_checks.json")))
    tot = {"arrival": 0, "passage": 0, "dwell": 0, "consecutive": 0, "adjacent": 0, "dwell_candidates": 0}
    status = pd.Series(dtype="int64")
    for b in range(NB):
        V = C.visits(ENV["P13B"], b)
        exp = C.expected_pairs(V)
        n = {}
        ids = []
        for kind, f in FILES.items():
            pf = pq.ParquetFile(os.path.join(ENV["P13C"], f))
            T = pf.read_row_groups(groups[kind][b]).to_pandas() if groups[kind][b] else pd.DataFrame(columns=list(C.PAIR_SCHEMA))
            n[kind] = C.check_pairs(T, V, kind) if len(T) else 0
            ids.append(T.pair_id.to_numpy())
            del T
        pf = pq.ParquetFile(os.path.join(ENV["P13C"], "stop_dwell_intervals.parquet"))
        D = pf.read_row_groups(groups["dwell"][b]).to_pandas() if groups["dwell"][b] else None
        nd = C.check_dwell(D, V) if D is not None else 0
        X = pd.read_parquet(os.path.join(ENV["P13C"], "evidence", f"exception_pairs_b{b:02d}.parquet"))
        assert n["arrival_to_arrival"] == exp["arrival"] and n["passage_to_passage"] == exp["passage"], f"bucket {b}: target counts differ from an independent recount"
        got_status = X.pair_status.value_counts().to_dict()
        assert got_status == exp["status"], f"bucket {b}: exception statuses differ from an independent recount"
        allids = np.concatenate(ids + [X.pair_id.to_numpy()])
        assert len(allids) == len(np.unique(allids)) == exp["adjacent"], f"bucket {b}: a pair is missing, duplicated or both a target and an exception"
        assert set(allids) == set(exp["pair_ids"])
        tot["arrival"] += n["arrival_to_arrival"]; tot["passage"] += n["passage_to_passage"]; tot["dwell"] += nd
        tot["consecutive"] += exp["consecutive"]; tot["adjacent"] += exp["adjacent"]; tot["dwell_candidates"] += exp["dwell_candidates"]
        status = status.add(pd.Series(got_status), fill_value=0)
        del V, X, D
        gc.collect()
    w = chk["waterfall"]
    assert (w["arrival_targets"], w["passage_targets"], w["dwell_targets"]) == (tot["arrival"], tot["passage"], tot["dwell"])
    assert (w["consecutive_stop_pairs"], w["adjacent_visit_pairs"], w["dwell_candidate_visits"]) == (tot["consecutive"], tot["adjacent"], tot["dwell_candidates"])
    assert chk["consecutive_pairs_reconcile"]
    print(f"\nchecked: arrival {tot['arrival']:,}, passage {tot['passage']:,}, dwell {tot['dwell']:,}, consecutive pairs {tot['consecutive']:,}, adjacent pairs {tot['adjacent']:,}")


def test_coverage_and_summary_tables_reconcile():
    chk = json.load(open(os.path.join(ENV["P13C"], "phase_1_3c_checks.json")))
    cov = pd.read_csv(os.path.join(ENV["P13C"], "travel_time_coverage_by_stop_pair.csv"), dtype={"route_id": str})
    rc = pd.read_csv(os.path.join(ENV["P13C"], "travel_time_coverage_by_route.csv"), dtype={"route_id": str})
    ex = pd.read_csv(os.path.join(ENV["P13C"], "travel_time_exceptions.csv"), dtype={"route_id": str})
    qs = pd.read_csv(os.path.join(ENV["P13C"], "travel_time_quality_summary.csv"))
    w = chk["waterfall"]
    assert cov.candidate_pairs.sum() == w["consecutive_stop_pairs"] == rc.candidate_pairs.sum()
    arr_cols = [c for c in cov.columns if c.startswith("arr_") and c[4:] in ("strong_arrival_interval", "moderate_arrival_interval", "overlapping_or_non_positive_bounds")]
    pas_cols = [c for c in cov.columns if c.startswith("pas_") and c[4:] in ("passage_interval", "overlapping_or_non_positive_bounds")]
    exc_cols = [c for c in cov.columns if c.startswith("exc_")]
    assert (cov[arr_cols].sum(axis=1) + cov[pas_cols].sum(axis=1) + cov[exc_cols].sum(axis=1) == cov.candidate_pairs).all(), "a stop pair's targets + exceptions differ from its candidate pairs"
    assert ex.pairs.sum() == w["adjacent_visit_pairs"] - w["arrival_targets"] - w["passage_targets"]
    t = qs[qs.target_type != "no_target"]
    assert t[t.target_type == "arrival_to_arrival"]["count"].sum() == w["arrival_targets"]
    assert t[t.target_type == "passage_to_passage"]["count"].sum() == w["passage_targets"]
    assert t[t.target_type == "dwell"]["count"].sum() == w["dwell_targets"]
    assert (qs.share == (qs["count"] / qs.denominator).round(6)).all()


def test_no_timetable_or_midpoint_columns():
    for f in list(FILES.values()) + ["stop_dwell_intervals.parquet"]:
        names = pq.ParquetFile(os.path.join(ENV["P13C"], f)).schema_arrow.names
        assert not [n for n in names if "sched" in n and "order" not in n], "timetable-derived column present"
        assert not [n for n in names if "repr" in n or "midpoint_s" in n], "midpoint-based column present"


def test_inputs_and_previous_phases_unchanged():
    fp = json.load(open(os.path.join(ENV["P13C"], "fingerprints.json")))
    assert fp["unchanged"]
    src = json.load(open(ENV["P13C_SOURCES"]))
    for k, folder in src.items():
        for rel, h in list(fp["before"][k].items())[:40]:
            assert hashlib.sha256(open(os.path.join(folder, rel), "rb").read()).hexdigest() == h, f"{k}/{rel} changed"
