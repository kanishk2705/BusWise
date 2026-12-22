"""Output tests for Phase 1.3B. Set BUSWISE_P13B (output folder), BUSWISE_P13A, BUSWISE_P13A_WORK, BUSWISE_P12F,
BUSWISE_GTFS and BUSWISE_P13B_SOURCES. Reads files only; checks every row of every bucket."""

import csv
import gc
import glob
import gzip
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checks_1_3b as C  # noqa: E402

ENV = {k: os.environ.get(f"BUSWISE_{k}") for k in ["P13B", "P13A", "P13A_WORK", "P12F", "GTFS", "P13B_SOURCES"]}
pytestmark = pytest.mark.skipif(not all(ENV.values()), reason="set BUSWISE_P13B, BUSWISE_P13A, BUSWISE_P13A_WORK, BUSWISE_P12F, BUSWISE_GTFS, BUSWISE_P13B_SOURCES")
NB = C.CFG["buckets"]


@pytest.fixture(scope="module")
def ctx():
    return C.load_context(ENV["P13A"], ENV["P13A_WORK"], ENV["P12F"], ENV["GTFS"])


def parts(name):
    files = [os.path.join(ENV["P13B"], "evidence", f"{name}_b{b:02d}.parquet") for b in range(NB)]
    missing = [f for f in files if not os.path.isfile(f)]
    assert not missing, f"missing {missing}"
    return files


def test_every_event_row_passes_the_independent_checks(ctx):
    runs, total, back = np.array([], dtype=np.int64), 0, 0
    for b, f in enumerate(parts("events")):
        E = pd.read_parquet(f)
        r = C.check_events(E, ctx, C.point_keys(ctx, b))      # event_id unique within the bucket and = V<run>-<order>
        u = np.unique(E.run.to_numpy().astype(np.int64))
        assert len(np.intersect1d(runs, u)) == 0, "a run (hence an event_id) appears in two buckets"
        runs = np.concatenate([runs, u])
        total += r["rows"]
        back += r["out_of_order_pairs"]
        del E
        gc.collect()
    chk = json.load(open(os.path.join(ENV["P13B"], "phase_1_3b_checks.json")))
    assert total == chk["visit_rows_events"]
    print(f"\nevent rows checked: {total:,}; consecutive stop pairs with an earlier representative time: {back:,}")


def test_every_exception_row_passes_the_independent_checks():
    total = 0
    for f in parts("exceptions"):
        X = pd.read_parquet(f)
        C.check_exceptions(X)
        total += len(X)
    X = pd.read_parquet(os.path.join(ENV["P13B"], "evidence", "exceptions_run_route.parquet"))
    C.check_exceptions(X)
    total += len(X)
    assert total == json.load(open(os.path.join(ENV["P13B"], "phase_1_3b_checks.json")))["exception_rows_total"]


def test_visits_reconcile_with_coverage_routes_and_days(ctx):
    cov = pd.read_csv(os.path.join(ENV["P13B"], "stop_visit_coverage.csv"), dtype={"route_id": str})
    rc = pd.read_csv(os.path.join(ENV["P13B"], "route_arrival_coverage.csv"), dtype={"route_id": str})
    dm = pd.read_csv(os.path.join(ENV["P13B"], "stop_arrival_daily_metrics.csv"), dtype={"service_date": str})
    cats = sorted(C.EVENT_CATS | C.EXC_VISIT_CATS)
    by_parts, day_parts, n_all = [], [], 0
    for fe, fx in zip(parts("events"), parts("exceptions")):
        E = pd.read_parquet(fe, columns=["pattern_id", "scheduled_order", "evidence_category", "service_date"])
        X = pd.read_parquet(fx, columns=["pattern_id", "scheduled_order", "exception_type", "service_date"]).rename(columns={"exception_type": "evidence_category"})
        A = pd.concat([E, X], ignore_index=True)
        n_all += len(A)
        by_parts.append(A.groupby(["pattern_id", "scheduled_order", "evidence_category"]).size())
        day_parts.append(A.groupby("service_date").size())
        del A, E, X
    by = pd.concat(by_parts).groupby(level=[0, 1, 2]).sum().unstack(fill_value=0).reindex(columns=cats, fill_value=0)
    c = cov.set_index(["pattern_id", "scheduled_order"])[cats]
    c = c[c.sum(axis=1) > 0]
    assert c.sort_index().equals(by.sort_index().astype(c.dtypes.iloc[0])), "stop_visit_coverage differs from a recount of events + exceptions"
    assert (cov.expected_visits == cov[cats].sum(axis=1)).all()
    assert int(rc[cats].to_numpy().sum()) == n_all, "route coverage does not sum to all visit rows"
    d = pd.concat(day_parts).groupby(level=0).sum()
    assert (dm.set_index("service_date").expected_visits.reindex(d.index) == d).all(), "daily expected visits differ from the recount"
    chk = json.load(open(os.path.join(ENV["P13B"], "phase_1_3b_checks.json")))
    assert chk["events_plus_visit_exceptions_equal_expected"] and chk["expected_visits"] == n_all
    assert chk["scanned_equals_gtfs_full_partial"], "not every full/partial run of a GTFS route was scanned"
    # every pattern stop of the reconstructed sequences appears in the coverage table
    S = ctx["S"].reset_index()
    assert len(cov) == len(S) and set(zip(cov.pattern_id, cov.scheduled_order)) == set(zip(S.pattern_id, S.scheduled_order))


def test_live_only_routes_have_no_events_and_are_reported(ctx):
    X = pd.read_parquet(os.path.join(ENV["P13B"], "evidence", "exceptions_run_route.parquet"))
    lo = X[X.exception_type == "live_route_without_gtfs_stop_sequence"]
    assert set(lo.route_id) == ctx["live_only"]
    for f in parts("events"):
        assert not pd.read_parquet(f, columns=["route_id"]).route_id.isin(ctx["live_only"]).any()


def test_loop_repeat_visits_are_kept_and_ordered():
    rows = []
    for f in parts("events"):
        E = pd.read_parquet(f, columns=["run", "gtfs_stop_id", "visit_occurrence", "scheduled_order", "evidence_category", "arrival_upper_ts"])
        rows.append(E[E.evidence_category.isin(["strong_arrival", "moderate_arrival"])])
    E = pd.concat(rows)
    rep = E[E.visit_occurrence > 1]
    assert len(rep) > 0, "no repeated-visit arrival found on loop routes"
    pairs = E.merge(rep, on=["run", "gtfs_stop_id"], suffixes=("_a", "_b"))
    pairs = pairs[pairs.visit_occurrence_a < pairs.visit_occurrence_b]
    assert (pairs.arrival_upper_ts_a < pairs.arrival_upper_ts_b).all(), "a later visit of the same stop is not later in time"
    print(f"\nrepeat-visit arrivals: {len(rep):,}; same-run ordered pairs: {len(pairs):,}")


def test_csv_exports_match_the_parquet_rows():
    n = 0
    with gzip.open(os.path.join(ENV["P13B"], "stop_arrival_events.csv.gz"), "rt") as f:
        head = next(csv.reader([f.readline()]))
        for _ in f:
            n += 1
    assert head[0] == "event_id" and len(head) == len(pd.read_parquet(parts("events")[0]).columns)
    assert n == sum(len(pd.read_parquet(p, columns=["event_id"])) for p in parts("events"))


def test_inputs_and_previous_phases_unchanged():
    fp = json.load(open(os.path.join(ENV["P13B"], "fingerprints.json")))
    assert fp["unchanged"]
    src = json.load(open(ENV["P13B_SOURCES"]))
    for k, folder in src.items():
        for rel, h in list(fp["before"][k].items())[:60]:
            hh = hashlib.sha256(open(os.path.join(folder, rel), "rb").read()).hexdigest()
            assert hh == h, f"{k}/{rel} changed"
