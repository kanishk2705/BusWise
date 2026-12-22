"""Mutation check for the Phase 1.3B validation checks (tests/arrivals/checks_1_3b.py).

Loads one bucket's delivered event and exception rows into memory, confirms the unmodified copy passes, then injects
one fault at a time into an in-memory copy and confirms the checks fail with the expected message. Delivered files are
only read. Writes a JSON report.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "arrivals"))
import checks_1_3b as C  # noqa: E402


def case(name, fn, expect_fail, text=None):
    try:
        fn()
        got, msg = "pass", None
    except AssertionError as e:
        got, msg = "fail", str(e)[:240]
    ok = (got == ("fail" if expect_fail else "pass")) and (not expect_fail or text is None or text in (msg or ""))
    print(("OK   " if ok else "BAD  ") + name + " -> " + got + (f": {msg}" if msg else ""))
    return {"case": name, "expected": "fail" if expect_fail else "pass", "got": got, "message": msg, "detected_as_expected": ok}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["p13b", "p13a", "p13a-work", "inventory", "gtfs", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--bucket", type=int, default=5)
    a = ap.parse_args()
    ctx = C.load_context(a.p13a, a.p13a_work, a.inventory, a.gtfs)
    keys = C.point_keys(ctx, a.bucket)
    E0 = pd.read_parquet(os.path.join(a.p13b, "evidence", f"events_b{a.bucket:02d}.parquet"))
    X0 = pd.read_parquet(os.path.join(a.p13b, "evidence", f"exceptions_b{a.bucket:02d}.parquet"))
    R = []

    def ev(mut):
        E = E0.copy()
        mut(E)
        return lambda: C.check_events(E, ctx, keys)

    def first(E, cat, extra=None):
        q = E.evidence_category == cat
        if extra is not None:
            q &= extra(E)
        return E.index[q][0]

    R.append(case("control: unmodified events", lambda: C.check_events(E0, ctx, keys), False))
    R.append(case("control: unmodified exceptions", lambda: C.check_exceptions(X0), False))

    def dup(E):
        E.loc[len(E)] = E.loc[first(E, "strong_arrival")]
    R.append(case("duplicate event row", ev(lambda E: dup(E)), True, "duplicate"))

    def dup_slot(E):
        i = first(E, "passage_only")
        row = E.loc[i].copy()
        row["event_id"] = row["event_id"] + "x"
        E.loc[len(E)] = row
    R.append(case("second event for the same run and stop (new id)", ev(dup_slot), True, "duplicate event for the same run"))

    def swap(E):
        i = first(E, "strong_arrival")
        E.loc[i, ["arrival_lower_ts", "arrival_upper_ts"]] = E.loc[i, ["arrival_upper_ts", "arrival_lower_ts"]].to_numpy()
    R.append(case("arrival bounds reversed", ev(swap), True, "arrival_lower_ts not before"))

    def dep_before_arr(E):
        i = first(E, "strong_arrival", lambda E: E.departure_lower_ts.notna())
        E.loc[i, "departure_lower_ts"] = E.loc[i, "arrival_upper_ts"] - 1
    R.append(case("departure before arrival", ev(dep_before_arr), True))

    def shifted(E):
        i = first(E, "strong_arrival")
        E.loc[i, "arrival_upper_ts"] = E.loc[i, "arrival_upper_ts"] + 7
        E.loc[i, "event_ts_repr"] = (E.loc[i, "arrival_lower_ts"] + E.loc[i, "arrival_upper_ts"]) / 2
    R.append(case("arrival bound shifted 7 s off any observation (fabricated time)", ev(shifted), True, "not an observation"))

    def outside_run(E):
        i = first(E, "passage_only")
        E.loc[i, "passage_upper_ts"] = E.loc[i, "passage_upper_ts"] + 10 * 86400
    R.append(case("passage bound outside its run (run boundary crossed)", ev(outside_run), True, "outside its run"))

    def repr_not_mid(E):
        i = first(E, "moderate_arrival")
        E.loc[i, "event_ts_repr"] = E.loc[i, "arrival_upper_ts"]
    R.append(case("representative time replaced by an exact bound", ev(repr_not_mid), True, "event_ts_repr is not"))

    def wrong_stop(E):
        i = first(E, "strong_arrival")
        others = E.gtfs_stop_id[E.gtfs_stop_id != E.loc[i, "gtfs_stop_id"]]
        E.loc[i, "gtfs_stop_id"] = others.iloc[0]
    R.append(case("wrong GTFS stop ID", ev(wrong_stop), True, "gtfs_stop_id differs"))

    def wrong_pattern(E):
        i = first(E, "strong_arrival")
        r = E.loc[i, "route_id"]
        other = ctx["S"].reset_index()
        other = other[other.route_id != r].pattern_id.iloc[0]
        E.loc[i, "pattern_id"] = other
    R.append(case("event moved to another route's pattern (opposite direction)", ev(wrong_pattern), True, "pattern belongs to another route"))

    def heading(E):
        i = first(E, "passage_only")
        E.loc[i, "heading_diff_deg"] = 175.0
    R.append(case("bus heading against the route (direction mismatch)", ev(heading), True, "direction mismatch"))

    def passage_as_arrival(E):
        i = first(E, "passage_only")
        E.loc[i, "evidence_category"] = "strong_arrival"
    R.append(case("passage relabelled strong arrival (unsupported)", ev(passage_as_arrival), True, "strong arrival without"))

    def single_obs_strong(E):
        i = first(E, "moderate_arrival", lambda E: E.evidence_item_kind == "slow_point")
        E.loc[i, "evidence_category"] = "strong_arrival"
    R.append(case("single slow observation relabelled strong arrival", ev(single_obs_strong), True, "strong arrival without"))

    def far_strong(E):
        i = first(E, "strong_arrival")
        E.loc[i, "along_offset_m"] = 75.0
    R.append(case("strong arrival 75 m from the stop", ev(far_strong), True, "outside the stop zone"))

    def wide_strong(E):
        i = first(E, "moderate_arrival", lambda E: E.evidence_item_kind == "episode")
        E.loc[i, "evidence_category"] = "strong_arrival"
    R.append(case("wide-interval arrival relabelled strong", ev(wide_strong), True, "wider than max_bound_interval_s"))

    def passage_with_arrival(E):
        i = first(E, "passage_only")
        E.loc[i, "arrival_lower_ts"] = E.loc[i, "passage_lower_ts"]
        E.loc[i, "arrival_upper_ts"] = E.loc[i, "passage_upper_ts"]
    R.append(case("arrival time attached to a passage", ev(passage_with_arrival), True, "passage carries an arrival"))

    def deferred(E):
        inv = ctx["inv"]
        d = inv[(inv.coordinate_decision == "defer") & inv.proposed_lat.notna()].index
        i = E.index[E.gtfs_stop_id.astype(str).isin(d)][0]
        E.loc[i, "stop_working_lat"] = inv.loc[str(E.loc[i, "gtfs_stop_id"]), "proposed_lat"]
    R.append(case("deferred stop given its proposed (unapproved) coordinate", ev(deferred), True, "approved inventory"))

    def live_only(E):
        i = first(E, "passage_only")
        lo = sorted(ctx["live_only"])[0]
        E.loc[i, "route_id"] = lo
    R.append(case("event on a live-only route ID", ev(live_only), True, "without a GTFS stop sequence"))

    def episode_two_stops(E):
        a = first(E, "strong_arrival")
        r = E.loc[a, "run"]
        b = E.index[(E.run == r) & (E.evidence_category == "passage_only")][0]
        for c in ["evidence_category", "arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts", "evidence_item_kind",
                  "evidence_item_zone", "n_supporting_obs", "event_ts_kind", "event_ts_repr", "dwell_min_s", "along_offset_m", "min_dist_to_stop_m",
                  "freeflow_context", "arrival_censored", "passage_lower_ts", "passage_upper_ts"]:
            E.loc[b, c] = E.loc[a, c]
    R.append(case("one stationary episode copied to a second stop of the run", ev(episode_two_stops), True, "two stops"))

    def order_swap(E):
        p = E[E.evidence_category == "passage_only"]
        r = p.run.value_counts()
        r = r[r >= 3].index[0]
        q = p[p.run == r].sort_values("scheduled_order")
        i, j = q.index[0], q.index[-1]
        for c in ["passage_lower_ts", "passage_upper_ts"]:
            E.loc[i, c], E.loc[j, c] = E.loc[j, c], E.loc[i, c]
        for k in (i, j):
            E.loc[k, "event_ts_repr"] = (E.loc[k, "passage_lower_ts"] + E.loc[k, "passage_upper_ts"]) / 2
    R.append(case("two passages of a run swapped in time (later stop observed before an earlier one)", ev(order_swap), True, "order violation"))

    def exc(mut):
        X = X0.copy()
        mut(X)
        return lambda: C.check_exceptions(X)

    def fabricate(X):
        i = X.index[X.exception_type == "no_observed_passage"][0]
        X.loc[i, "arrival_upper_ts"] = 1.8e9
    R.append(case("arrival time filled in for an unobserved visit", exc(fabricate), True, "unobserved/excluded visit carries"))

    def repr_exc(X):
        i = X.index[X.exception_type == "insufficient_gps_evidence"][0]
        X.loc[i, "event_ts_repr"] = 1.8e9
    R.append(case("representative time on an insufficient-evidence visit", exc(repr_exc), True, "representative event time"))

    ok = all(r["detected_as_expected"] for r in R)
    json.dump({"bucket": a.bucket, "event_rows": len(E0), "exception_rows": len(X0), "all_as_expected": ok, "cases": R}, open(a.out, "w"), indent=1)
    print(f"\n{sum(r['detected_as_expected'] for r in R)}/{len(R)} cases as expected")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
