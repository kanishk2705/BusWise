"""Mutation check for the Phase 1.3C validation checks (tests/traveltimes/checks_1_3c.py).

Loads one bucket's delivered targets into memory, confirms the unmodified copy passes, then injects one fault at a time
into an in-memory copy and confirms the checks fail with the expected message. Delivered files are only read.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "traveltimes"))
import checks_1_3c as C  # noqa: E402


def case(name, fn, expect_fail, text=None):
    try:
        fn()
        got, msg = "pass", None
    except AssertionError as e:
        got, msg = "fail", str(e)[:200]
    ok = (got == ("fail" if expect_fail else "pass")) and (not expect_fail or text is None or text in (msg or ""))
    print(("OK   " if ok else "BAD  ") + name + " -> " + got + (f": {msg}" if msg else ""))
    return {"case": name, "expected": "fail" if expect_fail else "pass", "got": got, "message": msg, "detected_as_expected": ok}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p13c", required=True)
    ap.add_argument("--p13b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bucket", type=int, default=5)
    a = ap.parse_args()
    b = a.bucket
    V = C.visits(a.p13b, b)
    rg = {k: C.bucket_row_groups(os.path.join(a.p13c, f), a.p13b, C.CFG["buckets"])[b] for k, f in
          [("arrival", "stop_to_stop_arrival_travel_times.parquet"), ("passage", "stop_to_stop_passage_travel_times.parquet")]}
    TA0 = pq.ParquetFile(os.path.join(a.p13c, "stop_to_stop_arrival_travel_times.parquet")).read_row_groups(rg["arrival"]).to_pandas()
    TP0 = pq.ParquetFile(os.path.join(a.p13c, "stop_to_stop_passage_travel_times.parquet")).read_row_groups(rg["passage"]).to_pandas()
    R = []

    def arr(mut):
        T = TA0.copy()
        mut(T)
        return lambda: C.check_pairs(T, V, "arrival_to_arrival")

    def pas(mut):
        T = TP0.copy()
        mut(T)
        return lambda: C.check_pairs(T, V, "passage_to_passage")

    R.append(case("control: unmodified arrival targets", lambda: C.check_pairs(TA0, V, "arrival_to_arrival"), False))
    R.append(case("control: unmodified passage targets", lambda: C.check_pairs(TP0, V, "passage_to_passage"), False))

    def dup(T):
        T.loc[len(T)] = T.iloc[0]
    R.append(case("duplicate target row", pas(dup), True, "duplicate"))

    def wrong_order(T):
        i = T.index[0]
        # point the target at a non-consecutive stop of the same run (the stop after next)
        r, o = T.loc[i, "run"], T.loc[i, "to_scheduled_order"]
        v = V[(V.run == r) & (V.scheduled_order == o + 1)]
        T.loc[i, "to_event_id"] = v.index[0]
        T.loc[i, "to_scheduled_order"] = o + 1
    R.append(case("pair skips a stop (wrong stop order)", pas(wrong_order), True))

    def wrong_run(T):
        i = T.index[0]
        # change the run AND re-encode pair_id consistently, so only the endpoint-run check can catch it
        r = int(T.run[T.run != T.loc[i, "run"]].iloc[0])
        T.loc[i, "run"] = r
        T.loc[i, "pair_id"] = f"P{r}-{int(T.loc[i, 'from_scheduled_order']):03d}-{int(T.loc[i, 'to_scheduled_order']):03d}"
    R.append(case("wrong run ID on a target", pas(wrong_run), True, "differs"))

    def opposite(T):
        i = T.index[0]
        other = V[(V.route_id != T.loc[i, "route_id"]) & (V.cat == "passage_only")].iloc[0]
        T.loc[i, "to_event_id"] = V[(V.route_id != T.loc[i, "route_id"]) & (V.cat == "passage_only")].index[0]
    R.append(case("endpoint taken from another route's pattern (opposite direction)", pas(opposite), True, "differs"))

    def arith(T):
        T.loc[T.index[0], "travel_time_lower_s"] += 1
    R.append(case("interval arithmetic off by 1 s", pas(arith), True, "arithmetic"))

    def swap(T):
        i = T.index[T.travel_time_lower_s > 0][0]
        T.loc[i, ["travel_time_lower_s", "travel_time_upper_s"]] = T.loc[i, ["travel_time_upper_s", "travel_time_lower_s"]].to_numpy()
    R.append(case("invalid interval (lower > upper)", pas(swap), True))

    def midpoint(T):
        lo = (V.loc[T.to_event_id, "passage_lower_ts"].to_numpy() + V.loc[T.to_event_id, "passage_upper_ts"].to_numpy()) / 2 - \
             (V.loc[T.from_event_id, "passage_lower_ts"].to_numpy() + V.loc[T.from_event_id, "passage_upper_ts"].to_numpy()) / 2
        T["travel_time_lower_s"] = lo
        T["travel_time_upper_s"] = lo
    R.append(case("targets replaced by midpoint differences", pas(midpoint), True))

    def overlap_flag(T):
        i = T.index[T.non_positive_lower][0]
        T.loc[i, "non_positive_lower"] = False
        T.loc[i, "quality_tier"] = "passage_interval"
    R.append(case("overlapping interval not flagged", pas(overlap_flag), True, "overlap flag"))

    def leak_cutoff(T):
        T["cutoff_ts"] = T.to_lower_ts.astype("int64")
    R.append(case("cutoff moved to the to-stop observation (future information)", pas(leak_cutoff), True, "cutoff"))

    def leak_context(T):
        loc = pd.to_datetime(T.to_upper_ts.astype("int64") + 19800, unit="s")
        T["cutoff_hour_ist"] = loc.dt.hour.to_numpy()
    R.append(case("time-of-day context computed from the to-stop time (future)", pas(leak_context), True, "context time"))

    def leak_label_time(T):
        T["label_available_ts"] = T.cutoff_ts
    R.append(case("label claimed available at the cutoff", pas(leak_label_time), True, "label"))

    def early_evidence(T):
        # a positive, non-inverted row whose to-stop evidence is claimed to start before the cutoff
        i = T.index[(~T.non_positive_lower) & (~T.midpoint_order_inverted)][0]
        T.loc[i, "to_lower_ts"] = T.loc[i, "cutoff_ts"] - 10
        T.loc[i, "source_first_ts"] = T.loc[i, "cutoff_ts"] - 10
    R.append(case("to-stop evidence before the cutoff on a positive row", pas(early_evidence), True))

    def promote(T):
        i = T.index[0]
        r = T.loc[i, "run"]
        bad = V[(V.run == r) & (V.cat.isin(["insufficient_gps_evidence", "invalid_or_excluded", "ambiguous_stop_or_traffic"]))]
        if not len(bad):
            bad = V[V.cat == "insufficient_gps_evidence"]
        T.loc[i, "from_event_id"] = bad.index[0]
    R.append(case("excluded/insufficient visit used as an endpoint", pas(promote), True))

    def arr_group(T):
        i = T.index[T.quality_group == "moderate_moderate"][0]
        T.loc[i, "quality_group"] = "strong_strong"
        T.loc[i, "quality_tier"] = "strong_arrival_interval" if T.loc[i, "travel_time_lower_s"] > 0 else T.loc[i, "quality_tier"]
    R.append(case("moderate pair relabelled strong", arr(arr_group), True))

    def leak_column(T):
        T["to_arrival_hour"] = 0
        p = os.path.join(a.out, "_mutant_schema.parquet")
        pq.write_table(pa.Table.from_pandas(T, preserve_index=False), p)
        try:
            C.check_schema(p)
        finally:
            os.remove(p)
    R.append(case("extra feature column taken from the to-stop (schema leakage)", lambda: leak_column(TP0.head(50).copy()), True, "schema differs"))

    ok = all(r["detected_as_expected"] for r in R)
    json.dump({"bucket": b, "arrival_rows": len(TA0), "passage_rows": len(TP0), "all_as_expected": ok, "cases": R}, open(os.path.join(a.out, "phase_1_3c_mutation_results.json"), "w"), indent=1)
    print(f"\n{sum(r['detected_as_expected'] for r in R)}/{len(R)} cases as expected")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
