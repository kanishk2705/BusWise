"""Mutation check for the two strengthened Phase 1.3A output tests.

Imports the real check functions from tests/routes/test_phase_1_3a_outputs.py and runs them on deliberately broken
TEMPORARY copies: one collected day's segmentation files copied to a temp folder, and in-memory copies of the
reconciliation and metrics tables. Each fault must make the check fail with the expected message; each control must
pass. Delivered outputs and source files are only read. Needs the same BUSWISE_* environment as the tests.
Writes a JSON report to --out.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "routes"))
import test_phase_1_3a_outputs as T  # noqa: E402


def run_case(name, fn, expect_fail, expect_text=None):
    try:
        res = fn()
        outcome = {"case": name, "expected": "fail" if expect_fail else "pass", "got": "pass", "message": None,
                   "result": res if isinstance(res, dict) else None}
    except AssertionError as e:
        outcome = {"case": name, "expected": "fail" if expect_fail else "pass", "got": "fail", "message": str(e)[:300]}
    outcome["detected_as_expected"] = (outcome["got"] == outcome["expected"]) and (
        not expect_fail or expect_text is None or (expect_text in (outcome["message"] or "")))
    print(("OK   " if outcome["detected_as_expected"] else "BAD  ") + name + " -> " + outcome["got"] + (f": {outcome['message']}" if outcome["message"] else ""))
    return outcome


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--day", default=None, help="collected day to copy (default: the first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, "scripts", "routes", "phase_1_3a_config.json")))
    nb, seg = cfg["buckets"], cfg["segmentation"]
    src = os.path.join(T.ENV["P13A_WORK"], "segments")
    day = a.day or T.expected_segment_days()[0]
    results = []
    tmp_root = tempfile.mkdtemp(prefix="p13a_mut_")
    try:
        def fresh():
            d = tempfile.mkdtemp(dir=tmp_root)
            for b in range(nb):
                shutil.copy(os.path.join(src, f"b{b:02d}_{day}.parquet"), d)
            shutil.copy(os.path.join(src, f"runs_{day}.parquet"), d)
            return d

        def check(d):
            return T.check_segment_integrity(d, [day], nb, seg)

        def mutate(fn_name, mut, expect_text):
            d = fresh()
            mut(d)
            results.append(run_case(fn_name, lambda: check(d), True, expect_text))

        def load(d, b):
            return pd.read_parquet(os.path.join(d, f"b{b:02d}_{day}.parquet"))

        def save(d, b, g):
            g.to_parquet(os.path.join(d, f"b{b:02d}_{day}.parquet"), index=False)

        def long_run(g):
            c = g.groupby("run").size()
            return c[c >= 5].index[0]

        results.append(run_case("control: unmodified copy of one day passes", lambda: check(fresh()), False))

        def gap(d):
            g = load(d, 0); r = long_run(g); i = g.index[g.run == r][-1]
            g.loc[i, "ts"] = g.loc[i, "ts"] + seg["max_gap_s"] + 1 + 10_000   # also slow enough not to be a jump
            g.loc[i, ["x", "y"]] = g.loc[g.index[g.run == r][-2], ["x", "y"]].to_numpy()
            save(d, 0, g)
        mutate("fault: invalid gap (> 600 s) inside a run", gap, "gap")

        def jump(d):
            g = load(d, 1); r = long_run(g); i = g.index[g.run == r][-1]
            g.loc[i, "x"] = g.loc[i, "x"] + 50_000.0
            save(d, 1, g)
        mutate("fault: 50 km teleport inside a run (jump)", jump, "km/h")

        for col, txt, val in [("vehicle_id", "vehicle IDs", "MUTANT_VEHICLE"), ("route_id", "route IDs", "MUTANT_ROUTE"),
                              ("trip_id", "trip IDs", "MUTANT_TRIP")]:
            def cross(d, col=col, val=val):
                g = load(d, 2); r = long_run(g); i = g.index[g.run == r][-1]
                g.loc[i, col] = val
                save(d, 2, g)
            mutate(f"fault: one point of a run carries another {col}", cross, txt)

        def cross_day(d):
            g = load(d, 3); r = long_run(g); i = g.index[g.run == r][-1]
            g.loc[i, "day"] = np.int8(g.loc[i, "day"] + 1)
            save(d, 3, g)
        mutate("fault: one point of a run carries another day", cross_day, "days")

        def split(d):
            g0, g1 = load(d, 4), load(d, 5)
            r = long_run(g0); part = g0[g0.run == r]
            moved = part.iloc[len(part) // 2:]
            save(d, 4, g0.drop(moved.index)); save(d, 5, pd.concat([g1, moved], ignore_index=True))
        mutate("fault: second half of a run moved to another bucket file", split, "split")

        def missing(d):
            os.remove(os.path.join(d, f"b07_{day}.parquet"))
        mutate("fault: one expected bucket file missing", missing, "missing")

        def unreadable(d):
            open(os.path.join(d, f"b08_{day}.parquet"), "wb").write(b"not a parquet file")
        mutate("fault: one bucket file unreadable", unreadable, "unreadable")

        def dropped(d):
            g = load(d, 9); r = long_run(g)
            save(d, 9, g.drop(g.index[g.run == r][-1]))
        mutate("fault: one point silently dropped", dropped, "points per run differ")

        def empty_id(d):
            g = load(d, 10); r = long_run(g)
            g.loc[g.index[g.run == r][-1], "vehicle_id"] = None
            save(d, 10, g)
        mutate("fault: empty vehicle ID inside a run", empty_id, "empty identity")
    finally:
        shutil.rmtree(tmp_root)

    # ---- live-only route IDs in the metrics
    o = T.ENV["P13A"]
    REC = pd.read_csv(os.path.join(o, "route_id_reconciliation.csv"), dtype=str)
    M = pd.read_csv(os.path.join(o, "route_reconstruction_metrics.csv"), dtype={"route_id": str})
    routes = pd.read_csv(os.path.join(T.ENV["GTFS"], "routes.txt"), dtype=str)
    live = REC[REC.match_status == "unmatched_live_only"].live_route_id
    victim = live.iloc[0]

    results.append(run_case("control: delivered tables pass", lambda: (T.check_live_only_ids(REC, M, routes), None)[1], False))
    M_int = M.copy(); M_int["route_id"] = M_int.route_id.astype(int).astype(object)
    results.append(run_case("control: metrics route_id stored as integers still passes (type handling)",
                            lambda: (T.check_live_only_ids(REC, M_int, routes), None)[1], False))
    M_drop = M[M.route_id != victim]
    results.append(run_case(f"fault: live-only route {victim} dropped from metrics", lambda: T.check_live_only_ids(REC, M_drop, routes), True, "missing from the metrics"))
    def old_assertion():
        un = REC[REC.match_status == "unmatched_live_only"]
        assert un.live_route_id.isin(M_drop.route_id).all() or True     # the removed line, verbatim
    results.append(run_case("reference: the removed `... or True` assertion still PASSES on that same fault (it was vacuous)",
                            old_assertion, False))
    M_static = M.copy(); M_static.loc[M_static.route_id == victim, "has_static"] = True
    results.append(run_case(f"fault: live-only route {victim} relabelled as a GTFS route in metrics", lambda: T.check_live_only_ids(REC, M_static, routes), True))
    REC_blank = REC.copy(); REC_blank.loc[REC_blank.live_route_id == victim, "live_route_id"] = " "
    results.append(run_case("fault: a live-only ID blanked in the reconciliation file", lambda: T.check_live_only_ids(REC_blank, M, routes), True))
    M_dup = pd.concat([M, M[M.route_id == victim]])
    results.append(run_case(f"fault: live-only route {victim} duplicated in metrics", lambda: T.check_live_only_ids(REC, M_dup, routes), True))

    ok = all(r["detected_as_expected"] for r in results)
    json.dump({"day_copied": day, "all_as_expected": ok, "cases": results}, open(a.out, "w"), indent=1, default=str)
    print(f"\n{sum(r['detected_as_expected'] for r in results)}/{len(results)} cases as expected")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
