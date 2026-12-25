"""Phase 2C mutation tests: corrupt in-memory (or temporary) copies of the real Phase 2C outputs and confirm that the
Phase 2C checks catch every corruption while the unmutated controls pass. Nothing on disk is modified."""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tests", "holdout_2c"))
import checks_2c as K  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/claude/results")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    RES, CW = a.results, a.cache
    TAB = os.path.join(RES, "holdout_phase2c", "tables")
    WORK = os.path.join(CW, "p2c")
    cfg = json.load(open(os.path.join(REPO, "scripts", "holdout_2c", "phase_2c_config.json")))
    dates = cfg["holdout"]["dates"]
    S = pd.read_csv(os.path.join(RES, "routes_phase1_3a", "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str, "pattern_id": str}, float_precision="round_trip")
    sys.path.insert(0, os.path.join(REPO, "tests", "holdout_2c"))
    from test_phase_2c import LCOLS
    L = pd.read_parquet(os.path.join(TAB, "phase_2c_holdout_labels.parquet"), columns=LCOLS)
    RA = pd.read_csv(os.path.join(TAB, "phase_2c_run_attachment.csv.gz"), dtype={"route_id": str, "vehicle_id": str, "trip_id": str, "matched_pattern_id": str},
                     keep_default_na=False, na_values=[""])
    RA["produces_labels"] = RA.produces_labels.astype(str) == "True"
    DC = pd.read_csv(os.path.join(TAB, "phase_2c_daily_coverage.csv"))
    EX = pd.read_csv(os.path.join(TAB, "phase_2c_run_attachment_exceptions.csv.gz"), dtype=str)
    FS = K.frozen_segments(S)
    F = pq.read_table(os.path.join(CW, "p2a", "rows.parquet"), columns=["seg", "pattern_id", "from_scheduled_order"]).to_pandas()
    F["pattern_id"] = F.pattern_id.astype(str)
    smap = F.drop_duplicates(["pattern_id", "from_scheduled_order"]).set_index(["pattern_id", "from_scheduled_order"]).seg
    del F
    Fe = pd.read_parquet(os.path.join(WORK, "holdout_feature_rows_primary.parquet"), columns=["holdout_rid", "cutoff_ts", "src_pb_label_ts", "src_up_label_ts", "H"])
    rng = np.random.default_rng(7)
    res = []

    def rec(name, kind, errs, expect_fail):
        caught = bool(errs)
        res.append({"name": name, "kind": kind, "expected": "fail" if expect_fail else "pass", "outcome": "fail" if caught else "pass",
                    "ok": caught == expect_fail, "messages": errs[:3]})
        print(f"{'OK ' if caught == expect_fail else 'BAD'} {kind:8s} {name}: {errs[:1]}", flush=True)

    idx = rng.choice(len(L), 50, replace=False)

    # 1. rebuilding route patterns from holdout data
    rec("labels on frozen segments", "control", K.check_labels_on_frozen_segments(L, FS), False)
    m = L.copy(); m.loc[m.index[idx], "pattern_id"] = m.pattern_id.iloc[idx].astype(str) + "|rebuilt_from_holdout"
    rec("pattern IDs rebuilt from holdout data", "mutation", K.check_labels_on_frozen_segments(m, FS), True)
    m = L.copy(); m.loc[m.index[idx], "segment_length_m"] = m.segment_length_m.iloc[idx] + 12.5
    rec("stop measures re-placed from holdout GPS (segment length changed)", "mutation", K.check_labels_on_frozen_segments(m, FS), True)
    # 2. segment absent from the frozen reference
    m = L.copy(); m.loc[m.index[idx], "from_scheduled_order"] = 9999
    rec("segment absent from the frozen reference", "mutation", K.check_labels_on_frozen_segments(m, FS), True)
    m = L.copy(); m.loc[m.index[idx], "to_gtfs_stop_id"] = "NOT_A_FROZEN_STOP"
    rec("stop ID not of the frozen pattern", "mutation", K.check_labels_on_frozen_segments(m, FS), True)
    rec("frozen segment codes", "control", K.check_segment_codes(L, smap), False)
    m = L.copy(); m.loc[m.index[idx], "seg"] = m.seg.iloc[idx] + 1
    rec("frozen segment code changed", "mutation", K.check_segment_codes(m, smap), True)
    # 3. wrong direction / route
    rec("direction and route", "control", K.check_direction(RA, L, S), False)
    acc = RA.index[RA.produces_labels][:20]
    m = RA.copy(); m.loc[acc, "run_class"] = "reverse_direction"
    rec("reverse-direction run attached", "mutation", K.check_direction(m, L, S), True)
    other = S.groupby("route_id").pattern_id.first()
    m = L.copy()
    swap = other[other.index != m.route_id.iloc[0]].iloc[0]
    m.loc[m.route_id == m.route_id.iloc[0], "pattern_id"] = swap
    rec("run attached to a pattern of another route/direction", "mutation", K.check_direction(RA, m, S), True)
    # 4. bridging a long GPS gap
    rec("no gap bridged", "control", K.check_no_gap_bridging(RA, L), False)
    m = RA.copy(); m.loc[acc[:3], "max_internal_gap_s"] = 1800
    rec("run spans a 30-min GPS gap", "mutation", K.check_no_gap_bridging(m, L), True)
    m = L.copy(); m.loc[m.index[idx], "from_lower_ts"] = m.from_lower_ts.iloc[idx] - 600
    rec("passage bracketed across a long gap", "mutation", K.check_no_gap_bridging(RA, m), True)
    # 5. future observation
    rec("no future observation", "control", K.check_no_future(L, RA), False)
    m = L.copy(); m.loc[m.index[idx], "label_available_ts"] = m.to_upper_ts.iloc[idx] - 30
    rec("label available before its last bound", "mutation", K.check_no_future(m, RA), True)
    m = L.copy(); m.loc[m.index[idx], "to_upper_ts"] = m.to_upper_ts.iloc[idx] + 86400
    rec("bound taken from a later observation outside the run", "mutation", K.check_no_future(m, RA), True)
    m = L.copy(); m.loc[m.index[idx], "cutoff_ts"] = m.cutoff_ts.iloc[idx] + 60
    rec("cutoff after the first bound", "mutation", K.check_no_future(m, RA), True)
    rec("real-time feature sources", "control", K.check_features(Fe, L, "2026-12-18"), False)
    m = Fe.copy(); m.loc[m.index[:50], "src_pb_label_ts"] = m.cutoff_ts.iloc[:50] + 120
    rec("previous traversal known only after the cutoff", "mutation", K.check_features(m, L, "2026-12-18"), True)
    m = Fe.copy(); m["H"] = "2026-12-21"
    rec("history table includes holdout dates", "mutation", K.check_features(m, L, "2026-12-18"), True)
    # 6. dropping or duplicating labels
    rec("label uniqueness", "control", K.check_unique(L), False)
    rec("counts reconcile", "control", K.check_counts_reconcile(RA, L, DC, EX), False)
    dup = pd.concat([L, L.iloc[idx[:5]]], ignore_index=True)
    rec("duplicated label records", "mutation", K.check_unique(dup) + K.check_counts_reconcile(RA, dup, DC, EX), True)
    drop = L.drop(L.index[idx[:5]])
    rec("dropped label records", "mutation", K.check_counts_reconcile(RA, drop, DC, EX), True)
    m = RA.copy(); m.loc[m.index[:5], "status_reason"] = ""
    rec("run without an explained status", "mutation", K.check_counts_reconcile(m, L, DC, EX), True)
    rec("exception rows dropped", "mutation", K.check_counts_reconcile(RA, L, DC, EX.iloc[5:]), True)
    # 7. ambiguous accepted silently
    rec("ambiguous runs flagged", "control", K.check_ambiguous_flagged(RA, L), False)
    m = L.copy(); t = m.attachment_status == "ambiguous_attachment"
    m.loc[t, "attachment_status"] = "strong_attachment"
    rec("ambiguous run relabelled strong", "mutation", K.check_ambiguous_flagged(RA, m), True)
    m = L.copy(); m.loc[m.index[idx], "attachment_status"] = "unmatched_run"
    rec("label from an unmatched run", "mutation", K.check_ambiguous_flagged(RA, m), True)
    # 8. negative-length segment silently accepted / repaired
    rec("non-positive length flagged", "control", K.check_nonpositive_segments(L), False)
    neg = L.index[L.segment_length_m <= 0]
    m = L.copy(); m.loc[neg, "flag_nonpositive_segment_length"] = False
    if len(neg) == 0:
        m.loc[m.index[:3], "segment_length_m"] = -5.0
    rec("negative-length segment accepted without flag", "mutation", K.check_nonpositive_segments(m), True)
    m = L.copy()
    if len(neg):
        m.loc[neg, "segment_length_m"] = m.segment_length_m[neg].abs() + 1
    else:
        m.loc[m.index[:3], "segment_length_m"] = m.segment_length_m.iloc[:3] + 1
    rec("negative-length segment silently repaired", "mutation", K.check_labels_on_frozen_segments(m, FS), True)
    # 9. bounds
    rec("bounds definition", "control", K.check_bounds(L), False)
    m = L.copy(); m.loc[m.index[idx], "travel_time_lower_s"] = (m.travel_time_lower_s.iloc[idx] + m.travel_time_upper_s.iloc[idx]) / 2
    rec("midpoint stored as a bound", "mutation", K.check_bounds(m), True)
    m = L.copy(); m.loc[m.index[idx], "to_scheduled_order"] = m.to_scheduled_order.iloc[idx] + 1
    rec("skipped stop bridged", "mutation", K.check_bounds(m), True)
    # 10. raw hash and frozen references (temporary copies only)
    pre = K.prereg_hashes(os.path.join(REPO, "reports", "phase_2b", "holdout_raw_sha256.txt"))
    with tempfile.TemporaryDirectory() as td:
        f = f"positions_{dates[0]}.parquet"
        for d in dates:
            os.symlink(os.path.join(CW, "holdout_raw_2b", f"positions_{d}.parquet"), os.path.join(td, f"positions_{d}.parquet"))
        rec("raw hashes", "control", K.check_raw_hashes(td, pre, dates), False)
        os.remove(os.path.join(td, f))
        shutil.copy(os.path.join(CW, "holdout_raw_2b", f), os.path.join(td, f))
        with open(os.path.join(td, f), "r+b") as fh:
            fh.seek(1000)
            b = fh.read(1)
            fh.seek(1000)
            fh.write(bytes([b[0] ^ 1]))
        rec("one bit changed in a raw holdout file", "mutation", K.check_raw_hashes(td, pre, dates), True)
        os.remove(os.path.join(td, f))
        rec("raw holdout file missing", "mutation", K.check_raw_hashes(td, pre, dates), True)
        man = os.path.join(RES, "routes_phase1_3a_corrections", "phase_1_3a_deliverable_manifest.csv")
        root = os.path.join(td, "p13a")
        os.makedirs(root)
        import csv as _csv
        rows = [r for r in _csv.DictReader(open(man)) if r["file"] in ("reconstructed_stop_sequences.csv", "route_reconstruction_metrics.csv")]
        sub = os.path.join(td, "m.csv")
        with open(sub, "w", newline="") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            shutil.copy(os.path.join(RES, "routes_phase1_3a", r["file"]), os.path.join(root, r["file"]))
        rec("frozen stop sequences (temp copy)", "control", K.check_manifest(sub, root), False)
        p = os.path.join(root, "reconstructed_stop_sequences.csv")
        S2 = pd.read_csv(p, dtype=str)
        S2.loc[5, "measure_on_reference_m"] = "0.0"
        S2.to_csv(p, index=False)
        rec("frozen stop sequence edited", "mutation", K.check_manifest(sub, root), True)
    # 11. no-scoring safeguard
    texts = {os.path.basename(p): open(p).read() for p in glob.glob(os.path.join(REPO, "scripts", "holdout_2c", "*.py"))}
    rec("holdout code loads no model", "control", K.check_selection_free(texts), False)
    t2 = dict(texts); t2["x.py"] = "import lightgbm as lgb\nb = lgb.Booster(model_file='m')\np = b.predict(X)\n"
    rec("holdout code scoring the model", "mutation", K.check_selection_free(t2), True)
    out = {"n": len(res), "mutations": sum(r["kind"] == "mutation" for r in res), "controls": sum(r["kind"] == "control" for r in res),
           "mutations_caught": sum(r["kind"] == "mutation" and r["outcome"] == "fail" for r in res),
           "controls_passed": sum(r["kind"] == "control" and r["outcome"] == "pass" for r in res), "all_ok": all(r["ok"] for r in res), "results": res}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print({k: v for k, v in out.items() if k != "results"})
    sys.exit(0 if out["all_ok"] else 1)


if __name__ == "__main__":
    main()
