"""Phase 2C review mutation tests: corrupt in-memory copies of the real outputs and confirm the review checks catch
every corruption while unmutated controls pass. Nothing on disk is modified."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tests", "holdout_2c"))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
import checks_2c as K  # noqa: E402
import checks_2c_review as KR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/claude/results")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import phase_2a_common as C2A
    T = os.path.join(a.results, "holdout_phase2c", "tables")
    REV = os.path.join(a.results, "holdout_phase2c", "review")
    WORK = os.path.join(a.cache, "p2c")
    RA = pd.read_csv(os.path.join(T, "phase_2c_run_attachment.csv.gz"), dtype={"route_id": str, "vehicle_id": str, "trip_id": str, "matched_pattern_id": str,
                                                                             "pattern_candidates": str, "pattern_association": str}, keep_default_na=False, na_values=[""])
    RA["produces_labels"] = RA.produces_labels.astype(str) == "True"
    L = pd.read_parquet(os.path.join(T, "phase_2c_holdout_labels.parquet"), columns=["holdout_rid", "pair_id", "run", "attachment_status", "run_class", "pattern_association",
                                                                                   "pattern_id", "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id",
                                                                                   "to_gtfs_stop_id", "route_id", "segment_length_m", "flag_nonpositive_segment_length",
                                                                                   "seg", "travel_time_lower_s", "travel_time_upper_s", "cutoff_hour_ist"])
    S = pd.read_csv(os.path.join(a.results, "routes_phase1_3a", "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str, "pattern_id": str}, float_precision="round_trip")
    FS = K.frozen_segments(S)
    schema = json.load(open(os.path.join(REV, "phase_2c_feature_schema_audit.json")))
    names = schema["frozen_interface"]["model_file_feature_names"]
    types = {f.name: str(f.type) for f in pq.read_schema(os.path.join(WORK, "holdout_feature_rows_primary.parquet"))}
    Fe = pd.read_parquet(os.path.join(WORK, "holdout_feature_rows_primary.parquet"), columns=["holdout_rid", "pair_id", "cutoff_ts", "src_pb_label_ts", "src_up_label_ts", "H",
                                                                                             "segment_unseen_in_frozen_rows", "h_seg_q25", "h_seg_q50", "h_seg_q75", "h_segh_q50",
                                                                                             "h_segdh_q50", "h_seg_n", "h_segh_n", "h_segdh_n", "ha_level"])
    meta = json.load(open(os.path.join(REV, "phase_2c_batch_audit.json")))
    res = []

    def rec(name, kind, errs, expect_fail):
        caught = bool(errs)
        res.append({"name": name, "kind": kind, "expected": "fail" if expect_fail else "pass", "outcome": "fail" if caught else "pass", "ok": caught == expect_fail, "messages": errs[:3]})
        print(f"{'OK ' if caught == expect_fail else 'BAD'} {kind:8s} {name}: {errs[:1]}", flush=True)

    rng = np.random.default_rng(11)
    # 1. status assignment and priority
    rec("status assignment", "control", KR.check_status_assignment(RA), False)
    rec("status counts", "control", KR.check_status_counts(RA, L), False)
    m = RA.copy(); i = m.index[m.run_class == "reverse_direction"][:10]
    m.loc[i, "attachment_status"] = "insufficient_gps_evidence"
    rec("priority error: reverse run given a later rule's status", "mutation", KR.check_status_assignment(m), True)
    m = RA.copy(); i = m.index[(m.run_class == "mixed_direction")][:5]
    m.loc[i, "attachment_status"] = "unmatched_run"
    rec("priority error: mixed run given unmatched", "mutation", KR.check_status_assignment(m), True)
    m = RA.copy(); i = m.index[m.attachment_status == "acceptable_with_caution"][:10]
    m.loc[i, "attachment_status"] = "strong_attachment"
    rec("caution run promoted to strong", "mutation", KR.check_status_assignment(m), True)
    m = RA.copy(); i = m.index[m.attachment_status == "insufficient_gps_evidence"][:3]
    m.loc[i, "passage_labels"] = 4
    rec("insufficient-evidence run producing labels", "mutation", KR.check_status_counts(m, L), True)
    rec("candidate run dropped", "mutation", KR.check_status_counts(RA.iloc[1:], L), True)
    m = pd.concat([RA, RA.iloc[:2]], ignore_index=True)
    rec("run with two statuses (duplicated)", "mutation", KR.check_status_assignment(m), True)
    # 2. ambiguous -> strong, partial -> full
    rec("partial / ambiguous retained", "control", KR.check_partial_ambiguous(L, RA), False)
    m = L.copy(); t = m.attachment_status == "ambiguous_attachment"
    m.loc[t, "attachment_status"] = "strong_attachment"
    rec("ambiguous labels silently converted to strong", "mutation", KR.check_partial_ambiguous(m, RA), True)
    m = L.copy(); t = m.attachment_status == "partial_run"
    m.loc[t, "run_class"] = "full_trip"
    rec("partial-run labels silently converted to full trips", "mutation", KR.check_partial_ambiguous(m, RA), True)
    m = L.copy(); m.loc[t, "attachment_status"] = "strong_attachment"
    rec("partial-run labels relabelled strong", "mutation", KR.check_partial_ambiguous(m, RA), True)
    # 3. batch split by date
    rec("batch composition", "control", KR.check_batch(meta), False)
    m = json.loads(json.dumps(meta)); m["buckets"]["05"]["days_in_batch"] = [2]
    rec("bucket processed with one date per batch", "mutation", KR.check_batch(m), True)
    m = json.loads(json.dumps(meta)); m["extract_log_lines_per_bucket"]["07"] = 2
    rec("bucket re-extracted (day-specific rerun overwrote labels)", "mutation", KR.check_batch(m), True)
    m = json.loads(json.dumps(meta)); m["label_file_equals_extract_files"] = False
    rec("label file not the extraction output", "mutation", KR.check_batch(m), True)
    # 4. frozen segment length / non-positive flag
    rec("frozen segment geometry", "control", K.check_labels_on_frozen_segments(L, FS), False)
    m = L.copy(); idx = rng.choice(len(m), 30, replace=False); m.loc[m.index[idx], "segment_length_m"] = m.segment_length_m.iloc[idx] * 1.1 + 1
    rec("changed frozen segment length", "mutation", K.check_labels_on_frozen_segments(m, FS), True)
    m = L.copy(); neg = m.index[m.segment_length_m <= 0]; m.loc[neg, "segment_length_m"] = m.segment_length_m[neg].abs() + 0.5
    rec("non-positive length replaced by a positive substitute", "mutation", K.check_labels_on_frozen_segments(m, FS), True)
    m = L.copy(); m.loc[neg[:20], "flag_nonpositive_segment_length"] = False
    rec("non-positive segment without its flag", "mutation", K.check_nonpositive_segments(m), True)
    # 5. feature interface
    rec("feature schema", "control", KR.check_feature_schema(types, names), False)
    rec("unseen segment code passed as a model feature", "mutation", KR.check_feature_schema(types, names[:-1] + ["seg"]), True)
    t2 = dict(types); t2["h_seg_q50_renamed"] = t2.pop("h_seg_q50")
    rec("feature column renamed", "mutation", KR.check_feature_schema(t2, names), True)
    t2 = dict(types); t2["pb_mid"] = "double"
    rec("feature column dtype changed", "mutation", KR.check_feature_schema(t2, names), True)
    rec("unseen-segment fallback", "control", KR.check_unseen_fallback(Fe), False)
    m = Fe.copy(); u = m.index[m.segment_unseen_in_frozen_rows][:10]; m.loc[u, "h_seg_q50"] = 60.0
    rec("unseen segment given invented history", "mutation", KR.check_unseen_fallback(m), True)
    # 6. joins
    rec("feature-to-label join", "control", KR.check_join(L, Fe), False)
    rec("missing feature rows", "mutation", KR.check_join(L, Fe.iloc[100:]), True)
    rec("duplicated feature rows", "mutation", KR.check_join(L, pd.concat([Fe, Fe.iloc[:5]])), True)
    m = Fe.copy(); m["pair_id"] = np.roll(m.pair_id.to_numpy(), 1)
    rec("feature rows joined to the wrong labels", "mutation", KR.check_join(L, m), True)
    # 7. holdout label in pooled history
    import io

    def rt(df):  # parquet round trip, as the saved table went through one
        b = io.BytesIO(); df.to_parquet(b, index=False); b.seek(0)
        return pd.read_parquet(b)
    hdir = os.path.join(WORK, "features", "hist", "H=2026-12-18")
    saved = {"seg.parquet": pd.read_parquet(os.path.join(hdir, "seg.parquet"))}
    Fh = pq.read_table(os.path.join(a.cache, "p2a", "rows.parquet"), columns=["service_date", "seg", "travel_time_lower_s", "travel_time_upper_s"]).to_pandas()
    Fh = Fh[Fh.service_date.astype(str) < "2026-12-18"]
    clean = {"seg.parquet": rt(C2A.pooled_stats(Fh.seg.to_numpy(np.int64), Fh.travel_time_lower_s.to_numpy(), Fh.travel_time_upper_s.to_numpy()).rename(columns={"key": "seg"}))}
    rec("history tables from frozen labels only", "control", KR.check_history_pure(saved, clean), False)
    H = L[L.seg.isin(saved["seg.parquet"].seg)].iloc[:5000]
    seg = np.r_[Fh.seg.to_numpy(np.int64), H.seg.to_numpy(np.int64)]
    dirty = {"seg.parquet": rt(C2A.pooled_stats(seg, np.r_[Fh.travel_time_lower_s.to_numpy(), H.travel_time_lower_s.to_numpy()],
                                             np.r_[Fh.travel_time_upper_s.to_numpy(), H.travel_time_upper_s.to_numpy()]).rename(columns={"key": "seg"}))}
    rec("holdout labels entering the pooled history", "mutation", KR.check_history_pure(saved, dirty), True)
    del Fh
    # 8. future real-time source
    rec("real-time availability", "control", K.check_features(Fe, L, "2026-12-18"), False)
    m = Fe.copy(); m.loc[m.index[:40], "src_up_label_ts"] = m.cutoff_ts.iloc[:40] + 300
    rec("future upstream source in a feature row", "mutation", K.check_features(m, L, "2026-12-18"), True)
    # 9. protocol
    proto = open(os.path.join(REPO, "reports", "phase_2c", "phase_2c_evaluation_protocol.md")).read()
    rec("evaluation protocol", "control", KR.check_protocol(proto), False)
    rec("protocol with the primary cutoff removed", "mutation", KR.check_protocol(proto.replace("2026-12-18", "2026-12-03")), True)
    out = {"n": len(res), "mutations": sum(r["kind"] == "mutation" for r in res), "controls": sum(r["kind"] == "control" for r in res),
           "mutations_caught": sum(r["kind"] == "mutation" and r["outcome"] == "fail" for r in res),
           "controls_passed": sum(r["kind"] == "control" and r["outcome"] == "pass" for r in res), "all_ok": all(r["ok"] for r in res), "results": res}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print({k: v for k, v in out.items() if k != "results"})
    sys.exit(0 if out["all_ok"] else 1)


if __name__ == "__main__":
    main()
