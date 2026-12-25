"""Phase 2C review-correction tests: exclusive status assignment and priority (against the pipeline's own function),
full count reconciliation, ambiguous/partial retention, non-positive geometry trace, batch composition, replay residual,
frozen feature interface, joins, unseen-segment fallback, history purity and the frozen evaluation protocol."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "holdout_2c"))
import checks_2c_review as KR  # noqa: E402
import phase_2c_review_audit as AUD  # noqa: E402

RES = os.environ.get("P2C_RESULTS", "/home/claude/results")
CW = os.path.join(os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3"), ".cache")
WORK = os.path.join(CW, "p2c")
TAB = os.path.join(RES, "holdout_phase2c", "tables")
REV = os.path.join(RES, "holdout_phase2c", "review")
pytestmark = pytest.mark.skipif(not os.path.isdir(REV), reason="review audit outputs not present")


def load_ra():
    RA = pd.read_csv(os.path.join(TAB, "phase_2c_run_attachment.csv.gz"), dtype={"route_id": str, "vehicle_id": str, "trip_id": str, "matched_pattern_id": str,
                                                                               "pattern_candidates": str, "pattern_association": str}, keep_default_na=False, na_values=[""])
    RA["produces_labels"] = RA.produces_labels.astype(str) == "True"
    return RA


@pytest.fixture(scope="module")
def RA():
    return load_ra()


@pytest.fixture(scope="module")
def L():
    return pd.read_parquet(os.path.join(TAB, "phase_2c_holdout_labels.parquet"), columns=["holdout_rid", "pair_id", "run", "attachment_status", "run_class", "pattern_association"])


def synthetic():
    base = dict(route_id="R1", invalid_points=0, n_points=50, run_class="full_trip", pattern_association="unique", pattern_candidates="P1",
                best_pattern_share=0.99, route_confidence_frozen="high")
    cases = [({}, "strong_attachment"), ({"route_confidence_frozen": "low"}, "acceptable_with_caution"), ({"best_pattern_share": 0.9}, "acceptable_with_caution"),
             ({"run_class": "partial_trip"}, "partial_run"), ({"pattern_association": "tied", "pattern_candidates": "P1;P2"}, "ambiguous_attachment"),
             ({"run_class": "partial_trip", "pattern_association": "tied", "pattern_candidates": "P1;P2"}, "ambiguous_attachment"),
             ({"pattern_association": "no_pattern_match", "best_pattern_share": 0.5}, "unmatched_run"),
             ({"run_class": "short_or_stationary", "pattern_association": None}, "insufficient_gps_evidence"),
             ({"run_class": "mixed_direction", "pattern_association": None}, "rejected_data_quality"),
             ({"run_class": "off_path", "pattern_association": None}, "unmatched_run"), ({"run_class": "reverse_direction", "pattern_association": None}, "unmatched_run"),
             ({"run_class": "route_not_in_frozen_reference", "pattern_association": None}, "unmatched_run"),
             ({"invalid_points": 50, "run_class": "mixed_direction"}, "rejected_data_quality"),           # R01 beats R05
             ({"invalid_points": 50, "run_class": "route_not_in_frozen_reference"}, "rejected_data_quality"),  # R01 beats R02
             ({"route_id": None, "run_class": "full_trip"}, "rejected_data_quality")]
    rows = [dict(base, **c) for c, _ in cases]
    return pd.DataFrame(rows), [s for _, s in cases]


def test_rule_table_matches_pipeline_function_and_priority():
    import phase_2c_holdout as H
    cfg = json.load(open(os.path.join(REPO, "scripts", "holdout_2c", "phase_2c_config.json")))
    D, want = synthetic()
    conf = {"R1": None}
    got_pipe = []
    for r in D.itertuples():
        conf = {"R1": r.route_confidence_frozen}
        got_pipe.append(H.attachment_status(r, cfg, conf)[0])
    _, got_rules, _ = AUD.assign(D)
    assert got_pipe == want
    assert list(got_rules) == want


def test_every_run_has_exactly_one_status_by_first_match(RA):
    assert KR.check_status_assignment(RA) == []


def test_seven_statuses_from_eleven_rules(RA):
    assert RA.attachment_status.nunique() == 7 and len(AUD.RULES) == 11 and len({s for _, s, *_ in AUD.RULES}) == 7


def test_counts_reconcile_and_non_label_runs_have_no_labels(RA, L):
    assert KR.check_status_counts(RA, L) == []
    assert int(RA.produces_labels.sum()) == 324373
    assert int((RA.attachment_status == "ambiguous_attachment").sum()) == 38601 and int((L.attachment_status == "ambiguous_attachment").sum()) == 340994


def test_reconciliation_table_complete():
    R = pd.read_csv(os.path.join(REV, "phase_2c_status_reconciliation.csv"))
    rules = R[R.record == "rule"]
    assert len(rules) == 11 and rules.runs_assigned_by_this_rule.sum() == 672744
    assert (rules.runs_assigned_by_this_rule == rules.reason_text_matches_rule).all()
    assert R[R.record == "status"].runs_assigned_by_this_rule.sum() == 672744


def test_partial_and_ambiguous_retained(RA, L):
    assert KR.check_partial_ambiguous(L, RA) == []
    s = json.load(open(os.path.join(REV, "phase_2c_review_audit_summary.json")))["ambiguous_partial"]
    assert s["ambiguous_endpoints_not_common_to_all_tied_patterns"] == 0 and s["pairs_not_consecutive"] == 0
    assert s["ambiguous_labels_on_first_candidate"] == s["ambiguous_labels"] == s["ambiguous_labels_flagged_tied"]


def test_nonpositive_geometry_traced_and_unrepaired():
    A = pd.read_csv(os.path.join(REV, "phase_2c_nonpositive_geometry_audit.csv"), low_memory=False)
    seg = A[A.record == "segment"]
    assert len(seg) == 62 and seg.holdout_labels.sum() == 3350
    assert seg.length_equals_frozen.all() and seg.stops_equal_frozen.all()
    assert (seg.frozen_segment_length_m <= 0).all() and (seg.label_segment_length_m == seg.frozen_segment_length_m).all()
    u = A[A.record == "label_upper_le_0"]
    assert len(u) == 16 and (u.travel_time_upper_s <= 0).all() and u.flag_nonpositive_segment_length.astype(str).eq("True").all()


def test_batch_composition_and_single_extraction():
    meta = json.load(open(os.path.join(REV, "phase_2c_batch_audit.json")))
    assert KR.check_batch(meta) == []
    b = json.load(open(os.path.join(REV, "phase_2c_batch_sensitivity.json")))
    assert b["totals"]["labels_six_day_batch"] == 3302804 and b["totals"]["matched_different"] == b["matched_with_different_bounds"] == 44
    assert b["totals"]["only_in_six_day_batch"] == 1 and b["totals"]["only_in_single_day_batch"] == 0


def test_replay_residual_reproducible_and_enumerated():
    r = json.load(open(os.path.join(REV, "phase_2c_replay_residual_audit.json")))
    assert r["rerun"]["different"] == [] and r["rerun"]["byte_identical"] == r["rerun"]["files_compared"] > 0
    assert r["rerun"]["comparison_summary_identical"] and r["rerun"]["difference_files_identical"]
    assert r["residual"]["labels_with_different_bounds"] == 68 and r["residual"]["extra_replay_labels"] == 2
    assert r["residual"]["labels_with_same_bounds_other_field_differs"] == 2 and r["residual"]["frozen_labels_missing_in_replay"] == 0
    assert r["residual"]["denominator_matched_frozen_labels"] == 733743
    assert r["phase_2c_commits_touching_frozen_code"] == []
    assert all(v["unchanged_since_phase_2b_final_250c5e4"] for v in r["frozen_code"].values())
    E = pd.read_csv(os.path.join(REV, "phase_2c_replay_residual_audit.csv"))
    assert (E.category == "bounds_differ").sum() == 68 and (E.category == "extra_replay_label").sum() == 2 and (E.category == "other_field_only").sum() == 2


def test_feature_files_match_frozen_interface():
    s = json.load(open(os.path.join(REV, "phase_2c_feature_schema_audit.json")))
    names = s["frozen_interface"]["model_file_feature_names"]
    assert s["frozen_interface"]["all_three_identical_and_ordered"]
    for f in ("primary", "alternative"):
        types = {x.name: str(x.type) for x in pq.read_schema(os.path.join(WORK, f"holdout_feature_rows_{f}.parquet"))}
        assert KR.check_feature_schema(types, names) == []


def test_unseen_segments_use_frozen_fallback():
    Fe = pd.read_parquet(os.path.join(WORK, "holdout_feature_rows_primary.parquet"), columns=["segment_unseen_in_frozen_rows", "h_seg_q25", "h_seg_q50", "h_seg_q75",
                                                                                              "h_segh_q50", "h_segdh_q50", "h_seg_n", "h_segh_n", "h_segdh_n", "ha_level"])
    assert KR.check_unseen_fallback(Fe) == []
    assert int(Fe.segment_unseen_in_frozen_rows.sum()) == 1452
    s = json.load(open(os.path.join(REV, "phase_2c_feature_schema_audit.json")))["unseen_segments"]
    assert s["frozen_rows_same_representation"] and s["traceable_to_frozen_stop_sequence"] and not s["seg_is_model_input"]


def test_feature_label_join_one_to_one(L):
    for f in ("primary", "alternative"):
        F = pd.read_parquet(os.path.join(WORK, f"holdout_feature_rows_{f}.parquet"), columns=["holdout_rid", "pair_id"])
        assert KR.check_join(L, F) == []


def test_history_tables_frozen_only_and_real_time_available():
    J = json.load(open(os.path.join(REV, "phase_2c_feature_join_audit.json")))
    assert all(J["history_tables"]["tables_identical_to_frozen_only_recompute"].values())
    rt = J["real_time_sources"]
    assert rt["previous_traversal_available_by_cutoff"] == rt["rows_with_previous_traversal"] == rt["previous_traversal_same_segment"]
    assert rt["previous_traversal_from_same_run"] == 0 and rt["upstream_available_by_cutoff"] == rt["rows_with_upstream"] == rt["upstream_same_run"]


def test_evaluation_protocol_frozen_before_scoring():
    p = os.path.join(REPO, "reports", "phase_2c", "phase_2c_evaluation_protocol.md")
    assert KR.check_protocol(open(p).read()) == []
    texts = {os.path.basename(x): open(x).read() for x in glob.glob(os.path.join(REPO, "scripts", "holdout_2c", "*.py"))}
    import checks_2c as K
    assert K.check_selection_free(texts) == []
