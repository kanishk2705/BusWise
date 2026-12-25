"""Phase 2C tests on the real holdout outputs: raw hashes, preserved frozen references, frozen-pattern attachment,
provenance, direction, gaps, ambiguity, geometry defects, future observations, bounds, uniqueness, reconciliation,
feature compatibility, reproducibility and the no-scoring safeguard."""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import checks_2c as K  # noqa: E402

RES = os.environ.get("P2C_RESULTS", "/home/claude/results")
CW = os.path.join(os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3"), ".cache")
WORK = os.path.join(CW, "p2c")
TAB = os.path.join(RES, "holdout_phase2c", "tables")
CFG = json.load(open(os.path.join(REPO, "scripts", "holdout_2c", "phase_2c_config.json")))
DATES = CFG["holdout"]["dates"]
LCOLS = ["holdout_rid", "pair_id", "quality_tier", "travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "non_positive_lower",
         "flag_nonpositive_segment_length", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts", "run", "route_id", "pattern_id",
         "pattern_association", "attachment_status", "from_scheduled_order", "to_scheduled_order", "from_gtfs_stop_id", "to_gtfs_stop_id",
         "segment_length_m", "seg", "segment_unseen_in_frozen_rows", "cutoff_ts", "label_available_ts"]
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(TAB, "phase_2c_daily_coverage.csv")), reason="Phase 2C outputs not present")


@pytest.fixture(scope="module")
def D():
    S = pd.read_csv(os.path.join(RES, "routes_phase1_3a", "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str, "pattern_id": str},
                    float_precision="round_trip")
    L = pd.read_parquet(os.path.join(TAB, "phase_2c_holdout_labels.parquet"), columns=LCOLS)
    RA = pd.read_csv(os.path.join(TAB, "phase_2c_run_attachment.csv.gz"), dtype={"route_id": str, "vehicle_id": str, "trip_id": str, "matched_pattern_id": str},
                     keep_default_na=False, na_values=[""])
    RA["produces_labels"] = RA.produces_labels.astype(str) == "True"
    DC = pd.read_csv(os.path.join(TAB, "phase_2c_daily_coverage.csv"))
    EX = pd.read_csv(os.path.join(TAB, "phase_2c_run_attachment_exceptions.csv.gz"), dtype=str)
    return {"S": S, "L": L, "RA": RA, "DC": DC, "EX": EX}


def test_raw_hashes_match_preregistration():
    pre = K.prereg_hashes(os.path.join(REPO, "reports", "phase_2b", "holdout_raw_sha256.txt"))
    assert K.check_raw_hashes(os.path.join(CW, "holdout_raw_2b"), pre, DATES) == []


def test_frozen_phase_1_3_references_unchanged():
    errs = K.check_manifest(os.path.join(RES, "routes_phase1_3a_corrections", "phase_1_3a_deliverable_manifest.csv"), os.path.join(RES, "routes_phase1_3a"))
    errs += K.check_manifest(os.path.join(RES, "arrivals_phase1_3b_validation", "phase_1_3b_manifest.csv"), os.path.join(RES, "arrivals_phase1_3b"))
    errs += K.check_manifest(os.path.join(RES, "traveltimes_phase1_3c_validation", "phase_1_3c_manifest_sha256.csv"), RES, REPO)
    assert errs == []


def test_frozen_model_unchanged():
    fp = json.load(open(os.path.join(RES, "modelling_phase2b", "final", "phase_2b_fingerprints.json")))
    assert K.sha(os.path.join(RES, "modelling_phase2b", "final", "refit_A", "model.txt")) == fp["model_sha256"]


def test_labels_only_on_frozen_segments_and_ids(D):
    assert K.check_labels_on_frozen_segments(D["L"], K.frozen_segments(D["S"])) == []


def test_frozen_segment_codes_preserved(D):
    F = pq.read_table(os.path.join(CW, "p2a", "rows.parquet"), columns=["seg", "pattern_id", "from_scheduled_order"]).to_pandas()
    F["pattern_id"] = F.pattern_id.astype(str)
    smap = F.drop_duplicates(["pattern_id", "from_scheduled_order"]).set_index(["pattern_id", "from_scheduled_order"]).seg
    assert K.check_segment_codes(D["L"], smap) == []


def test_every_accepted_run_traces_to_raw_observations(D):
    cnt = pd.concat([pd.read_parquet(f, columns=["run"]).run.value_counts() for f in glob.glob(os.path.join(WORK, "segments", "b*_*.parquet"))]).groupby(level=0).sum()
    assert K.check_run_traceability(D["RA"], cnt) == []


def test_raw_rows_of_a_sample_of_accepted_runs_exist_unchanged(D):
    acc = D["RA"][D["RA"].produces_labels].sample(200, random_state=1)
    for day, g in acc.groupby("service_date"):
        raw = pd.read_parquet(os.path.join(CW, "holdout_raw_2b", f"positions_{day}.parquet"), columns=["vehicle_id", "ts", "lat", "lon"])
        pts = pd.concat([pd.read_parquet(f, columns=["run", "raw_row", "vehicle_id", "ts", "lat", "lon"]) for f in glob.glob(os.path.join(WORK, "segments", f"b*_{day}.parquet"))])
        pts = pts[pts.run.isin(g.run)]
        r = raw.iloc[pts.raw_row.to_numpy()]
        assert (r.vehicle_id.astype(str).to_numpy() == pts.vehicle_id.astype(str).to_numpy()).all()
        assert (r.ts.to_numpy() == pts.ts.to_numpy()).all() and (r.lat.to_numpy() == pts.lat.to_numpy()).all()


def test_no_incompatible_direction(D):
    assert K.check_direction(D["RA"], D["L"], D["S"]) == []


def test_no_long_gap_bridged(D):
    assert K.check_no_gap_bridging(D["RA"], D["L"]) == []


def test_no_ambiguous_run_silently_accepted(D):
    assert K.check_ambiguous_flagged(D["RA"], D["L"]) == []


def test_negative_length_segments_flagged_not_repaired(D):
    assert K.check_nonpositive_segments(D["L"]) == []


def test_no_label_uses_future_observations(D):
    assert K.check_no_future(D["L"], D["RA"]) == []


def test_bounds_follow_frozen_definition(D):
    assert K.check_bounds(D["L"]) == []


def test_no_duplicate_records(D):
    assert K.check_unique(D["L"]) == []


def test_every_run_counted_and_explained(D):
    assert K.check_counts_reconcile(D["RA"], D["L"], D["DC"], D["EX"]) == []


def test_feature_rows_compatible_and_past_only(D):
    Fe = pd.read_parquet(os.path.join(WORK, "holdout_feature_rows_primary.parquet"), columns=["holdout_rid", "cutoff_ts", "src_pb_label_ts", "src_up_label_ts", "H"])
    assert K.check_features(Fe, D["L"], "2026-12-18") == []
    sys.path.insert(0, os.path.join(REPO, "scripts", "modelling_2b"))
    import phase_2b_train as T2B
    cols = pq.read_schema(os.path.join(WORK, "holdout_feature_rows_primary.parquet")).names
    assert all(c in cols for c in T2B.BASE_FEATURES) and len(T2B.BASE_FEATURES) == 27
    # history built only from frozen dates before the cap
    info = json.load(open(os.path.join(WORK, "feature_compatibility.json")))
    assert max(info["history_dates_available"]) < "2026-12-18"


def test_processing_code_never_loads_or_scores_a_model():
    texts = {os.path.basename(p): open(p).read() for p in glob.glob(os.path.join(REPO, "scripts", "holdout_2c", "*.py"))}
    assert K.check_selection_free(texts) == []


def test_output_generation_is_reproducible(tmp_path):
    """Re-run segmentation of one day and extraction of one bucket from scratch; outputs must be byte-identical."""
    import shutil
    day, b = DATES[0], 3
    w = tmp_path / "w"
    (w / "classify").mkdir(parents=True)
    os.makedirs(w / "segments")
    for f in glob.glob(os.path.join(WORK, "segments", f"b{b:02d}_*.parquet")) + glob.glob(os.path.join(WORK, "segments", "runs_*.parquet")):
        if day not in f:
            shutil.copy(f, w / "segments")
    shutil.copy(os.path.join(WORK, "classify", f"runs_b{b:02d}.parquet"), w / "classify")
    for d in DATES[1:]:
        shutil.copy(os.path.join(WORK, "segments", f"quality_{d}.json"), w / "segments")
    base = [sys.executable, os.path.join(REPO, "scripts", "holdout_2c", "phase_2c_holdout.py"), "--raw", os.path.join(CW, "holdout_raw_2b"),
            "--gtfs", os.path.join(CW, "gtfs_v32"), "--inventory", os.path.join(RES, "stops_phase1_2f", "stop_inventory_phase_1_2f_approved.csv"),
            "--p13a", os.path.join(RES, "routes_phase1_3a"), "--p2a-work", os.path.join(CW, "p2a"), "--work", str(w)]
    r = subprocess.run(base + ["--stage", "segment", "--dates", day], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    for f in [f"runs_{day}.parquet", f"b{b:02d}_{day}.parquet"]:
        assert K.sha(w / "segments" / f) == K.sha(os.path.join(WORK, "segments", f)), f
    # extraction of one bucket over all six days (all other buckets are skipped by marking them done)
    os.makedirs(w / "extract")
    for bb in range(16):
        if bb != b:
            pd.DataFrame().to_parquet(w / "extract" / f"passage_b{bb:02d}.parquet")
    r = subprocess.run(base + ["--stage", "extract"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    for k in ("passage", "arrival", "dwell", "visits", "runs", "pair_exceptions"):
        assert K.sha(w / "extract" / f"{k}_b{b:02d}.parquet") == K.sha(os.path.join(WORK, "extract", f"{k}_b{b:02d}.parquet")), k
