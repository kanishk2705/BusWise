"""Phase 2A output tests on the real artifacts. Environment:
BUSWISE_P2A_WORK (feature work folder), BUSWISE_P2A_OUT (results folder), BUSWISE_P13C (Phase 1.3C outputs),
BUSWISE_P13C_MANIFEST (Phase 1.3C validation SHA-256 manifest)."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "modelling"))
import checks_2a as K  # noqa: E402

ENV = {k: os.environ.get("BUSWISE_" + k) for k in ("P2A_WORK", "P2A_OUT", "P13C", "P13C_MANIFEST")}
pytestmark = pytest.mark.skipif(not all(ENV.values()), reason="Phase 2A artifacts not configured")
CORE = ["historical_average", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]


def rows(cols, parts=None):
    f = [("partition", "in", parts)] if parts else None
    R = pq.read_table(os.path.join(ENV["P2A_WORK"], "rows.parquet"), columns=cols, filters=f).to_pandas()
    for c in R.columns:
        if str(R[c].dtype) == "category":
            R[c] = R[c].astype(str)
    return R


def test_chronological_split_and_group_disjointness():
    K.check_split(rows(["partition", "service_date", "run"]))


def test_target_bounds_identical_to_phase_1_3c():
    R = rows(["rid", "travel_time_lower_s", "travel_time_upper_s"]).sort_values("rid")
    P = pq.read_table(os.path.join(ENV["P13C"], "stop_to_stop_passage_travel_times.parquet"), columns=["travel_time_lower_s", "travel_time_upper_s"]).to_pandas()
    assert (R.rid.to_numpy() == np.arange(len(P))).all()
    K.check_targets(R.reset_index(drop=True), P)


def test_realtime_sources_before_cutoff():
    R = rows(["cutoff_ts", "src_pb_label_ts", "src_up_label_ts", "pb_mid", "pb_width", "pb_age_s"])
    K.check_realtime_sources(R)
    assert (R.pb_age_s.dropna() > 0).all(), "previous traversal is not strictly earlier than the cutoff"


def test_previous_traversal_bruteforce():
    R = rows(["rid", "seg", "cutoff_ts", "label_available_ts", "mid_c", "pb_mid", "src_pb_label_ts"])
    sample = R.sample(3000, random_state=2026)
    K.check_pb(R, sample)


def test_historical_features_past_only():
    import phase_2a_models as M
    cfg = K.CFG
    for parts, cap in ((["validation"], cfg["split"]["validation"][0]), (["test_in_period", "test_post_gap"], cfg["split"]["test_in_period"][0]), (["train"], cfg["split"]["validation"][0])):
        X = M.load_rows(ENV["P2A_WORK"], parts)
        X = X.sample(150, random_state=7).reset_index(drop=True)
        X = M.attach_hist(X, ENV["P2A_WORK"], cap)
        allr = rows(["seg", "service_date", "travel_time_lower_s", "travel_time_upper_s"])
        allr = allr[allr.seg.isin(X.seg)]
        K.check_hist(allr, X, cap)


def test_predictions_complete_and_valid():
    D = pd.read_parquet(os.path.join(ENV["P2A_OUT"], "artifacts", "test_predictions_all.parquet"))
    K.check_predictions(D, CORE)
    R = rows(["rid", "partition"], ["test_in_period", "test_post_gap"])
    assert set(D.rid) == set(R.rid), "test predictions do not cover exactly the test rows"


def test_comparison_table_reconciles():
    D = pd.read_parquet(os.path.join(ENV["P2A_OUT"], "artifacts", "test_predictions_all.parquet"))
    L = rows(["rid", "travel_time_lower_s", "travel_time_upper_s"], ["test_in_period", "test_post_gap"])
    D = D.merge(L, on="rid")
    CMP = pd.read_csv(os.path.join(ENV["P2A_OUT"], "model_comparison.csv"))
    for P in ("test_in_period", "test_post_gap"):
        G = D[D.partition == P]
        for m in CORE:
            r = CMP[(CMP.test_set == P) & (CMP.evaluation_set == "full_test_set") & (CMP.model == m)].iloc[0]
            assert r.n == len(G)
            K.check_metrics(G[m].to_numpy(), G.travel_time_lower_s.to_numpy(), G.travel_time_upper_s.to_numpy(), r.coverage, r.mean_violation_s)
        common = G[G.achar_nnkf.notna()]
        for m in CORE + ["achar_nnkf"]:
            r = CMP[(CMP.test_set == P) & (CMP.evaluation_set == "common_subset_all_models") & (CMP.model == m)]
            if len(common):
                assert r.iloc[0].n == len(common), "models compared on different rows in the common subset"


def test_achar_inputs_available():
    for tag in ("validation", "test"):
        A = pd.read_parquet(os.path.join(ENV["P2A_OUT"], "artifacts", f"achar_{tag}_predictions.parquet"))
        ok = A.achar_nnkf.notna()
        assert (A.loc[ok, "achar_input_max_label_ts"] <= A.loc[ok, "cutoff_ts"]).all(), "NNKF used an input not available at the cutoff"


def test_model_artifact_fingerprints():
    art = os.path.join(ENV["P2A_OUT"], "artifacts")
    fp = json.load(open(os.path.join(art, "model_fingerprints.json")))
    for f, h in fp.items():
        assert hashlib.sha256(open(os.path.join(art, f), "rb").read()).hexdigest() == h


def test_phase_1_3c_outputs_unchanged():
    man = pd.read_csv(ENV["P13C_MANIFEST"])
    man = man[man.file.str.startswith("traveltimes_phase1_3c/") & ~man.file.str.contains("/charts/")]
    root = os.path.dirname(ENV["P13C"])
    for f, h in zip(man.file, man.sha256):
        p = os.path.join(root, f)
        hh = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                hh.update(b)
        assert hh.hexdigest() == h, f"Phase 1.3C output changed: {f}"
