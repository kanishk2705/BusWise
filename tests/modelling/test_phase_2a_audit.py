"""Phase 2A final-audit tests. Synthetic checks of the bootstrap, plus checks on the real audit outputs when
BUSWISE_P2A_WORK / BUSWISE_P2A_OUT / BUSWISE_P2A_DET / BUSWISE_P2A_VALIDATION are set."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "audit"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "modelling"))
import phase_2a_final_audit as FA  # noqa: E402
import phase_2a_evaluate as E  # noqa: E402

ENV = {k: os.environ.get("BUSWISE_" + k) for k in ("P2A_WORK", "P2A_OUT", "P2A_DET", "P2A_VALIDATION")}
real = pytest.mark.skipif(not all(ENV.values()), reason="audit outputs not configured")


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    n = np.array([500, 30, 30, 5, 200])
    route = np.repeat(np.arange(5), n)
    D = pd.DataFrame({"route_code": route})
    D["viol_historical_average"] = rng.exponential(5, len(D))
    D["viol_m2"] = D.viol_historical_average - 1.0 * (route == 0)
    D["viol_same"] = D.viol_historical_average
    return D, n


def test_bootstrap_paired_and_route_level():
    D, n = _toy()
    out, nr = FA.route_bootstrap(D, ["historical_average", "m2", "same"], 400, 7)
    assert nr == 5
    # identical model -> paired difference exactly 0 in every resample
    assert out["same"]["diff_violation_vs_HA_ci"] == (0.0, 0.0)
    # resampling routes with replacement and keeping whole routes: reproduce one resample by hand
    rng = np.random.default_rng(7)
    idx = rng.integers(0, 5, size=(400, 5))
    nb = n[idx].sum(1)
    s_ha = np.bincount(D.route_code, weights=D.viol_historical_average)
    s_m2 = np.bincount(D.route_code, weights=D.viol_m2)
    d = (s_m2 - s_ha)[idx].sum(1) / nb
    assert np.isclose(out["m2"]["diff_violation_vs_HA_ci"][0], np.quantile(d, 0.025))
    assert out["m2"]["diff_violation_vs_HA_ci"][1] <= 0      # m2 is never worse than HA on any route


def test_original_bootstrap_matches_independent_reimplementation():
    D, _ = _toy(3)
    a = E.boot_diff(D, ["historical_average", "m2"], "historical_average", 300, 11)
    b, _ = FA.route_bootstrap(D, ["historical_average", "m2"], 300, 11)
    assert np.allclose(a["m2"][:2], b["m2"]["diff_violation_vs_HA_ci"])
    assert np.allclose(a["m2"][2:], b["m2"]["mean_violation_ci"])


@real
def test_sensitivity_all_view_equals_frozen_comparison():
    S = json.load(open(os.path.join(ENV["P2A_OUT"], "audit", "phase_2a_nonpositive_summary.json")))
    assert S["sensitivity_all_view_matches_frozen_table"]
    assert S["rows"] == 45 and S["all_in_phase_1_3b_inversion_list"] and S["all_midpoint_order_inverted"]


@real
def test_nonpositive_rows_traced_and_counted():
    T = pd.read_csv(os.path.join(ENV["P2A_OUT"], "audit", "phase_2a_nonpositive_targets_trace.csv"))
    P = pq.read_table(os.path.join(ENV["P2A_WORK"], "rows.parquet"), columns=["rid", "travel_time_upper_s"]).to_pandas()
    assert set(T.rid) == set(P.rid[P.travel_time_upper_s <= 0])
    assert (T.segment_length_m < 0).all() and (T.travel_time_upper_s == 0).all()


@real
def test_bootstrap_uses_2000_resamples_and_reproduces_frozen_b200():
    B = pd.read_csv(os.path.join(ENV["P2A_OUT"], "audit", "phase_2a_bootstrap_robustness.csv"))
    assert (B.B >= 2000).all()
    assert B.B200_recomputation_matches_frozen.all()


@real
def test_frozen_predictions_unchanged():
    man = pd.read_csv(os.path.join(ENV["P2A_VALIDATION"], "phase_2a_manifest_sha256.csv"))
    for f in ("modelling_phase2a/artifacts/test_predictions_all.parquet", "modelling_phase2a/artifacts/test_predictions_core.parquet",
              "modelling_phase2a/artifacts/achar_test_predictions.parquet", "modelling_phase2a/artifacts/lightgbm_interval.txt",
              "modelling_phase2a/artifacts/lightgbm_midpoint_l1.txt", "modelling_phase2a/model_comparison.csv"):
        want = man.loc[man.file == f, "sha256"].iloc[0]
        got = hashlib.sha256(open(os.path.join("/home/claude/results", f), "rb").read()).hexdigest()
        assert got == want, f"frozen file changed: {f}"


@real
def test_route_feature_categorical_and_mapping_consistent():
    J = json.load(open(os.path.join(ENV["P2A_OUT"], "audit", "phase_2a_route_audit.json")))
    assert J["mapping"]["one_code_per_route_id"] and J["mapping"]["code_equals_rank_of_sorted_id"]
    for m in ("lightgbm_interval", "lightgbm_midpoint_l1"):
        assert J[m]["route_split_count"] == J[m]["categorical_route_splits"] > 0


@real
def test_pinned_lightgbm_configuration_is_reproducible():
    R = pd.DataFrame(json.load(open(os.path.join(ENV["P2A_DET"], "determinism_runs.json"))))
    for cfg in ("force_row_wise_2thr", "force_col_wise_2thr"):
        for kind in ("interval", "midpoint_l1"):
            g = R[(R.config == cfg) & (R.kind == kind)]
            assert len(g) == 3 and g.model_sha256.nunique() == 1, f"{cfg}/{kind} not reproducible"
    i = R[R.kind == "interval"]
    row = i[i.config == "force_row_wise_2thr"].model_sha256.iloc[0]
    col = i[i.config == "force_col_wise_2thr"].model_sha256.iloc[0]
    assert row != col            # histogram mode changes the interval-objective model bytes
    assert R.groupby(["config", "kind"]).apply(lambda g: g[g.replicate != "seed101_cpu_load"].model_sha256.nunique()).max() == 1   # hash seed has no effect
