"""Phase 2D scoring-script tests.

These tests run on synthetic fixtures with a mock booster and static inspection. They never load the real model,
never import LightGBM and never touch the real holdout data.
"""
import inspect
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixtures_2d as FX  # noqa: E402

S = FX.S
NAMES = list(S.T2B.BASE_FEATURES)


@pytest.fixture()
def env(tmp_path):
    R, pinned, exp = FX.build(str(tmp_path / "env"))
    return R, pinned, exp, str(tmp_path / "out")


def run(env, **kw):
    R, pinned, exp, out = env
    log = kw.pop("log", None)
    out = kw.pop("out", out)
    return S.one_time_run(R, out, pinned, exp, booster_factory=FX.factory(NAMES, log=log), **kw)


def expect_stop(env, log, pattern):
    with pytest.raises(S.PreflightError, match=pattern):
        run(env, log=log)
    assert "model_loaded" not in log, "the model was loaded although a precondition failed"


# ---------------------------------------------------------------- full path on fixtures
def test_fixture_run_end_to_end(env):
    log = []
    res = run(env, log=log)
    assert log == ["model_loaded"], "model must be loaded exactly once"
    assert set(res) == {"primary", "sensitivity"}
    assert res["primary"]["overall"][S.MODEL_KEY]["n"] == env[2]["n_labels"]
    assert res["sensitivity"]["note"].startswith("SENSITIVITY ANALYSIS")
    assert "lightgbm" not in sys.modules


# ---------------------------------------------------------------- 1. hash and protocol
def test_hash_mismatch_stops_before_model_load(env):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["labels"][1])
    D = pd.read_parquet(p)
    D.loc[0, "travel_time_upper_s"] += 1
    D.to_parquet(p, index=False)
    expect_stop(env, [], "input hash mismatch: labels")


@pytest.mark.parametrize("role", ["model", "features_primary", "features_alternative", "freeze_record", "protocol", "code_phase_2a_common"])
def test_every_pinned_role_is_checked(env, role):
    R, pinned, exp, out = env
    q = dict(pinned)
    q[role] = (pinned[role][0], pinned[role][1], "0" * 64)
    with pytest.raises(S.PreflightError, match=f"input hash mismatch: {role}"):
        S.one_time_run(R, out, q, exp, booster_factory=FX.factory(NAMES))


def test_protocol_version_mismatch_stops(env):
    R, pinned, exp, out = env
    p = os.path.join(R["repo"], pinned["protocol"][1])
    open(p, "w").write(FX.PROTOCOL_TEXT.replace("Protocol version 1.0 (frozen)", "Protocol version 1.1 (frozen)"))
    q = FX.repin(pinned, R, "protocol")
    log = []
    with pytest.raises(S.PreflightError, match="not version 1.0"):
        S.one_time_run(R, out, q, exp, booster_factory=FX.factory(NAMES, log=log))
    assert not log


def test_script_pins_the_protocol_hash_and_paths_recorded_in_the_protocol():
    text = open(os.path.join(FX.REPO, "reports/phase_2c/phase_2c_evaluation_protocol.md")).read()
    for role in ("model", "labels", "features_primary", "features_alternative"):
        assert S.PINNED[role][2] in text, f"{role} hash not the one written in protocol v1.0"
        assert os.path.basename(S.PINNED[role][1]) in text
    assert S.PINNED["protocol"][2] == FX.sha(os.path.join(FX.REPO, "reports/phase_2c/phase_2c_evaluation_protocol.md"))


def test_frozen_manifest_and_raw_changes_stop(env):
    R, pinned, exp, out = env
    open(os.path.join(R["results"], "routes_phase1_3a", "frozen", "manifest_1_3a.csv"), "a").write("x")
    expect_stop(env, [], "frozen file changed")


# ---------------------------------------------------------------- 2. rows, joins, population, subgroups
def _rewrite_features(env, role, fn):
    R, pinned, exp, out = env
    p = os.path.join(R["work"], pinned[role][1])
    F = fn(pd.read_parquet(p))
    F.to_parquet(p, index=False)
    return (R, FX.repin(pinned, R, role), exp, out)


@pytest.mark.parametrize("change,pattern", [
    (lambda F: F.iloc[1:], "feature rows vs"),
    (lambda F: pd.concat([F, F.iloc[:1]], ignore_index=True), "feature rows vs"),
    (lambda F: pd.concat([F.iloc[1:], F.iloc[1:2]], ignore_index=True), "duplicate holdout_rid"),
    (lambda F: F.assign(holdout_rid=F.holdout_rid.where(F.index != 0, 999999)), "same holdout_rid set"),
    (lambda F: F.assign(pair_id=np.roll(F.pair_id.to_numpy(), 1)), "key field pair_id"),
])
def test_missing_duplicated_orphaned_or_misjoined_rows_stop(env, change, pattern):
    e = _rewrite_features(env, "features_primary", change)
    expect_stop(e, [], pattern)


def test_changed_label_population_stops(env):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["labels"][1])
    pd.read_parquet(p).iloc[1:].to_parquet(p, index=False)
    expect_stop((R, FX.repin(pinned, R, "labels"), exp, out), [], "label population changed")


def test_duplicate_label_ids_stop(env):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["labels"][1])
    D = pd.read_parquet(p)
    D.loc[1, "holdout_rid"] = D.loc[0, "holdout_rid"]
    D.to_parquet(p, index=False)
    expect_stop((R, FX.repin(pinned, R, "labels"), exp, out), [], "duplicate holdout_rid in labels")


@pytest.mark.parametrize("col,pattern", [("flag_nonpositive_segment_length", "subgroup counts differ"),
                                         ("segment_unseen_in_frozen_rows", "subgroup counts differ")])
def test_incorrect_subgroup_counts_stop(env, col, pattern):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["labels"][1])
    D = pd.read_parquet(p)
    i = D.index[~D[col]][0]
    D.loc[i, col] = True
    D.to_parquet(p, index=False)
    expect_stop((R, FX.repin(pinned, R, "labels"), exp, out), [], pattern)


def test_status_relabel_stops(env):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["labels"][1])
    D = pd.read_parquet(p)
    i = D.index[D.attachment_status == "ambiguous_attachment"][0]
    D.loc[i, "attachment_status"] = "strong_attachment"
    D.to_parquet(p, index=False)
    expect_stop((R, FX.repin(pinned, R, "labels"), exp, out), [], "attachment status differ")


def test_expected_counts_are_the_frozen_reconciliation():
    assert S.EXPECTED["n_labels"] == 3302804
    assert sum(S.EXPECTED["dates"].values()) == 3302804 and sum(S.EXPECTED["status"].values()) == 3302804
    assert S.EXPECTED["subgroup_n"] == {"status_strong_attachment": 1582097, "status_acceptable_with_caution": 729732, "status_partial_run": 649981,
                                        "status_ambiguous_attachment": 340994, "nonpositive_geometry": 3350, "nonpositive_geometry_upper_le_0": 16,
                                        "unseen_segment_history": 1452}
    st, _ = S.check_reconciliation(os.path.join(FX.REPO, "reports/phase_2c/review/phase_2c_status_reconciliation.csv"))
    assert st == S.EXPECTED["status"]


# ---------------------------------------------------------------- 3. feature interface
def test_feature_order_mismatch_stops(env):
    R, pinned, exp, out = env
    p = os.path.join(R["repo"], pinned["freeze_record"][1])
    fr = json.load(open(p))
    fr["features"] = fr["features"][1:] + fr["features"][:1]
    json.dump(fr, open(p, "w"))
    expect_stop((R, FX.repin(pinned, R, "freeze_record"), exp, out), [], "freeze-record features differ")


def test_model_header_mismatch_stops(env):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["model"][1])
    open(p, "w").write("feature_names=" + " ".join(NAMES[::-1]) + "\n")
    fp = os.path.join(R["repo"], pinned["freeze_record"][1])
    fr = json.load(open(fp))
    fr["model_sha256"] = FX.sha(p)
    json.dump(fr, open(fp, "w"))
    q = FX.repin(FX.repin(pinned, R, "model"), R, "freeze_record")
    expect_stop((R, q, exp, out), [], "model file feature names differ")


def test_feature_dtype_mismatch_stops(env):
    e = _rewrite_features(env, "features_primary", lambda F: F.assign(pb_mid=F.pb_mid.astype(np.float64)))
    expect_stop(e, [], "not float32")


def test_missing_feature_column_stops(env):
    e = _rewrite_features(env, "features_alternative", lambda F: F.drop(columns=["up_ratio1"]))
    expect_stop(e, [], "columns missing")


def test_loaded_model_interface_checked(env):
    log = []
    with pytest.raises(S.PreflightError, match="trees"):
        R, pinned, exp, out = env
        S.one_time_run(R, out, pinned, exp, booster_factory=FX.factory(NAMES, trees=500, log=log))
    with pytest.raises(S.PreflightError, match="feature names differ"):
        S.one_time_run(R, out + "2", pinned, exp, booster_factory=FX.factory(NAMES[::-1]), rerun_reason="test")


def test_ha_init_must_equal_frozen_chain(env):
    e = _rewrite_features(env, "features_primary", lambda F: F.assign(ha_init=F.ha_init * 1.01))
    expect_stop(e, [], "ha_init differs")


# ---------------------------------------------------------------- 4. primary / sensitivity separation
def test_primary_and_alternative_cannot_be_interchanged(env):
    R, pinned, exp, out = env
    q = dict(pinned)
    q["features_primary"], q["features_alternative"] = pinned["features_alternative"], pinned["features_primary"]
    with pytest.raises(S.PreflightError, match="interchanged"):
        S.one_time_run(R, out, q, exp, booster_factory=FX.factory(NAMES))


def test_same_file_for_both_roles_stops(env):
    R, pinned, exp, out = env
    q = dict(pinned)
    q["features_alternative"] = pinned["features_primary"]
    with pytest.raises(S.PreflightError, match="same file"):
        S.one_time_run(R, out, q, exp, booster_factory=FX.factory(NAMES))


def test_results_carry_their_own_inputs(env):
    R, pinned, exp, out = env
    res = run(env)
    assert res["primary"]["features_sha256"] == pinned["features_primary"][2] and res["primary"]["history_cap"] == "2026-12-18"
    assert res["sensitivity"]["features_sha256"] == pinned["features_alternative"][2] and res["sensitivity"]["history_cap"] == "2026-12-03"
    assert res["primary"]["prediction_sha256"]["model"] != res["sensitivity"]["prediction_sha256"]["model"]
    M = json.load(open(os.path.join(out, "phase_2d_holdout_metrics.json")))
    assert M["primary"]["analysis"] == "primary" and M["sensitivity"]["analysis"] == "sensitivity"


# ---------------------------------------------------------------- 5. model loading order, no training
def test_model_cannot_load_without_preflight_token(env):
    with pytest.raises(S.PreflightError, match="preflight has not passed"):
        S.load_frozen_model(None, "x", NAMES, FX.factory(NAMES))
    with pytest.raises(S.PreflightError, match="only be created by preflight"):
        S.PreflightPassed({}, object())


def test_model_loaded_once_after_preflight(env, monkeypatch):
    order = []
    real = S.preflight

    def spy(*a, **k):
        r = real(*a, **k)
        order.append("preflight_done")
        return r
    monkeypatch.setattr(S, "preflight", spy)
    run(env, log=order)
    assert order == ["preflight_done", "model_loaded"]
    assert len([b for b in FX.MockBooster.instances if b.path.endswith("model.txt")]) >= 1


FORBIDDEN = [r"lgb\.train", r"\.train\(", r"Dataset\(", r"\.refit\(", r"(?<!\bh)\.update\(", r"lgb\.cv", r"\.fit\(", r"num_boost_round", r"save_model",
             r"init_model", r"set_params", r"\.add_valid", r"keep_training_booster", r"\.rollback_one_iter"]


def test_script_cannot_train_refit_or_tune():
    src = open(FX.SCRIPT).read()
    for pat in FORBIDDEN:
        assert not re.search(pat, src), f"scoring script contains {pat}"
    assert "import lightgbm" in inspect.getsource(S.load_frozen_model)        # the only LightGBM import
    assert src.count("import lightgbm") == 1
    assert src.count("lgb.Booster(model_file=") == 1


def test_dry_run_never_imports_lightgbm():
    src = inspect.getsource(S.main)
    dry = src.split("    token, L, feats = preflight(R)\n")[-1]
    for call in ("load_frozen_model(", "run_scoring(", "one_time_run(", "import lightgbm"):
        assert call not in dry
    assert "import lightgbm" not in inspect.getsource(S.preflight)


def test_execute_requires_protocol_and_script_hash():
    with pytest.raises(S.PreflightError, match="protocol-sha256"):
        S.main(["--execute"])
    with pytest.raises(S.PreflightError, match="script-sha256"):
        S.main(["--execute", "--protocol-sha256", S.PINNED["protocol"][2], "--script-sha256", "0" * 64])


# ---------------------------------------------------------------- 6. frozen functions
def test_prediction_formula_is_phase_2b_predict():
    src = inspect.getsource(S.T2B.predict)
    assert 'np.maximum(np.exp(np.log(D["ha"]) + bst.predict(X, raw_score=True)), 1.0)' in src
    ha, raw = np.array([1.0, 30.0, 200.0, 5.0]), np.array([-9.0, 0.1, -0.2, 0.0])
    assert np.array_equal(S.prediction(ha, raw), np.maximum(np.exp(np.log(ha) + raw), 1.0))
    assert 'X = F[names].to_numpy(np.float32)' in inspect.getsource(S.score)
    assert 'X.append(R[BASE_FEATURES].to_numpy(np.float32))' in inspect.getsource(S.T2B.build_rows)


def test_frozen_metric_and_bootstrap_are_called_with_protocol_settings(env, monkeypatch):
    calls = {"metrics": 0, "boot": []}
    real_m, real_b = S.C2A.interval_metrics, S.A2A.route_bootstrap

    def m(*a, **k):
        calls["metrics"] += 1
        return real_m(*a, **k)

    def b(D, models, B, seed):
        calls["boot"].append((tuple(models), B, seed, len(D), D.route_code.to_numpy(dtype=object).copy()))
        return real_b(D, models, B, seed)
    monkeypatch.setattr(S.C2A, "interval_metrics", m)
    monkeypatch.setattr(S.A2A, "route_bootstrap", b)
    run(env)
    assert calls["metrics"] > 0
    L = pd.read_parquet(os.path.join(env[0]["results"], env[1]["labels"][1])).sort_values("holdout_rid")
    for c in calls["boot"]:                               # clusters are the label routes, row-aligned
        assert (c[4] == L.route_id.to_numpy(dtype=object)).all()
    n = env[2]["n_labels"]
    # primary + reproducibility re-run, sensitivity + re-run; every call on the full population
    assert [c[:4] for c in calls["boot"]] == [((S.HA_KEY, S.MODEL_KEY), 2000, 2026, n)] * 4
    assert S.HA_CHAIN == ["segment x hour", "segment", "pace"] and S.HA_MIN_COUNT == 3
    assert inspect.getsource(S.M2A.ha_init).count('["segment x hour", "segment", "pace"], 3') == 1


def test_metrics_equal_direct_frozen_computation(env):
    R, pinned, exp, out = env
    run(env)
    P = pd.read_parquet(os.path.join(out, "phase_2d_predictions_primary.parquet"))
    M = json.load(open(os.path.join(out, "phase_2d_holdout_metrics.json")))
    d = S.C2A.interval_metrics(P.pred_model, P.travel_time_lower_s, P.travel_time_upper_s)
    assert M["primary"]["overall"][S.MODEL_KEY] == pytest.approx(d)
    h = S.C2A.interval_metrics(P.pred_ha, P.travel_time_lower_s, P.travel_time_upper_s)
    assert M["primary"]["overall"][S.HA_KEY] == pytest.approx(h)
    assert len(P) == exp["n_labels"] and P.holdout_rid.is_unique                      # no row filtering
    for k, n in exp["subgroup_n"].items():
        assert M["primary"]["subgroups"][k][S.MODEL_KEY]["n"] == n
    for col in S.BREAKDOWNS:
        assert sum(v[S.MODEL_KEY]["n"] for v in M["primary"]["breakdowns"][col].values()) == exp["n_labels"]


# ---------------------------------------------------------------- 7. writes, schema, reproducibility
def test_does_not_write_to_inputs_and_refuses_existing_output(env):
    R, pinned, exp, out = env
    before = {k: FX.sha(S.path_of(v, R)) for k, v in pinned.items()}
    run(env)
    assert {k: FX.sha(S.path_of(v, R)) for k, v in pinned.items()} == before
    R2, pinned2, exp2 = FX.build(os.path.join(os.path.dirname(out), "env2"))
    os.makedirs(out + "_x")
    with pytest.raises(S.PreflightError, match="exists"):
        S.one_time_run(R2, out + "_x", pinned2, exp2, booster_factory=FX.factory(NAMES))
    os.makedirs(out + "_y.partial")
    with pytest.raises(S.PreflightError, match="exists"):
        S.one_time_run(R2, out + "_y", pinned2, exp2, booster_factory=FX.factory(NAMES))
    R, pinned, exp = R2, pinned2, exp2
    for inside in (os.path.join(R["work"], "p2c", "scores"), os.path.join(R["work"], "holdout_raw_2b", "x"), os.path.join(R["repo"], "out"),
                   os.path.join(R["results"], "routes_phase1_3a", "frozen", "x")):
        with pytest.raises(S.PreflightError, match="inside the protected input folder"):
            S.one_time_run(R, inside, pinned, exp, booster_factory=FX.factory(NAMES))
    with pytest.raises(S.PreflightError, match="ledger folder"):
        S.one_time_run(R, os.path.join(R["results"], "holdout_phase2d"), pinned, exp, booster_factory=FX.factory(NAMES))
    assert not S.ledger_markers(os.path.join(R["results"], "holdout_phase2d")), "refused runs must not leave a marker"
    with pytest.raises(FileExistsError):
        S.write_new(os.path.join(out, "phase_2d_holdout_metrics.json"), lambda f: f.write(b"x"))


def test_output_schema(env):
    R, pinned, exp, out = env
    run(env)
    schema = json.load(open(os.path.join(FX.REPO, "reports/phase_2d/phase_2d_scoring_output_schema.json")))
    files = set(os.listdir(out))
    assert files == set(schema["files"]), files
    for f, spec in schema["files"].items():
        p = os.path.join(out, f)
        if f.endswith(".parquet"):
            P = pd.read_parquet(p)
            assert list(P.columns) == [c["name"] for c in spec["columns"]]
            assert len(P) == exp["n_labels"]
        elif f.endswith(".csv"):
            assert list(pd.read_csv(p, nrows=1).columns) == spec["columns"]
        else:
            J = json.load(open(p))
            for k in spec["required_keys"]:
                cur = J
                for part in k.split("."):
                    assert part in cur, f"{f}: {k}"
                    cur = cur[part]


def test_reproducible_on_fixtures(env, tmp_path):
    R, pinned, exp, out = env
    r1 = run(env)
    R2, pinned2, exp2 = FX.build(str(tmp_path / "env_b"))            # an independent copy built from the same seed
    r2 = S.one_time_run(R2, str(tmp_path / "out2"), pinned2, exp2, booster_factory=FX.factory(NAMES))
    for a in ("primary", "sensitivity"):
        assert r1[a]["prediction_sha256"] == r2[a]["prediction_sha256"]
        assert json.dumps(r1[a]["bootstrap"], sort_keys=True) == json.dumps(r2[a]["bootstrap"], sort_keys=True)
    a = open(os.path.join(out, "phase_2d_holdout_metrics.json"), "rb").read()
    b = open(os.path.join(str(tmp_path / "out2"), "phase_2d_holdout_metrics.json"), "rb").read()
    assert a == b


def test_nondeterministic_model_is_caught(env):
    class Flaky(FX.MockBooster):
        n = 0

        def predict(self, X, raw_score=False):
            Flaky.n += 1
            return super().predict(X, raw_score) + (1e-9 if Flaky.n > 1 else 0.0)
    R, pinned, exp, out = env
    with pytest.raises(S.PreflightError, match="not deterministic"):
        S.one_time_run(R, out, pinned, exp, booster_factory=lambda p: Flaky(p, NAMES))


# ---------------------------------------------------------------- 8. review pass 1 findings
def test_post_run_reverification_catches_input_change(env):
    R, pinned, exp, out = env

    def tamper(path):
        open(os.path.join(R["repo"], pinned["status_reconciliation"][1]), "a").write("\n")
        return FX.MockBooster(path, NAMES)
    with pytest.raises(S.PreflightError, match="input hash mismatch: status_reconciliation"):
        S.one_time_run(R, out, pinned, exp, booster_factory=tamper)
    assert not os.path.exists(out), "no output may be written when the post-run check fails"


def test_post_run_reverification_covers_raw_and_frozen(env):
    R, pinned, exp, out = env

    def tamper(path):
        open(os.path.join(R["work"], "holdout_raw_2b", "positions_2026-12-19.parquet"), "ab").write(b"x")
        return FX.MockBooster(path, NAMES)
    with pytest.raises(S.PreflightError, match="raw holdout file"):
        S.one_time_run(R, out, pinned, exp, booster_factory=tamper)


def test_raw_file_change_stops(env):
    R, pinned, exp, out = env
    open(os.path.join(R["work"], "holdout_raw_2b", "positions_2026-12-18.parquet"), "ab").write(b"x")
    expect_stop(env, [], "raw holdout file missing or changed")


def test_status_by_date_reconciliation_checked(env):
    R, pinned, exp, out = env
    p = os.path.join(R["repo"], pinned["status_reconciliation"][1])
    rows = open(p).read().splitlines()
    i = next(j for j, r in enumerate(rows) if r.startswith("status_by_date"))
    parts = rows[i].split(",")
    parts[2] = str(int(parts[2]) + 1)
    rows[i] = ",".join(parts)
    open(p, "w").write("\n".join(rows) + "\n")
    expect_stop((R, FX.repin(pinned, R, "status_reconciliation"), exp, out), [], "by status and date")


def test_ha_level_checked(env):
    e = _rewrite_features(env, "features_primary", lambda F: F.assign(ha_level=np.where(F.index == 0, "pace" if F.ha_level[0] != "pace" else "segment", F.ha_level)))
    expect_stop(e, [], "ha_level differs")


def test_nan_ha_value_stops(env):
    def f(F):
        i = F.index[F.ha_level == "pace"][0] if (F.ha_level == "pace").any() else 0
        F.loc[i, ["h_segh_n", "h_seg_n"]] = 0
        F.loc[i, "h_pace_len"] = np.nan
        p, lv = S.M2A.ha_predict(F, S.HA_CHAIN, S.HA_MIN_COUNT)
        return F.assign(ha_init=p, ha_level=lv.astype(str))
    e = _rewrite_features(env, "features_primary", f)
    expect_stop(e, [], "non-finite")


def test_lightgbm_distribution_pin_checked_in_preflight(env):
    R, pinned, exp, out = env
    log = []
    with pytest.raises(S.PreflightError, match="LightGBM distribution 4.6.0"):
        S.one_time_run(R, out, pinned, exp, booster_factory=FX.factory(NAMES, log=log), require_lightgbm=True, version_of=lambda n: "4.6.0")
    assert not log
    with pytest.raises(S.PreflightError, match="LightGBM distribution None"):
        S.one_time_run(R, out, pinned, exp, booster_factory=FX.factory(NAMES), require_lightgbm=True, version_of=lambda n: None)


def test_lightgbm_module_version_checked_at_load(env, monkeypatch):
    import types
    fake = types.ModuleType("lightgbm")
    fake.__version__ = "4.6.0"
    fake.Booster = lambda model_file: FX.MockBooster(model_file, NAMES)
    monkeypatch.setitem(sys.modules, "lightgbm", fake)
    R, pinned, exp, out = env
    with pytest.raises(S.PreflightError, match="git gate record missing"):
        S.one_time_run(R, out, pinned, exp, booster_factory=None)
    with pytest.raises(S.PreflightError, match="LightGBM 4.6.0 != pinned 4.7.0"):
        S.one_time_run(R, out, pinned, exp, booster_factory=None, extra={"git": {"head": "test"}})
    fake.__version__ = "4.7.0"
    fake.__file__ = "/tmp/elsewhere/lightgbm.py"
    with pytest.raises(S.PreflightError, match="not the installed distribution|distribution not installed"):
        S.one_time_run(R, out + "b", pinned, exp, booster_factory=None, extra={"git": {"head": "test"}}, rerun_reason="test")
    led = os.path.join(R["results"], "holdout_phase2d")
    assert len(S.ledger_markers(led)) == 2 and all(os.path.exists(m.replace(".json", ".model_loaded.json")) is False for m in S.ledger_markers(led))


def test_module_origin_check():
    import types
    m = types.ModuleType("lightgbm")
    m.__file__ = "/opt/site-packages/lightgbm/__init__.py"
    rec = {}
    S.check_module_origin(m, rec, dist_root="/opt/site-packages")
    assert rec["lightgbm_module_file"].endswith("__init__.py") and rec["python_executable"]
    m.__file__ = "/home/claude/buswise/scripts/audit/lightgbm.py"
    with pytest.raises(S.PreflightError, match="not the installed distribution"):
        S.check_module_origin(m, {}, dist_root="/opt/site-packages")


def test_model_file_change_after_preflight_stops(env, monkeypatch):
    R, pinned, exp, out = env
    real = S.preflight
    log = []

    def spy(*a, **k):
        r = real(*a, **k)
        open(os.path.join(R["results"], pinned["model"][1]), "a").write("x")
        return r
    monkeypatch.setattr(S, "preflight", spy)
    with pytest.raises(S.PreflightError, match="model file changed after preflight"):
        S.one_time_run(R, out, pinned, exp, booster_factory=FX.factory(NAMES, log=log))
    assert not log


def test_ha_reference_is_stored_ha_init_floored(env):
    R, pinned, exp, out = env
    run(env)
    P = pd.read_parquet(os.path.join(out, "phase_2d_predictions_primary.parquet"))
    F = pd.read_parquet(os.path.join(R["work"], pinned["features_primary"][1])).set_index("holdout_rid").loc[P.holdout_rid]
    assert np.array_equal(P.pred_ha.to_numpy(), np.maximum(F.ha_init.to_numpy(), 1.0))
    assert np.array_equal(P.pred_model.to_numpy(), np.maximum(np.exp(np.log(F.ha_init.to_numpy()) + P.raw_score.to_numpy()), 1.0))
    P2 = pd.read_parquet(os.path.join(out, "phase_2d_predictions_sensitivity.parquet"))
    F2 = pd.read_parquet(os.path.join(R["work"], pinned["features_alternative"][1])).set_index("holdout_rid").loc[P2.holdout_rid]
    assert np.array_equal(P2.pred_ha.to_numpy(), np.maximum(F2.ha_init.to_numpy(), 1.0))


@pytest.mark.parametrize("edit,pattern", [
    (lambda fr: fr.update(route_policy={"variant": "grouped_regularised"}), "no-route-feature"),
    (lambda fr: fr.update(features=fr["features"][:-1] + ["seg"]), "seg is a model input"),
    (lambda fr: fr.update(model_sha256="0" * 64), "model_sha256 differs"),
    (lambda fr: fr.update(rounds=789), "rounds or LightGBM version"),
])
def test_freeze_record_fields_checked(env, edit, pattern):
    R, pinned, exp, out = env
    p = os.path.join(R["repo"], pinned["freeze_record"][1])
    fr = json.load(open(p))
    edit(fr)
    json.dump(fr, open(p, "w"))
    expect_stop((R, FX.repin(pinned, R, "freeze_record"), exp, out), [], pattern)


def test_upper_le_0_subgroup_uses_le(env):
    R, pinned, exp, out = env
    run(env)
    M = json.load(open(os.path.join(out, "phase_2d_holdout_metrics.json")))
    assert M["primary"]["subgroups"]["nonpositive_geometry_upper_le_0"][S.MODEL_KEY]["n"] == 1     # the fixture row has upper == 0


@pytest.mark.parametrize("change,pattern", [
    (lambda D: D.assign(non_positive_lower=~D.non_positive_lower), "non_positive_lower disagrees"),
    (lambda D: D.assign(cutoff_hour_ist=D.cutoff_hour_ist.astype(float)), "not an integer"),
    (lambda D: D.assign(flag_nonpositive_segment_length=D.flag_nonpositive_segment_length.astype(object).where(D.index != 3, None)), "has nulls"),
    (lambda D: D.assign(segment_unseen_in_frozen_rows=D.segment_unseen_in_frozen_rows.astype("int8")), "is not boolean"),
    (lambda D: D.assign(travel_time_lower_s=np.where(D.index == 5, D.travel_time_upper_s + 1, D.travel_time_lower_s)), "lower bound above"),
    (lambda D: D.assign(travel_time_upper_s=np.where(D.index == 5, np.inf, D.travel_time_upper_s)), "non-finite bound"),
])
def test_label_column_integrity_stops(env, change, pattern):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["labels"][1])
    change(pd.read_parquet(p)).to_parquet(p, index=False)
    expect_stop((R, FX.repin(pinned, R, "labels"), exp, out), [], pattern)


def test_non_finite_model_output_stops(env):
    class Bad(FX.MockBooster):
        def predict(self, X, raw_score=False):
            r = super().predict(X, raw_score)
            r[0] = np.nan
            return r
    R, pinned, exp, out = env
    with pytest.raises(S.PreflightError, match="not finite"):
        S.one_time_run(R, out, pinned, exp, booster_factory=lambda p: Bad(p, NAMES))


def test_breakdowns_cover_every_row(env, monkeypatch):
    R, pinned, exp, out = env
    real = S.prediction_frame

    def pf(*a, **k):
        D = real(*a, **k)
        D["ha_level"] = D.ha_level.where(D.index != 2, None)
        return D
    monkeypatch.setattr(S, "prediction_frame", pf)
    res = run(env)
    assert sum(v[S.MODEL_KEY]["n"] for v in res["primary"]["breakdowns"]["ha_level"].values()) == exp["n_labels"]


def test_context_copied_and_labelled(env):
    R, pinned, exp, out = env
    run(env)
    M = json.load(open(os.path.join(out, "phase_2d_holdout_metrics.json")))
    c = M["context"]
    assert c["label"].startswith("CONTEXT ONLY") and "not holdout" in c["phase_2b_validation"]["label"] and "not holdout" in c["phase_2b_historical_benchmark"]["label"]
    assert {r["experiment"] for r in c["phase_2b_validation"]["rows"]} == {"E3_075"} and len(c["phase_2b_validation"]["rows"]) == 2
    assert c["phase_2b_validation"]["source_sha256"] == pinned["context_validation"][2]


def test_runs_once_across_output_folders(env, tmp_path):
    R, pinned, exp, out = env
    run(env)
    with pytest.raises(S.PreflightError, match="already started once"):
        S.one_time_run(R, str(tmp_path / "another"), pinned, exp, booster_factory=FX.factory(NAMES))
    with pytest.raises(S.PreflightError, match="no earlier scoring marker"):
        S.one_time_run(R, str(tmp_path / "x"), pinned, exp, booster_factory=FX.factory(NAMES), rerun_reason="r", ledger_dir=str(tmp_path / "empty"))


def test_rerun_refused_after_a_finished_run(env, tmp_path):
    R, pinned, exp, out = env
    run(env)
    with pytest.raises(S.PreflightError, match="already finished"):
        S.one_time_run(R, str(tmp_path / "o2"), pinned, exp, booster_factory=FX.factory(NAMES), rerun_reason="crash")


class Shifted(FX.MockBooster):
    def predict(self, X, raw_score=False):
        return super().predict(X, raw_score) + 0.001


@pytest.mark.parametrize("fail_at", ["rename", "metrics"])
def test_rerun_must_reproduce_predictions_left_by_a_failed_attempt(env, tmp_path, monkeypatch, fail_at):
    R, pinned, exp, out = env
    real_rename, real_write = S.os.rename, S.write_new

    def boom_rename(a, b):
        raise OSError("simulated failure after all outputs")

    def boom_write(path, writer):
        if path.endswith("phase_2d_holdout_metrics.json"):
            raise OSError("simulated failure writing metrics")
        return real_write(path, writer)
    if fail_at == "rename":
        monkeypatch.setattr(S.os, "rename", boom_rename)
    else:
        monkeypatch.setattr(S, "write_new", boom_write)
    with pytest.raises(OSError):
        run(env)
    monkeypatch.setattr(S.os, "rename", real_rename)
    monkeypatch.setattr(S, "write_new", real_write)
    assert not os.path.exists(out) and os.path.isdir(out + ".partial"), "an incomplete run must not look like a result"
    with pytest.raises(S.PreflightError, match="already started once"):
        S.one_time_run(R, str(tmp_path / "o1"), pinned, exp, booster_factory=FX.factory(NAMES))
    with pytest.raises(S.PreflightError, match="rerun predictions differ"):
        S.one_time_run(R, str(tmp_path / "o2"), pinned, exp, booster_factory=lambda p: Shifted(p, NAMES), rerun_reason="crash")
    res = S.one_time_run(R, str(tmp_path / "o3"), pinned, exp, booster_factory=FX.factory(NAMES), rerun_reason="crash")
    rr = json.load(open(str(tmp_path / "o3" / "phase_2d_run_record.json")))
    assert rr["rerun_reproduces_earlier_predictions"] is True and rr["prediction_sha256"] == {k: res[k]["prediction_sha256"] for k in res}


@pytest.mark.parametrize("fail_on", ["phase_2d_predictions_sensitivity.parquet", ".record.json"])
def test_rerun_after_partial_or_unrecorded_attempt(env, tmp_path, monkeypatch, fail_on):
    """Primary parquet only (pass 3 R1), or a complete output with the finished ledger record missing (R2)."""
    R, pinned, exp, out = env
    real_write = S.write_new

    def boom(path, writer):
        if path.endswith(fail_on):
            raise OSError("simulated failure")
        return real_write(path, writer)
    monkeypatch.setattr(S, "write_new", boom)
    with pytest.raises(OSError):
        run(env)
    monkeypatch.setattr(S, "write_new", real_write)
    if fail_on == ".record.json":
        assert os.path.isdir(out) and not os.path.exists(out + ".partial")
    else:
        assert os.listdir(out + ".partial") == ["phase_2d_predictions_primary.parquet"]
    with pytest.raises(S.PreflightError, match="rerun predictions differ"):
        S.one_time_run(R, str(tmp_path / "o2"), pinned, exp, booster_factory=lambda p: Shifted(p, NAMES), rerun_reason="crash")
    res = S.one_time_run(R, str(tmp_path / "o3"), pinned, exp, booster_factory=FX.factory(NAMES), rerun_reason="crash")
    assert res["primary"]["overall"][S.MODEL_KEY]["n"] == exp["n_labels"]


def test_unreadable_earlier_artefacts_refuse_clearly(env, tmp_path, monkeypatch):
    R, pinned, exp, out = env
    real_rename = S.os.rename
    monkeypatch.setattr(S.os, "rename", lambda a, b: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(OSError):
        run(env)
    monkeypatch.setattr(S.os, "rename", real_rename)
    os.remove(os.path.join(out + ".partial", "phase_2d_holdout_metrics.json"))
    open(os.path.join(out + ".partial", "phase_2d_predictions_primary.parquet"), "wb").write(b"truncated")
    with pytest.raises(S.PreflightError, match="cannot read what the earlier attempt left"):
        S.one_time_run(R, str(tmp_path / "o2"), pinned, exp, booster_factory=FX.factory(NAMES), rerun_reason="crash")


def test_model_loaded_note_and_ledger_required_for_real_model(env, monkeypatch):
    R, pinned, exp, out = env
    run(env)
    led = os.path.join(R["results"], "holdout_phase2d")
    m = S.ledger_markers(led)
    assert len(m) == 1 and os.path.exists(m[0].replace(".json", ".model_loaded.json"))
    token, L, feats = S.preflight(R, pinned, exp)
    with pytest.raises(S.PreflightError, match="only be scored through one_time_run"):
        S.run_scoring(token, L, feats, out + "z", R, pinned, booster_factory=None, exp=exp)


def test_imported_frozen_modules_are_the_pinned_files(env, monkeypatch):
    R, pinned, exp, out = env
    monkeypatch.setattr(S.M2A, "__file__", "/tmp/shadow/phase_2a_models.pyc")
    expect_stop(env, [], "is not the pinned file")


def test_failure_before_model_load_leaves_no_marker(env, tmp_path):
    R, pinned, exp, out = env
    p = os.path.join(R["repo"], pinned["freeze_record"][1])
    fr = json.load(open(p))
    fr["selection"]["fraction_choice"]["selected_experiment"] = "E9"
    json.dump(fr, open(p, "w"))
    q = FX.repin(pinned, R, "freeze_record")
    with pytest.raises(S.PreflightError, match="selected experiment missing"):
        S.one_time_run(R, out, q, exp, booster_factory=FX.factory(NAMES))
    assert not S.ledger_markers(os.path.join(R["results"], "holdout_phase2d"))


def test_context_is_the_exact_csv_text(env):
    R, pinned, exp, out = env
    p = os.path.join(R["results"], pinned["context_validation"][1])
    open(p, "w").write("stratum,value,n,coverage,mean_violation_s,experiment\nall,all,10,0.80656916956319183,6.308738414766968,E3_075\nall,all,9,,1.5,E0\n")
    q = FX.repin(pinned, R, "context_validation")
    S.one_time_run(R, out, q, exp, booster_factory=FX.factory(NAMES))
    M = json.load(open(os.path.join(out, "phase_2d_holdout_metrics.json")))
    row = M["context"]["phase_2b_validation"]["rows"][0]
    assert row["coverage"] == "0.80656916956319183" and row["mean_violation_s"] == "6.308738414766968"


def test_execute_refuses_non_default_results_root(monkeypatch):
    monkeypatch.setenv("BUSWISE_RESULTS", "/tmp/elsewhere")
    with pytest.raises(S.PreflightError, match="non-default results root"):
        S.main(["--execute", "--protocol-sha256", S.PINNED["protocol"][2], "--script-sha256", FX.sha(FX.SCRIPT)])


def _git_repo(tmp_path):
    import subprocess
    d = str(tmp_path / "g")
    os.makedirs(os.path.join(d, "a"))
    open(os.path.join(d, "a", "s.py"), "w").write("x = 1\n")
    open(os.path.join(d, "b.txt"), "w").write("b\n")
    for c in (["init", "-q"], ["add", "."], ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", d] + c, check=True, capture_output=True)
    head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return d, head


def test_git_gate(tmp_path):
    d, head = _git_repo(tmp_path)
    tracked = ["a/s.py", "b.txt"]
    assert S.verify_git(d, head, tracked, "a/s.py", no_untracked_in=("a",))["head"] == head
    with pytest.raises(S.PreflightError, match="not the reviewed commit"):
        S.verify_git(d, "0" * 40, tracked, "a/s.py")
    with pytest.raises(S.PreflightError, match="not the reviewed commit"):
        S.verify_git(d, None, tracked, "a/s.py")
    open(os.path.join(d, "u.py"), "w").write("")
    with pytest.raises(S.PreflightError, match="ls-files"):
        S.verify_git(d, head, tracked + ["u.py"], "a/s.py")
    open(os.path.join(d, "a", "s.py"), "a").write("y = 2\n")
    with pytest.raises(S.PreflightError, match="differs from HEAD"):
        S.verify_git(d, head, tracked, "a/s.py")
    nd = str(tmp_path / "not_a_repo_dir")
    os.makedirs(nd)
    with pytest.raises(S.PreflightError, match="git rev-parse HEAD failed"):
        S.verify_git(nd, head, tracked, "a/s.py")


def test_git_gate_untracked_file_in_import_folder(tmp_path):
    d, head = _git_repo(tmp_path)
    open(os.path.join(d, "a", "lightgbm.py"), "w").write("__version__ = '4.7.0'\n")
    with pytest.raises(S.PreflightError, match="untracked files"):
        S.verify_git(d, head, ["a/s.py", "b.txt"], "a/s.py", no_untracked_in=("a",))


def test_git_gate_other_tracked_changes(tmp_path):
    d, head = _git_repo(tmp_path)
    open(os.path.join(d, "b.txt"), "a").write("z\n")
    with pytest.raises(S.PreflightError, match="uncommitted changes"):
        S.verify_git(d, head, ["a/s.py"], "a/s.py")


def test_execute_path_wiring():
    src = inspect.getsource(S.main)
    ex = src.split("    if a.execute:")[1].split("    token, L, feats = preflight(R)")[0]
    for need in ("verify_git(REPO, a.reviewed_commit)", "require_lightgbm=True", "rerun_reason=a.rerun_after_technical_failure", "a.script_sha256 != sha(",
                 "BUSWISE_RESULTS"):
        assert need in ex
    assert S.TRACKED_FOR_EXECUTE[0] == S.SCRIPT_REL and "tests/holdout_2d/test_phase_2d_scoring.py" in S.TRACKED_FOR_EXECUTE


def test_real_inputs_are_never_used_by_these_tests():
    assert "lightgbm" not in sys.modules
    shutil.which("true")
