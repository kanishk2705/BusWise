"""Phase 2B synthetic tests: LightGBM configuration, cross-process determinism, training-only route mapping, unseen
routes, rare-route pooling, and exclusion of non-positive-upper labels from the likelihood."""
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling_2b"))
sys.path.insert(0, HERE)
import phase_2b_train as T  # noqa: E402
import checks_2b as K  # noqa: E402

CFG = T.load_cfg()


def test_lightgbm_parameters_are_pinned_and_deterministic():
    import lightgbm as lgb
    for v in ("none", "categorical_train_dict", "grouped_regularised"):
        p = T.lgb_params(CFG, v)
        assert K.check_lgb_config(p, lgb.__version__) == []
    assert T.lgb_params(CFG, "grouped_regularised")["min_data_per_group"] == 500


def test_version_pin_is_enforced(monkeypatch):
    import lightgbm as lgb
    monkeypatch.setattr(lgb, "__version__", "4.6.0")
    with pytest.raises(AssertionError):
        T.lgb_params(CFG, "none")


def test_categorical_dictionary_uses_training_routes_only_and_reserves_unseen():
    fit = np.array(["r3", "r1", "r2", "r1", "r3", "r3"], dtype=object)
    rd = T.route_dictionary(fit, "categorical_train_dict", CFG)
    assert rd["map"] == {"r1": 0, "r2": 1, "r3": 2} and rd["unseen_code"] == 3
    assert K.check_route_dict(rd, fit, "categorical_train_dict") == []
    assert K.check_unseen_mapping(T.route_feature, rd) == []
    v = T.route_feature(np.array(["r9", "r2"], dtype=object), rd)
    assert v.tolist() == [3.0, 1.0]


def test_grouped_dictionary_pools_rare_and_keeps_unseen_separate():
    fit = np.array(["big"] * 1000 + ["mid"] * 1000 + ["small"] * 999 + ["tiny"], dtype=object)
    rd = T.route_dictionary(fit, "grouped_regularised", CFG)
    assert rd["map"]["big"] == 0 and rd["map"]["mid"] == 1
    assert rd["map"]["small"] == rd["map"]["tiny"] == rd["rare_code"] == 2
    assert rd["unseen_code"] == 3
    assert K.check_route_dict(rd, fit, "grouped_regularised") == []


def test_dictionary_does_not_change_when_validation_routes_differ():
    fit = np.array(["a", "b", "b"], dtype=object)
    rd1 = T.route_dictionary(fit, "categorical_train_dict", CFG)
    # validation rows never enter route_dictionary; a leaked build would add their IDs
    leaked = T.route_dictionary(np.concatenate([fit, np.array(["v_only"], dtype=object)]), "categorical_train_dict", CFG)
    assert K.check_route_dict(rd1, fit, "categorical_train_dict") == []
    assert K.check_route_dict(leaked, fit, "categorical_train_dict") != []


def test_objective_without_excluded_rows_has_no_floor_and_finite_gradients():
    lo = np.array([10.0, -5.0, 40.0])
    up = np.array([30.0, 20.0, 80.0])
    f = T.objective(lo, up)
    g, h = f(np.log(np.array([15.0, 10.0, 60.0])), None)
    assert np.isfinite(g).all() and (h > 0).all()
    # the 1 s floor only matters for upper <= 0; with the exclusion such rows are not in the fit
    lo2, up2 = np.array([10.0, -5.0]), np.array([30.0, 0.0])
    g2, _ = T.objective(lo2, up2)(np.log(np.array([15.0, 10.0])), None)
    assert np.isfinite(g2).all()


SCRIPT = textwrap.dedent("""
    import sys, json, hashlib, numpy as np, lightgbm as lgb
    sys.path.insert(0, sys.argv[1]); import phase_2b_train as T
    rng = np.random.default_rng(0); n = 20000
    X = rng.normal(size=(n, 6)).astype(np.float32); X[:, 5] = rng.integers(0, 30, n)
    lo = np.exp(2 + 0.3 * X[:, 0]) ; up = lo * 1.5 + 5
    cfg = T.load_cfg(); p = T.lgb_params(cfg, "categorical_train_dict"); p["verbose"] = -1
    p["objective"] = T.objective(lo, up)
    d = lgb.Dataset(X, label=np.zeros(n), init_score=np.full(n, np.log(20.0)), categorical_feature=[5])
    b = lgb.train(p, d, num_boost_round=40)
    print(hashlib.sha256(b.model_to_string().encode()).hexdigest())
""")


def test_cross_process_determinism_on_synthetic_data(tmp_path):
    f = tmp_path / "fit.py"
    f.write_text(SCRIPT)
    outs = []
    for seed in ("1", "999"):
        r = subprocess.run([sys.executable, str(f), os.path.join(REPO, "scripts", "modelling_2b")], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONHASHSEED=seed))
        assert r.returncode == 0, r.stderr[-800:]
        outs.append(r.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


def test_config_predeclares_selection_and_holdout():
    c = CFG
    assert c["selection_rule"]["coverage_guard"].startswith("a candidate is eligible")
    assert "2026-12-18 .. 2026-12-23" in c["evaluation_boundary"]["untouched_holdout"]
    assert all(e.get("validation_seen") is False for e in c["change_log"])
    doc = open(os.path.join(REPO, "reports", "phase_2b", "phase_2b_evaluation_boundary.md")).read()
    assert "not unseen" in doc.lower() and "pre-registers 18–23 Dec" in doc
