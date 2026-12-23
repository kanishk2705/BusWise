"""Phase 2A synthetic tests: objective, interval median, Kalman availability, fallbacks, NNKF Jacobians and EKF."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "modelling"))
sys.path.insert(0, HERE)
import phase_2a_common as C  # noqa: E402
import phase_2a_models as M  # noqa: E402
import phase_2a_achar as A  # noqa: E402
import checks_2a as K  # noqa: E402


def test_pooled_median_minimises_total_violation():
    rng = np.random.default_rng(1)
    lo = rng.uniform(-20, 100, 41)
    up = lo + rng.uniform(40, 120, 41)
    st = C.pooled_stats(np.zeros(41, int), lo, up)
    grid = np.linspace(-50, 300, 35001)
    tot = np.array([C.violation(g, lo, up).sum() for g in grid])
    assert C.violation(st.q50[0], lo, up).sum() <= tot.min() + 1e-6


def test_interval_metrics_and_non_positive_rows():
    lo = np.array([10.0, -30.0, 50.0])
    up = np.array([60.0, 20.0, 90.0])
    pr = np.array([30.0, 5.0, 100.0])
    m = C.interval_metrics(pr, lo, up)
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["mean_violation_s"] == pytest.approx(10 / 3)
    K.check_metrics(pr, lo, up, m["coverage"], m["mean_violation_s"])


def test_aft_gradient_and_hessian_match_finite_differences():
    rng = np.random.default_rng(2)
    n = 300
    lo = rng.uniform(5, 200, n)
    lo[:60] = -5            # left-unbounded (non-positive lower) rows
    up = np.abs(lo) + rng.uniform(30, 120, n)
    lo_log = np.where(lo > 0, np.log(np.maximum(lo, 1e-9)), -np.inf)
    gh = M.aft_objective(lo_log, np.log(up), 0.3)
    eta = rng.uniform(1, 7, n)
    g, h, nll = gh(eta)
    e = 1e-5
    _, _, nll_p = gh(eta + e)
    _, _, nll_m = gh(eta - e)
    assert np.allclose(g, (nll_p - nll_m) / (2 * e), atol=1e-4, rtol=1e-3)
    gp, _, _ = gh(eta + e)
    gm, _, _ = gh(eta - e)
    hfd = (gp - gm) / (2 * e)
    ok = hfd > 1e-5          # where the true hessian is positive it must match; elsewhere it is floored at 1e-6
    assert np.allclose(h[ok], hfd[ok], atol=1e-3, rtol=1e-2)
    assert (h >= 1e-6).all()


def _frame(rows):
    return pd.DataFrame(rows, columns=["seg", "cutoff_ts", "label_available_ts", "travel_time_lower_s", "travel_time_upper_s"])


def test_kalman_uses_only_available_measurements():
    # row 0's label becomes available at t=500; row 1 is predicted at t=400 (before) and must equal the baseline
    R = _frame([[1, 100, 500, 280, 320], [1, 400, 900, 90, 110], [1, 600, 1000, 90, 110]])
    base = np.array([100.0, 100.0, 100.0])
    p = M.kalman_predict(R, base, 3600, 0.15, 0.02)
    assert p[1] == pytest.approx(100.0)
    assert p[2] > 150.0                                  # after availability the slow measurement pulls the state up
    R2 = R.copy()
    R2.loc[0, "label_available_ts"] = 400               # available exactly at the cutoff: usable
    assert M.kalman_predict(R2, base, 3600, 0.15, 0.02)[1] > 150.0


def test_kalman_without_measurements_returns_baseline():
    R = _frame([[1, 100, 500, 80, 120], [2, 100, 500, 80, 120]])
    assert np.allclose(M.kalman_predict(R, np.array([77.0, 55.0]), 1800, 0.1, 0.1), [77.0, 55.0])


def test_ha_fallback_chain_and_min_count():
    R = pd.DataFrame({"h_segdh_q50": [50.0, np.nan, np.nan], "h_segdh_n": [2, 0, 0], "h_segh_q50": [60.0, 61.0, np.nan], "h_segh_n": [12, 12, 0],
                      "h_seg_q50": [70.0, 71.0, np.nan], "h_seg_n": [40, 40, 0], "h_pace_len": [90.0, 91.0, 92.0]})
    p, lv = M.ha_predict(R, ["segment x day-type x hour", "segment x hour", "segment", "pace"], 3)
    assert list(p) == [60.0, 61.0, 92.0]
    assert list(lv) == ["segment x hour", "segment x hour", "pace"]
    p, _ = M.ha_predict(R, ["segment x day-type x hour", "segment x hour", "segment", "pace"], 1)
    assert p[0] == 50.0


def test_feature_list_excludes_labels_and_is_registered():
    K.check_feature_list(M.FEATURES)


def test_nnkf_jacobian_matches_finite_differences():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 4)) * [1, 1, 1, 3000] + [4, 4, 4, 40000]
    y = np.sin(X[:, 0]) + 0.3 * X[:, 1] - 0.0001 * X[:, 3] + rng.normal(0, 0.05, 400)
    for arch in ([6], [6, 6]):
        net = A.Net(arch, 2026).fit(X, y)
        x = X[7].copy()
        v, g = net.value_grad(x)
        assert v == pytest.approx(net.predict(x[None])[0], rel=1e-9)
        for i in range(4):
            e = 1e-4 * max(1.0, abs(x[i]))
            xp, xm = x.copy(), x.copy()
            xp[i] += e
            xm[i] -= e
            fd = (net.predict(xp[None])[0] - net.predict(xm[None])[0]) / (2 * e)
            assert g[i] == pytest.approx(fd, rel=1e-3, abs=1e-6)


class _Lin:
    """Known linear map with exact Jacobian, for the EKF correctness check (paper Appendix D)."""

    def __init__(self, w, b, var):
        self.w, self.b, self.var = np.asarray(w, float), b, var

    def value_grad(self, x):
        return float(self.w @ x + self.b), self.w.copy()


def test_ekf_propagation_and_correction():
    Q = 2
    f = {n: _Lin([0.5, 0.3, 0.0], 0.8, 0.04) for n in (3, 4)}
    model = {"Q": Q, "f": f, "gpv": {}, "gpw": {}, "fallback_var": 0.04}
    x0 = [np.log(60), np.log(50), 1000.0 + 60, 1000.0]
    # no observation: deterministic propagation through f
    z3 = 0.5 * np.log(60) + 0.3 * np.log(50) + 0.8
    z4 = 0.5 * z3 + 0.3 * np.log(60) + 0.8
    assert A.ekf_predict(model, x0, [3, 4], {}, {}) == pytest.approx(np.exp(z4))
    # an almost noise-free previous-bus observation of Z_4 (identity map) pulls the estimate to it
    g = _Lin([1.0, 0.0, 0.0], 0.0, 1e-8)
    obs = {4: [(g, np.log(200.0), 0.0)]}
    assert A.ekf_predict(model, x0, [3, 4], {}, obs) == pytest.approx(200.0, rel=1e-3)
    # missing spatial map falls back to the HA value for that section
    model2 = {**model, "f": {4: f[4]}}
    z3b = np.log(90.0)
    assert A.ekf_predict(model2, x0, [3, 4], {3: z3b}, {}) == pytest.approx(np.exp(0.5 * z3b + 0.3 * np.log(60) + 0.8))


def test_split_check_rejects_overlap():
    R = pd.DataFrame({"service_date": ["2026-11-14", "2026-11-29", "2026-12-03", "2026-12-16"],
                      "partition": ["train", "validation", "test_in_period", "test_post_gap"], "run": [1, 2, 3, 4]})
    K.check_split(R)
    bad = R.copy()
    bad.loc[3, "run"] = 1
    with pytest.raises(AssertionError):
        K.check_split(bad)


def test_constrained_ekf_stays_in_training_range():
    Q = 2
    f = {n: _Lin([0.5, 0.3, 0.0], 0.8, 0.04) for n in (3, 4)}
    model = {"Q": Q, "f": f, "gpv": {}, "gpw": {}, "fallback_var": 0.04, "lz_range": {3: (np.log(20), np.log(300)), 4: (np.log(20), np.log(300))}}
    x0 = [np.log(60), np.log(50), 1060.0, 1000.0]
    g = _Lin([1.0, 0.0, 0.0], 0.0, 1e-8)
    obs = {4: [(g, np.log(1e6), 0.0)]}                 # absurd observation
    assert A.ekf_predict(model, x0, [3, 4], {}, obs) == pytest.approx(1e6, rel=1e-2)          # faithful EKF follows it
    assert A.ekf_predict(model, x0, [3, 4], {}, obs, constrained=True) == pytest.approx(300.0)  # projection caps it
