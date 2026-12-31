import numpy as np
import pytest

import modwt as M


def test_boundary_count():
    # L = 8 (sym4): L_j = (2^j - 1) * 7 + 1
    assert M.boundary_count("sym4", 1, 1000) == 7
    assert M.boundary_count("sym4", 3, 1000) == 49
    assert M.boundary_count("haar", 2, 1000) == 3
    assert M.boundary_count("sym4", 6, 100) == 100  # capped at N


def test_biased_variance_decomposes_sample_energy():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    w = M.modwt(x, "db4", 5)
    res = M.wvar(w, "db4", estimator="biased")
    np.testing.assert_allclose(res.variance.sum() + np.mean(w[-1] ** 2), np.mean(x ** 2), rtol=1e-10)


@pytest.mark.parametrize("method", ["chi2eta3", "chi2eta1", "gaussian"])
def test_white_noise_theory_inside_intervals(method):
    # For white noise with variance s2, the true wavelet variance is s2 / 2**j.
    rng = np.random.default_rng(2)
    hits, total = 0, 0
    for _ in range(40):
        x = rng.standard_normal(2048)
        res = M.wvar(M.modwt(x, "sym4", 5), "sym4", ci_method=method)
        truth = 1.0 / 2.0 ** res.level
        assert np.all(res.lower <= res.variance) and np.all(res.variance <= res.upper)
        hits += np.sum((res.lower <= truth) & (truth <= res.upper))
        total += len(truth)
    assert hits / total > 0.85  # nominal 95%


def test_unbiased_drops_boundary_and_warns_when_empty():
    x = np.random.default_rng(3).standard_normal(64)
    w = M.modwt(x, "sym8", 6)
    with pytest.warns(UserWarning):
        res = M.wvar(w, "sym8")
    assert res.n_coeffs[0] == 64 - M.boundary_count("sym8", 1, 64)
    assert np.isnan(res.variance[-1])


def test_wcorr_self_and_independent():
    rng = np.random.default_rng(4)
    x, y = rng.standard_normal(4096), rng.standard_normal(4096)
    wx, wy = M.modwt(x, "db4", 5), M.modwt(y, "db4", 5)
    self_c = M.wcorr(wx, wx, "db4")
    np.testing.assert_allclose(self_c.correlation, 1.0, atol=1e-12)
    ind = M.wcorr(wx, wy, "db4")
    assert np.all(np.abs(ind.correlation[:3]) < 0.1)
    assert np.all(ind.lower[:3] < 0) and np.all(ind.upper[:3] > 0)


def test_wcorr_detects_scale_specific_coupling():
    rng = np.random.default_rng(5)
    n = 4096
    t = np.arange(n)
    slow = np.sin(2 * np.pi * t / 48)  # lives around level 5
    x = slow + rng.standard_normal(n)
    y = slow + rng.standard_normal(n)
    res = M.wcorr(M.modwt(x, "sym4", 6), M.modwt(y, "sym4", 6), "sym4")
    assert res.correlation[4] > 0.8
    assert abs(res.correlation[0]) < 0.1


def test_scaling_row():
    x = np.random.default_rng(6).standard_normal(400)
    w = M.modwt(x, "d4", 4)
    res = M.wvar(w, "d4", include_scaling=True)
    assert res.labels == ["W1", "W2", "W3", "W4", "V4"]
    b = M.boundary_count("d4", 4, 400)
    assert np.isclose(res.variance[-1], np.mean(w[4, b:] ** 2))
    biased = M.wvar(w, "d4", estimator="biased", include_scaling=True)
    np.testing.assert_allclose(biased.variance.sum(), np.mean(x ** 2), rtol=1e-10)
    assert list(res.to_frame().index) == res.labels


def test_wxcorr_finds_lead_lag():
    rng = np.random.default_rng(7)
    n, k = 4096, 3
    s = rng.standard_normal(n + k)
    x, y = s[:-k], s[k:]  # y leads x by 3, so x[t+3] = y[t]
    res = M.wxcorr(M.modwt(x, "d4", 3), M.modwt(y, "d4", 3), "d4", max_lag=8)
    lag_at_peak = res.lags[np.nanargmax(res.correlation[0])]
    assert lag_at_peak == k
    zero = M.wcorr(M.modwt(x, "d4", 3), M.modwt(y, "d4", 3), "d4")
    np.testing.assert_allclose(res.correlation[:, res.lags == 0][:, 0], zero.correlation)
    assert res.to_frame().shape == (3 * 17, 5)


def test_wcorr_rolling_matches_naive_and_tracks_change():
    rng = np.random.default_rng(8)
    n = 2000
    common = rng.standard_normal(n)
    x = common + 0.3 * rng.standard_normal(n)
    y = np.where(np.arange(n) < 1000, common, rng.standard_normal(n)) + 0.3 * rng.standard_normal(n)
    wx, wy = M.modwt(x, "haar", 3), M.modwt(y, "haar", 3)
    win = 100
    res = M.wcorr_rolling(wx, wy, "haar", window=win)
    b = M.boundary_count("haar", 1, n)
    t = 700
    a, c = wx[0, t - win + 1: t + 1], wy[0, t - win + 1: t + 1]
    assert np.isclose(res.correlation[0, t], np.sum(a * c) / np.sqrt(np.sum(a * a) * np.sum(c * c)))
    assert np.isnan(res.correlation[0, : b + win - 1]).all()
    assert res.correlation[0, 900] > 0.7 and abs(res.correlation[0, 1900]) < 0.35
    causal = M.wcorr_rolling(M.modwt_causal(x, "haar", 3), M.modwt_causal(y, "haar", 3), "haar", window=win)
    np.testing.assert_allclose(causal.correlation, res.correlation, atol=1e-10, equal_nan=True)
