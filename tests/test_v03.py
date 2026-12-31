"""Alignment, Fejér-Korovkin filters, batched statistics and plotting."""
import pathlib
import warnings

import numpy as np
import pytest

import modwt as M
from modwt._fk import FEJER_KOROVKIN

REF = np.load(pathlib.Path(__file__).parent / "data" / "waveslim_reference.npz")
FK = ["fk4", "fk6", "fk8", "fk14", "fk22"]


# ---------------------------------------------------------------- alignment
@pytest.mark.parametrize("wf", ["d4", "d8", "la8", "la16", "fk8"])
def test_align_matches_waveslim_phase_shift(wf):
    w = M.modwt(REF["x127"], wf, 4)
    np.testing.assert_allclose(M.align(w, wf), REF[f"align_{wf}_127"], atol=1e-7)


def test_align_roundtrip_and_batch():
    X = np.random.default_rng(0).standard_normal((2, 3, 90))
    w = M.modwt(X, "la8", 4)
    a = M.align(w, "la8")
    assert a.shape == w.shape
    np.testing.assert_array_equal(M.align(a, "la8", inverse=True), w)
    np.testing.assert_allclose(a[:, 1, 2], M.align(w[:, 1, 2], "la8"))


def test_align_lines_up_a_spike():
    x = np.zeros(256)
    x[100] = 1.0
    a = M.align(M.modwt(x, "la8", 4), "la8")
    peaks = np.argmax(np.abs(a[:4]), axis=1)
    assert np.all(np.abs(peaks - 100) <= 2 ** np.arange(4))


# ------------------------------------------------------------ Fejér-Korovkin
@pytest.mark.parametrize("wf", FK)
def test_fk_filters_are_exactly_orthonormal(wf):
    g = np.asarray(FEJER_KOROVKIN[wf])
    L = len(g)
    assert np.isclose(g.sum(), np.sqrt(2), atol=1e-15)
    for k in range(L // 2):
        assert np.isclose(np.dot(g[: L - 2 * k], g[2 * k:]), float(k == 0), atol=1e-15)
    x = np.random.default_rng(1).standard_normal(301)
    w = M.modwt(x, wf, 4)
    np.testing.assert_allclose(M.imodwt(w, wf), x, atol=1e-12)
    assert np.abs(M.modwt(np.ones(64), wf, 3)[:3]).max() < 1e-14


@pytest.mark.parametrize("wf,tol", [("fk4", 1e-7), ("fk6", 1e-7), ("fk8", 1e-7),
                                    ("fk14", 1e-9), ("fk22", 1e-4)])
def test_fk_close_to_waveslim(wf, tol):
    np.testing.assert_allclose(M.modwt(REF["x127"], wf, 4), REF[f"modwt_{wf}_127"], atol=tol)


def test_fk18_is_reported_missing():
    with pytest.raises(ValueError, match="fk4"):
        M.modwt(np.ones(32), "fk18", 2)


# ------------------------------------------------------- batched statistics
@pytest.fixture
def panel():
    rng = np.random.default_rng(2)
    X = np.cumsum(rng.standard_normal((2, 3, 300)), axis=-1)
    Y = X + rng.standard_normal(X.shape)
    return M.modwt(X, "d4", 4), M.modwt(Y, "d4", 4)


def test_batched_wvar_equals_one_at_a_time(panel):
    wx, _ = panel
    res = M.wvar(wx, "d4", include_scaling=True, ci_method="chi2eta1")
    assert res.variance.shape == (2, 3, 5)
    for i in range(2):
        for k in range(3):
            one = M.wvar(wx[:, i, k], "d4", include_scaling=True, ci_method="chi2eta1")
            np.testing.assert_allclose(res.variance[i, k], one.variance)
            np.testing.assert_allclose(res.upper[i, k], one.upper)
    df = res.to_frame()
    assert len(df) == 2 * 3 * 5 and "series" in df.columns


def test_batched_correlations_equal_one_at_a_time(panel):
    wx, wy = panel
    c = M.wcorr(wx, wy, "d4")
    xc = M.wxcorr(wx, wy, "d4", max_lag=5)
    rc = M.wcorr_rolling(wx, wy, "d4", window=60)
    assert c.correlation.shape == (2, 3, 4)
    assert xc.correlation.shape == (2, 3, 4, 11)
    assert rc.correlation.shape == (2, 3, 4, 300)
    i, k = 1, 2
    np.testing.assert_allclose(c.correlation[i, k], M.wcorr(wx[:, i, k], wy[:, i, k], "d4").correlation)
    np.testing.assert_allclose(xc.correlation[i, k],
                               M.wxcorr(wx[:, i, k], wy[:, i, k], "d4", max_lag=5).correlation)
    np.testing.assert_allclose(rc.correlation[i, k],
                               M.wcorr_rolling(wx[:, i, k], wy[:, i, k], "d4", window=60).correlation,
                               equal_nan=True)
    assert "series" in c.to_frame().columns and "series" in xc.to_frame().columns


def test_batched_shape_mismatch():
    with pytest.raises(ValueError):
        M.wcorr(np.zeros((3, 2, 50)), np.zeros((3, 3, 50)), "d4")


# ----------------------------------------------------------------- plotting
def test_plots_render(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from modwt import plot as P

    rng = np.random.default_rng(3)
    x = np.cumsum(rng.standard_normal(400))
    y = np.roll(x, 3) + rng.standard_normal(400)
    w, wy = M.modwt(x, "la8", 4), M.modwt(y, "la8", 4)
    figs = [
        P.plot_modwt(w, x=x, wavelet="la8")[0],
        P.plot_mra(M.modwtmra(w, "la8"), x=x)[0],
        P.plot_wvar(M.wvar(w, "la8", include_scaling=True)).figure,
        P.plot_wvar(M.wvar(M.modwt(np.stack([x, y]), "la8", 4), "la8"), labels=["x", "y"]).figure,
        P.plot_wxcorr(M.wxcorr(wy, w, "la8", max_lag=10)).figure,
        P.plot_wcorr_rolling(M.wcorr_rolling(w, wy, "la8", window=80))[0],
    ]
    for i, f in enumerate(figs):
        f.savefig(tmp_path / f"p{i}.png")
    assert len(list(tmp_path.glob("*.png"))) == 6
    with pytest.raises(ValueError):
        P.plot_wvar(M.wvar(M.modwt(rng.standard_normal((4, 200)), "d4", 3), "d4"))
