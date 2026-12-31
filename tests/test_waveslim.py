"""Agreement with the R package waveslim (version 1.8.4).

Reference values were produced by tests/data/make_waveslim_reference.R.
Tolerances reflect how many digits each library stores for its filter
coefficients (e.g. la20 differs by ~1e-10 at the filter level).
"""
import pathlib
import warnings

import numpy as np
import pytest

import modwt as M

REF = np.load(pathlib.Path(__file__).parent / "data" / "waveslim_reference.npz")
WAVELETS = ["haar", "d4", "d6", "d8", "d16", "la8", "la16", "la20"]
LENGTHS = [100, 127]
J = 4


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


@pytest.mark.parametrize("wf", WAVELETS)
@pytest.mark.parametrize("n", LENGTHS)
def test_modwt_periodic(wf, n):
    np.testing.assert_allclose(M.modwt(REF[f"x{n}"], wf, J), REF[f"modwt_{wf}_{n}"].T, atol=1e-8)


@pytest.mark.parametrize("wf", WAVELETS)
@pytest.mark.parametrize("n", LENGTHS)
def test_modwt_reflection(wf, n):
    w = M.modwt(REF[f"x{n}"], wf, J, boundary="reflection")
    np.testing.assert_allclose(w, REF[f"modwtrefl_{wf}_{n}"].T, atol=1e-8)


@pytest.mark.parametrize("wf", WAVELETS)
@pytest.mark.parametrize("n", LENGTHS)
def test_mra(wf, n):
    mra = M.modwtmra(M.modwt(REF[f"x{n}"], wf, J), wf)
    np.testing.assert_allclose(mra, REF[f"mra_{wf}_{n}"].T, atol=1e-8)


@pytest.mark.parametrize("wf", WAVELETS)
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("ty,method", [("eta3", "chi2eta3"), ("gaussian", "gaussian")])
def test_wavelet_variance(wf, n, ty, method):
    ref = REF[f"wvar_{ty}_{wf}_{n}"][:J]  # waveslim adds the scaling row
    v = _quiet(M.wvar, M.modwt(REF[f"x{n}"], wf, J), wf, ci_method=method)
    ours = np.column_stack([v.variance, v.lower, v.upper])
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(ref))
    np.testing.assert_allclose(ours, ref, rtol=1e-8, equal_nan=True)


@pytest.mark.parametrize("wf", WAVELETS)
def test_wavelet_correlation(wf):
    ref = REF[f"wcor_{wf}_127"][:J]
    wx, wy = M.modwt(REF["x127"], wf, J), M.modwt(REF["y127"], wf, J)
    c = _quiet(M.wcorr, wx, wy, wf, n=127)
    ours = np.column_stack([c.correlation, c.lower, c.upper])
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(ref))
    np.testing.assert_allclose(ours, ref, atol=1e-8, equal_nan=True)


@pytest.mark.parametrize("pw,la", [("sym4", "la8"), ("sym8", "la16")])
def test_symlet_vs_la_same_mra_and_variance(pw, la):
    """symN and la(2N) are time-reversed: same MRA and per-level energy (biased
    variance), but different coefficients, so unbiased estimates differ slightly."""
    x = REF["x127"]
    a, b = M.modwt(x, pw, J), M.modwt(x, la, J)
    assert not np.allclose(a, b)
    np.testing.assert_allclose(M.modwtmra(a, pw), M.modwtmra(b, la), atol=1e-10)
    np.testing.assert_allclose(
        M.wvar(a, pw, estimator="biased").variance,
        M.wvar(b, la, estimator="biased").variance,
        rtol=1e-10,
    )


@pytest.mark.parametrize("wf", WAVELETS)
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("ty,method", [("eta3", "chi2eta3"), ("gaussian", "gaussian")])
def test_scaling_variance_row(wf, n, ty, method):
    ref = REF[f"wvar_{ty}_{wf}_{n}"]  # all J+1 rows, scaling last
    v = _quiet(M.wvar, M.modwt(REF[f"x{n}"], wf, J), wf, ci_method=method, include_scaling=True)
    ours = np.column_stack([v.variance, v.lower, v.upper])
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(ref))
    np.testing.assert_allclose(ours, ref, rtol=1e-8, equal_nan=True)


@pytest.mark.parametrize("wf", ["haar", "d4", "d6", "d8", "la8"])
def test_cross_correlation_matches_spin_correlation(wf):
    ref = REF[f"xcor_{wf}_127"]  # levels x lags -10..10
    r = M.wxcorr(M.modwt(REF["x127"], wf, J), M.modwt(REF["y127"], wf, J), wf, max_lag=10)
    np.testing.assert_array_equal(np.isnan(r.correlation), np.isnan(ref))
    np.testing.assert_allclose(r.correlation, ref, atol=1e-10, equal_nan=True)
