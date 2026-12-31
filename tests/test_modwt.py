import importlib.util
import pathlib

import numpy as np
import pytest
import pywt

import modwt as M

WAVELETS = ["haar", "db2", "db4", "sym4", "sym8", "coif2"]
LENGTHS = [7, 10, 64, 100, 257, 1000]


def pyramid_reference(x, wavelet, J):
    """Direct time-domain pyramid algorithm, Percival & Walden (2000) eq. (177a)."""
    h, g = M.modwt_filters(wavelet)
    N, L = len(x), len(h)
    v = np.asarray(x, float)
    out = []
    for j in range(1, J + 1):
        w_new, v_new = np.zeros(N), np.zeros(N)
        step = 2 ** (j - 1)
        for t in range(N):
            for l in range(L):
                idx = (t - step * l) % N
                w_new[t] += h[l] * v[idx]
                v_new[t] += g[l] * v[idx]
        out.append(w_new)
        v = v_new
    out.append(v)
    return np.array(out)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_haar_level1_closed_form(rng):
    x = rng.standard_normal(11)
    w = M.modwt(x, "haar", 1)
    np.testing.assert_allclose(w[0], (x - np.roll(x, 1)) / 2, atol=1e-12)
    np.testing.assert_allclose(w[1], (x + np.roll(x, 1)) / 2, atol=1e-12)


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("n", [7, 10, 33, 100])
def test_matches_time_domain_pyramid(rng, wavelet, n):
    x = rng.standard_normal(n)
    J = M.max_level(n)
    np.testing.assert_allclose(M.modwt(x, wavelet, J), pyramid_reference(x, wavelet, J), atol=1e-10)


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("n", LENGTHS)
def test_reconstruction_energy_and_mra(rng, wavelet, n):
    x = rng.standard_normal(n) + np.linspace(0, 3, n)
    w = M.modwt(x, wavelet)
    np.testing.assert_allclose(M.imodwt(w, wavelet), x, atol=1e-10)
    np.testing.assert_allclose(np.sum(w ** 2), np.sum(x ** 2), rtol=1e-10)
    mra = M.modwtmra(w, wavelet)
    assert mra.shape == w.shape
    np.testing.assert_allclose(mra.sum(axis=0), x, atol=1e-10)


@pytest.mark.parametrize("n", [9, 50, 128])
def test_reflection_boundary(rng, n):
    x = rng.standard_normal(n)
    w = M.modwt(x, "db4", 3, boundary="reflection")
    assert w.shape == (4, 2 * n)
    np.testing.assert_allclose(M.imodwt(w, "db4", boundary="reflection"), x, atol=1e-10)
    mra = M.modwtmra(w, "db4", boundary="reflection")
    assert mra.shape == (4, n)
    np.testing.assert_allclose(mra.sum(axis=0), x, atol=1e-10)


def test_batched_last_axis(rng):
    X = rng.standard_normal((3, 2, 50))
    w = M.modwt(X, "sym4", 4)
    assert w.shape == (5, 3, 2, 50)
    for i in range(3):
        for k in range(2):
            np.testing.assert_allclose(w[:, i, k], M.modwt(X[i, k], "sym4", 4), atol=1e-12)
    np.testing.assert_allclose(M.imodwt(w, "sym4"), X, atol=1e-10)


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym4", "coif2"])
def test_agrees_with_pywavelets(rng, wavelet):
    """Where pywt applies (N a multiple of 2**J), MRA is identical and
    per-level energies agree with pywt.swt(norm=True)."""
    n, J = 256, 4
    x = rng.standard_normal(n)
    ours = M.modwt(x, wavelet, J)
    ref = pywt.swt(x, wavelet, level=J, norm=True, trim_approx=True)  # [cA_J, cD_J..cD_1]
    ref_rows = list(ref[1:][::-1]) + [ref[0]]
    for a, b in zip(ours, ref_rows):
        assert np.isclose(np.sum(a ** 2), np.sum(b ** 2), rtol=1e-10)
    ref_mra = pywt.mra(x, wavelet, level=J, transform="swt")  # [S_J, D_J..D_1]
    ref_mra_rows = list(ref_mra[1:][::-1]) + [ref_mra[0]]
    np.testing.assert_allclose(M.modwtmra(ours, wavelet), np.array(ref_mra_rows), atol=1e-10)


_MODWTPY = pathlib.Path(__file__).resolve().parents[2] / "ext" / "modwtpy" / "modwt.py"


@pytest.mark.skipif(not _MODWTPY.exists(), reason="modwtpy reference not checked out")
@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4", "sym4"])
@pytest.mark.parametrize("n", [37, 100])
def test_agrees_with_modwtpy(rng, wavelet, n):
    """modwtpy follows MATLAB's modwt. It uses time-reversed filters, so
    coefficients differ by alignment, but per-level energies and the MRA match."""
    spec = importlib.util.spec_from_file_location("modwtpy_ref", _MODWTPY)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    x = rng.standard_normal(n)
    J = 4
    ours = M.modwt(x, wavelet, J)
    theirs = ref.modwt(x, wavelet, J)
    np.testing.assert_allclose(np.sum(ours ** 2, axis=1), np.sum(theirs ** 2, axis=1), rtol=1e-10)
    np.testing.assert_allclose(M.modwtmra(ours, wavelet), ref.modwtmra(theirs, wavelet), atol=1e-10)


def test_input_validation():
    with pytest.raises(ValueError):
        M.modwt(np.ones(8), "bior2.2")  # not orthogonal
    with pytest.raises(ValueError):
        M.modwt(np.ones(8), "db2", level=4)  # > floor(log2(8))
    with pytest.raises(ValueError):
        M.modwt(np.ones(8), "db2", boundary="zero")
    with pytest.raises(ValueError):
        M.modwt(np.ones(8), "nope")
