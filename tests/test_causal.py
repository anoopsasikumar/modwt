import numpy as np
import pytest

import modwt as M


@pytest.mark.parametrize("wf", ["haar", "d4", "la8", "sym4", "coif2"])
@pytest.mark.parametrize("n", [50, 127, 300])
def test_causal_equals_periodic_outside_boundary(wf, n):
    x = np.random.default_rng(0).standard_normal(n)
    J = 3
    w, c = M.modwt(x, wf, J), M.modwt_causal(x, wf, J)
    for r in range(J + 1):
        b = M.boundary_count(wf, min(r + 1, J), n)
        assert np.isnan(c[r, :b]).all()
        np.testing.assert_allclose(c[r, b:], w[r, b:], atol=1e-12)


def test_causal_never_uses_future_values():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(200)
    c = M.modwt_causal(x, "la8", 4)
    for t in [110, 150, 199]:
        y = x.copy()
        y[t + 1:] = rng.standard_normal(len(y) - t - 1) * 100  # change the future
        c2 = M.modwt_causal(y, "la8", 4)
        np.testing.assert_array_equal(np.isnan(c[:, : t + 1]), np.isnan(c2[:, : t + 1]))
        np.testing.assert_allclose(c[:, : t + 1], c2[:, : t + 1], atol=1e-9, equal_nan=True)


def test_warmup_length_and_batching():
    assert M.warmup_length("la8", 3) == M.boundary_count("la8", 3, 10 ** 6)
    X = np.random.default_rng(2).standard_normal((3, 80))
    c = M.modwt_causal(X, "d4", 3)
    assert c.shape == (4, 3, 80)
    np.testing.assert_allclose(c[:, 1], M.modwt_causal(X[1], "d4", 3), equal_nan=True)


def test_level_longer_than_series_is_all_nan():
    c = M.modwt_causal(np.arange(10.0), "la8", 3)
    assert np.isnan(c[2]).all()


@pytest.mark.parametrize("channels", [1, 3])
def test_stream_matches_batch(channels):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((150, channels))
    s = M.MODWTStream("la8", 3, n_channels=channels)
    out = s.update_many(X if channels > 1 else X[:, 0])
    ref = M.modwt_causal(X.T if channels > 1 else X[:, 0], "la8", 3)
    np.testing.assert_allclose(out, ref, atol=1e-12, equal_nan=True)
    assert s.n_seen == 150
    s.reset()
    assert np.isnan(s.update(np.zeros(channels) if channels > 1 else 0.0)).all()


def test_equivalent_filters_reproduce_modwt():
    H, G = M.equivalent_filters("d4", 3)
    assert [len(h) for h in H] == [4, 10, 22]
    x = np.random.default_rng(4).standard_normal(64)
    t = 40
    w = M.modwt(x, "d4", 3)
    assert np.isclose(w[2, t], np.dot(H[2], x[t::-1][: len(H[2])]))
