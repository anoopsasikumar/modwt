import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

import modwt as M
from modwt.forecast import MODWTFeatures, drop_warmup


def test_feature_layout_and_names():
    X = np.random.default_rng(0).standard_normal((100, 2))
    f = MODWTFeatures("d4", level=3)
    out = f.fit_transform(X)
    assert out.shape == (100, 8)
    assert list(f.get_feature_names_out()) == [
        "x0_W1", "x0_W2", "x0_W3", "x0_V3", "x1_W1", "x1_W2", "x1_W3", "x1_V3"
    ]
    np.testing.assert_allclose(out[:, :4], M.modwt_causal(X[:, 0], "d4", 3).T, equal_nan=True)
    assert np.isnan(out[: f.n_warmup_]).any() and not np.isnan(out[f.n_warmup_:]).any()


def test_dataframe_in_dataframe_out():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    df = pd.DataFrame({"price": np.arange(60.0), "vol": np.ones(60)}, index=idx)
    f = MODWTFeatures("haar", level=2, include_scaling=False, keep_input=True)
    out = f.fit_transform(df)
    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(idx)
    assert list(out.columns) == ["price", "vol", "price_W1", "price_W2", "vol_W1", "vol_W2"]


def test_transform_continues_from_training_history():
    x = np.random.default_rng(1).standard_normal(400)
    train, test = x[:300, None], x[300:, None]
    f = MODWTFeatures("la8", level=3).fit(train)
    full = M.modwt_causal(x, "la8", 3).T
    np.testing.assert_allclose(f.transform(test), full[300:], atol=1e-12)
    f.history_ = None  # no history: test set starts with warm-up NaNs
    assert np.isnan(f.transform(test)[: f.n_warmup_]).any()


def test_warmup_zero_and_drop_warmup():
    X = np.random.default_rng(2).standard_normal((50, 1))
    y = np.arange(50)
    f = MODWTFeatures("d4", level=2, warmup="zero")
    assert not np.isnan(f.fit_transform(X)).any()
    Xd, yd = drop_warmup(f.fit_transform(X), y, n=f.n_warmup_)
    assert len(Xd) == len(yd) == 50 - f.n_warmup_


def test_sklearn_clone_and_errors():
    f = clone(MODWTFeatures("d4", level=2))
    assert f.get_params()["level"] == 2
    f.fit(np.zeros((20, 2)))
    with pytest.raises(ValueError):
        f.transform(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        MODWTFeatures(warmup="bad").fit_transform(np.zeros((20, 1)))


def test_pipeline_with_timeseriessplit():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.standard_normal(600))
    X, y = x[:-1, None], x[1:]
    pipe = make_pipeline(MODWTFeatures("d4", level=3), HistGradientBoostingRegressor(max_iter=30))
    for tr, te in TimeSeriesSplit(n_splits=3).split(X):
        model = clone(pipe).fit(X[tr], y[tr])
        pred = model.predict(X[te])
        assert np.isfinite(pred).all()


def test_mra_features_leak_but_causal_features_do_not():
    """White-noise returns are unpredictable. Features from the MRA of the whole
    series 'predict' them anyway (they contain the future); causal ones don't."""
    rng = np.random.default_rng(4)
    r = rng.standard_normal(3000)  # returns
    target = r[1:]  # next-step return
    wf, J = "la8", 4
    leaky = M.modwtmra(M.modwt(r, wf, J), wf).T[:-1]
    causal = M.modwt_causal(r, wf, J).T[:-1]
    start = M.warmup_length(wf, J)
    split = 2000

    def score(F):
        m = Ridge(alpha=1.0).fit(F[start:split], target[start:split])
        return r2_score(target[split:], m.predict(F[split:]))

    assert score(leaky) > 0.3
    assert score(causal) < 0.02
