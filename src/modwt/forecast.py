"""Leak-free MODWT features for forecasting (scikit-learn compatible).

``MODWTFeatures`` turns each input column into causal MODWT coefficients
(W1..WJ, VJ). It never looks ahead:

* every output row uses only that row and earlier rows, and
* ``transform`` on later data (a test set or new observations) starts from
  the tail of the data seen in ``fit``, so the first test rows are complete
  rather than NaN, without touching any future value.

Works in ``sklearn.pipeline.Pipeline`` with ``TimeSeriesSplit``. Needs
scikit-learn (``pip install modwt[forecast]``).
"""
from __future__ import annotations

import numpy as np

try:
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.utils.validation import check_is_fitted
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "modwt.forecast needs scikit-learn: pip install scikit-learn"
    ) from e

from ._causal import MODWTStream, equivalent_filters, modwt_causal, warmup_length

__all__ = ["MODWTFeatures", "MODWTStream", "modwt_causal", "warmup_length", "drop_warmup"]


def drop_warmup(X, *arrays, n):
    """Drop the first ``n`` rows of X and of every other array (e.g. y)."""
    out = [a.iloc[n:] if hasattr(a, "iloc") else np.asarray(a)[n:] for a in (X,) + arrays]
    return out[0] if len(out) == 1 else tuple(out)


class MODWTFeatures(TransformerMixin, BaseEstimator):
    """Causal MODWT coefficients as features.

    Parameters
    ----------
    wavelet : str, default 'la8'
        Any name accepted by :func:`modwt.modwt`. Short filters ('haar',
        'd4') give the shortest warm-up.
    level : int, default 3
    include_scaling : bool, default True
        Add the level-J scaling coefficients VJ.
    keep_input : bool, default False
        Also pass the original columns through.
    warmup : {'nan', 'zero'}, default 'nan'
        What to put in rows without enough history. 'nan' is honest; use
        :func:`drop_warmup` or a NaN-tolerant model. 'zero' fills zeros.

    Attributes
    ----------
    n_features_in_ : int
    feature_names_in_ : ndarray of str (only when fitted on a DataFrame)
    n_warmup_ : int
        Leading rows of ``fit_transform`` output that are incomplete.
    history_ : ndarray, shape (n_warmup_, n_features_in_)
        Last rows of the training data, used to start ``transform``.

    Notes
    -----
    ``transform`` assumes its input follows straight after the data passed
    to ``fit`` (as with ``TimeSeriesSplit``, or a live feed). To transform
    unrelated data without history, set ``history_ = None`` first.
    """

    def __init__(self, wavelet="la8", level=3, include_scaling=True, keep_input=False,
                 warmup="nan"):
        self.wavelet = wavelet
        self.level = level
        self.include_scaling = include_scaling
        self.keep_input = keep_input
        self.warmup = warmup

    # -- helpers -----------------------------------------------------------
    def _validate(self, X, reset):
        is_df = hasattr(X, "columns")
        index = X.index if is_df else None
        if is_df:
            cols = np.asarray([str(c) for c in X.columns], dtype=object)
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError("X must be 1-D or 2-D (n_samples, n_features)")
        if reset:
            self.n_features_in_ = arr.shape[1]
            if is_df:
                self.feature_names_in_ = cols
            elif hasattr(self, "feature_names_in_"):
                del self.feature_names_in_
        elif arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {arr.shape[1]} features, but MODWTFeatures was fitted with "
                f"{self.n_features_in_}"
            )
        if self.warmup not in ("nan", "zero"):
            raise ValueError("warmup must be 'nan' or 'zero'")
        return arr, is_df, index

    def _features(self, arr):
        w = modwt_causal(arr.T, self.wavelet, self.level)  # (J+1, n_features, n)
        if not self.include_scaling:
            w = w[:-1]
        k = w.shape[0]
        # columns: for each input feature, its k coefficient rows
        feats = w.transpose(2, 1, 0).reshape(arr.shape[0], arr.shape[1] * k)
        if self.warmup == "zero":
            feats = np.nan_to_num(feats, nan=0.0)
        if self.keep_input:
            feats = np.hstack([arr, feats])
        return feats

    def _wrap(self, feats, is_df, index):
        if not is_df:
            return feats
        import pandas as pd

        return pd.DataFrame(feats, index=index, columns=self.get_feature_names_out())

    # -- sklearn API -------------------------------------------------------
    def fit(self, X, y=None):
        arr, _, _ = self._validate(X, reset=True)
        equivalent_filters(self.wavelet, self.level)  # validates wavelet/level
        self.n_warmup_ = warmup_length(self.wavelet, self.level)
        self.history_ = arr[-self.n_warmup_:].copy() if self.n_warmup_ else arr[:0].copy()
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        arr, is_df, index = self._validate(X, reset=False)
        return self._wrap(self._features(arr), is_df, index)

    def transform(self, X):
        check_is_fitted(self, "n_warmup_")
        arr, is_df, index = self._validate(X, reset=False)
        hist = getattr(self, "history_", None)
        if hist is not None and len(hist):
            feats = self._features(np.vstack([hist, arr]))[len(hist):]
        else:
            feats = self._features(arr)
        return self._wrap(feats, is_df, index)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        if input_features is None:
            input_features = getattr(
                self, "feature_names_in_", [f"x{i}" for i in range(self.n_features_in_)]
            )
        names = [f"W{j}" for j in range(1, self.level + 1)]
        if self.include_scaling:
            names.append(f"V{self.level}")
        out = [f"{f}_{n}" for f in input_features for n in names]
        if self.keep_input:
            out = list(input_features) + out
        return np.asarray(out, dtype=object)
