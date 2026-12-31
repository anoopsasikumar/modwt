"""MODWT wavelet variance, covariance and correlation with confidence intervals.

References
----------
Percival, D. B. & Walden, A. T. (2000). *Wavelet Methods for Time Series
Analysis*, Ch. 8. Cambridge University Press.
Whitcher, B., Guttorp, P. & Percival, D. B. (2000). Wavelet analysis of
covariance with application to atmospheric time series. *JGR* 105(D11).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._filters import wavelet_filter_length

__all__ = [
    "wvar",
    "wcorr",
    "wxcorr",
    "wcorr_rolling",
    "boundary_count",
    "WaveletVariance",
    "WaveletCorrelation",
    "WaveletCrossCorrelation",
    "WaveletRollingCorrelation",
]

_CI_METHODS = ("chi2eta3", "chi2eta1", "gaussian")


def boundary_count(wavelet, level: int, n: int) -> int:
    """Number of level-j MODWT coefficients affected by the periodic boundary.

    These are the first ``L_j - 1`` coefficients, with
    ``L_j = (2**j - 1) * (L - 1) + 1`` (capped at ``n``).
    """
    L = wavelet_filter_length(wavelet)
    Lj = (2 ** level - 1) * (L - 1) + 1
    return min(Lj - 1, n)


@dataclass
class WaveletVariance:
    """Wavelet variance by level.

    Rows are W1..WJ, plus VJ when ``include_scaling=True``. ``labels`` names
    each row; ``scale`` is 2**(j-1) for Wj and 2**J for VJ.
    """

    level: np.ndarray
    scale: np.ndarray
    variance: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    n_coeffs: np.ndarray
    estimator: str
    ci_method: str
    conf: float
    labels: list = field(default_factory=list)

    def to_frame(self):
        """Results as a pandas DataFrame (needs pandas).

        One series: indexed by W1..WJ (VJ). Several series: long format with
        a ``series`` column holding each series' index tuple.
        """
        return _frame(
            self, ["variance", "lower", "upper", "n_coeffs"],
            {"level": self.level, "scale": self.scale}, self.labels, "coefficients",
        )


@dataclass
class WaveletCorrelation:
    """Wavelet covariance and correlation by level, with Fisher-z intervals."""

    level: np.ndarray
    scale: np.ndarray
    covariance: np.ndarray
    correlation: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    n_coeffs: np.ndarray
    conf: float

    def to_frame(self):
        """Results as a pandas DataFrame (long format with ``series`` when batched)."""
        return _frame(
            self, ["covariance", "correlation", "lower", "upper", "n_coeffs"],
            {"scale": self.scale}, list(self.level), "level",
        )


def _frame(res, fields, fixed, labels, index_name):
    import pandas as pd

    first = np.asarray(getattr(res, fields[0]))
    if first.ndim == 1:
        data = dict(fixed)
        data.update({f: getattr(res, f) for f in fields})
        return pd.DataFrame(data, index=pd.Index(labels, name=index_name))
    batch = first.shape[:-1]
    parts = []
    for idx in np.ndindex(batch):
        data = {"series": [idx] * first.shape[-1], index_name: labels}
        data.update(fixed)
        data.update({f: np.asarray(getattr(res, f))[idx] for f in fields})
        parts.append(pd.DataFrame(data))
    return pd.concat(parts, ignore_index=True)


def _check_coeffs(w):
    w = np.asarray(w, dtype=float)
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError(
            "w must be the (J+1, N) output of modwt for a single 1-D series "
            "(periodic boundary)"
        )
    return w


def _acvs_sum_sq(x: np.ndarray) -> float:
    """A_j = s_0**2 / 2 + sum_{tau>=1} s_tau**2, s = biased ACVS (mean assumed 0)."""
    m = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * m)))
    f = np.fft.rfft(x, nfft)
    s = np.fft.irfft(f * np.conj(f), nfft)[:m] / m
    return s[0] ** 2 / 2 + np.sum(s[1:] ** 2)


def _wvar_1d(w, wavelet="sym4", estimator="unbiased", ci_method="chi2eta3", conf=0.95,
         include_scaling=False):
    """Wavelet variance by level, with confidence intervals.

    Parameters
    ----------
    w : ndarray, shape (J+1, N)
        :func:`modwt` output (periodic boundary) for one series.
    wavelet : str or pywt.Wavelet
        The wavelet used in the transform (needed to find boundary coefficients).
    estimator : {'unbiased', 'biased'}
        ``'unbiased'`` (default) drops boundary-affected coefficients;
        ``'biased'`` uses all N.
    ci_method : {'chi2eta3', 'chi2eta1', 'gaussian'}
        Chi-square interval with EDOF ``eta3 = max(M_j / 2**j, 1)`` (default),
        chi-square with ``eta1`` estimated from the coefficients' ACVS, or a
        Gaussian interval. See Percival & Walden (2000), Sec. 8.4. The
        Gaussian lower bound is not clipped and can be negative for short
        series (as in waveslim).
    conf : float
        Coverage of the interval, default 0.95.
    include_scaling : bool
        Add a last row for the scaling coefficients VJ, as MATLAB's
        ``modwtvar`` and waveslim's ``wave.variance`` do. Its boundary count
        is that of level J, and its eta3 uses ``2**(J+1)`` (as in waveslim).

    Returns
    -------
    WaveletVariance
    """
    w = _check_coeffs(w)
    if estimator not in ("unbiased", "biased"):
        raise ValueError("estimator must be 'unbiased' or 'biased'")
    if ci_method not in _CI_METHODS:
        raise ValueError(f"ci_method must be one of {_CI_METHODS}")
    if not 0 < conf < 1:
        raise ValueError("conf must be between 0 and 1")
    J, n = w.shape[0] - 1, w.shape[1]
    rows = J + 1 if include_scaling else J
    p = (1 - conf) / 2
    var, lo, hi, m = (np.full(rows, np.nan) for _ in range(4))
    for r in range(rows):
        j = min(r + 1, J)  # level whose boundary count applies
        coef = w[r]
        if estimator == "unbiased":
            coef = coef[boundary_count(wavelet, j, n):]
        Mj = len(coef)
        m[r] = Mj
        label = f"W{r + 1}" if r < J else f"V{J}"
        if Mj == 0:
            warnings.warn(
                f"{label}: every coefficient is boundary-affected; variance is NaN. "
                "Use fewer levels, a shorter wavelet or estimator='biased'.",
                stacklevel=2,
            )
            continue
        v = np.mean(coef ** 2)
        var[r] = v
        if ci_method == "chi2eta3":
            eta = max(Mj / 2 ** (r + 1), 1.0)
        else:
            A = _acvs_sum_sq(coef)
            if ci_method == "gaussian":
                half = stats.norm.ppf(1 - p) * np.sqrt(2 * A / Mj)
                lo[r], hi[r] = v - half, v + half  # may dip below 0
                continue
            eta = Mj * v ** 2 / A if A > 0 else 1.0
            eta = max(eta, 1.0)
        lo[r] = eta * v / stats.chi2.ppf(1 - p, eta)
        hi[r] = eta * v / stats.chi2.ppf(p, eta)
    levels = np.minimum(np.arange(1, rows + 1), J)
    scale = 2.0 ** (np.arange(1, rows + 1) - 1)
    labels = [f"W{j}" for j in range(1, J + 1)] + ([f"V{J}"] if include_scaling else [])
    return WaveletVariance(
        level=levels,
        scale=scale,
        variance=var,
        lower=lo,
        upper=hi,
        n_coeffs=m.astype(int),
        estimator=estimator,
        ci_method=ci_method,
        conf=conf,
        labels=labels,
    )


def _wcorr_1d(w1, w2, wavelet="sym4", conf=0.95, n=None):
    """Wavelet covariance and correlation between two series, by level.

    Uses the unbiased (non-boundary) coefficients. The correlation interval
    is the Fisher-z interval of Whitcher, Guttorp & Percival (2000) with
    ``N_j`` effective samples; it is NaN when ``N_j <= 3``.

    Parameters
    ----------
    n : int, optional
        If omitted, ``N_j = floor(M_j / 2**j)`` with ``M_j`` the number of
        non-boundary coefficients. If given, ``N_j = floor(n / 2**j)``;
        pass the series length to reproduce waveslim's ``wave.correlation``.
    """
    w1, w2 = _check_coeffs(w1), _check_coeffs(w2)
    if w1.shape != w2.shape:
        raise ValueError("w1 and w2 must have the same shape (same N and level)")
    J, n = w1.shape[0] - 1, w1.shape[1]
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    cov, cor, lo, hi, m = (np.full(J, np.nan) for _ in range(5))
    for j in range(1, J + 1):
        b = boundary_count(wavelet, j, n)
        a, c = w1[j - 1, b:], w2[j - 1, b:]
        Mj = len(a)
        m[j - 1] = Mj
        if Mj == 0:
            warnings.warn(f"level {j}: no non-boundary coefficients", stacklevel=2)
            continue
        cv = np.mean(a * c)
        denom = np.sqrt(np.mean(a ** 2) * np.mean(c ** 2))
        cov[j - 1] = cv
        if denom == 0:
            continue
        r = cv / denom
        cor[j - 1] = r
        Nj = np.floor((Mj if n is None else n) / 2 ** j)
        if Nj > 3:
            zr = np.arctanh(np.clip(r, -1 + 1e-15, 1 - 1e-15))
            d = z / np.sqrt(Nj - 3)
            lo[j - 1], hi[j - 1] = np.tanh(zr - d), np.tanh(zr + d)
    levels = np.arange(1, J + 1)
    return WaveletCorrelation(
        level=levels,
        scale=2.0 ** (levels - 1),
        covariance=cov,
        correlation=cor,
        lower=lo,
        upper=hi,
        n_coeffs=m.astype(int),
        conf=conf,
    )


@dataclass
class WaveletCrossCorrelation:
    """Wavelet cross-correlation by level and lag.

    ``correlation[j-1, i]`` is the level-j correlation at ``lags[i]``. A
    positive lag k pairs ``w1`` at time t+k with ``w2`` at time t, so a peak
    at k > 0 means series 1 follows series 2 by k steps.
    """

    lags: np.ndarray
    level: np.ndarray
    scale: np.ndarray
    correlation: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    n_coeffs: np.ndarray
    conf: float

    def to_frame(self):
        """Long-format DataFrame: level, lag, correlation, lower, upper
        (plus ``series`` when batched)."""
        import pandas as pd

        cor = np.asarray(self.correlation)
        batch = cor.shape[:-2]
        J, K = cor.shape[-2:]
        parts = []
        for idx in np.ndindex(batch) if batch else [()]:
            d = {
                "level": np.repeat(self.level, K),
                "lag": np.tile(self.lags, J),
                "correlation": cor[idx].ravel(),
                "lower": np.asarray(self.lower)[idx].ravel(),
                "upper": np.asarray(self.upper)[idx].ravel(),
            }
            df = pd.DataFrame(d)
            if batch:
                df.insert(0, "series", [idx] * len(df))
            parts.append(df)
        return pd.concat(parts, ignore_index=True)


def _wxcorr_1d(w1, w2, wavelet="sym4", max_lag=20, conf=0.95):
    """Wavelet cross-correlation at lags -max_lag..max_lag, by level.

    For each level, with ``M_j`` non-boundary coefficients:
    ``rho_j(k) = sum_t W1[t+k] W2[t] / M_j / sqrt(var1 * var2)``, the same
    estimator as waveslim's ``spin.correlation`` (divisor M_j at every lag).
    Lags beyond ``M_j - 1`` are NaN.

    The intervals are approximate Fisher-z intervals with
    ``floor((M_j - |k|) / 2**j)`` effective samples (Whitcher et al. 2000);
    NaN when that is 3 or less.
    """
    w1, w2 = _check_coeffs(w1), _check_coeffs(w2)
    if w1.shape != w2.shape:
        raise ValueError("w1 and w2 must have the same shape (same N and level)")
    K = int(max_lag)
    if K < 0:
        raise ValueError("max_lag must be >= 0")
    J, n = w1.shape[0] - 1, w1.shape[1]
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    lags = np.arange(-K, K + 1)
    cor, lo, hi = (np.full((J, len(lags)), np.nan) for _ in range(3))
    m = np.zeros(J, dtype=int)
    for j in range(1, J + 1):
        b = boundary_count(wavelet, j, n)
        a, c = w1[j - 1, b:], w2[j - 1, b:]
        Mj = len(a)
        m[j - 1] = Mj
        if Mj == 0:
            warnings.warn(f"level {j}: no non-boundary coefficients", stacklevel=2)
            continue
        denom = np.sqrt(np.mean(a ** 2) * np.mean(c ** 2)) * Mj
        if denom == 0:
            continue
        for i, k in enumerate(lags):
            if abs(k) > Mj - 1:
                continue
            r = (np.dot(a[k:], c[: Mj - k]) if k >= 0 else np.dot(a[: Mj + k], c[-k:])) / denom
            cor[j - 1, i] = r
            Nj = np.floor((Mj - abs(k)) / 2 ** j)
            if Nj > 3:
                zr = np.arctanh(np.clip(r, -1 + 1e-15, 1 - 1e-15))
                d = z / np.sqrt(Nj - 3)
                lo[j - 1, i], hi[j - 1, i] = np.tanh(zr - d), np.tanh(zr + d)
    levels = np.arange(1, J + 1)
    return WaveletCrossCorrelation(
        lags=lags, level=levels, scale=2.0 ** (levels - 1), correlation=cor,
        lower=lo, upper=hi, n_coeffs=m, conf=conf,
    )


@dataclass
class WaveletRollingCorrelation:
    """Time-varying wavelet correlation: ``correlation[j-1, t]`` uses the
    ``window`` level-j coefficients ending at time t."""

    level: np.ndarray
    scale: np.ndarray
    window: int
    correlation: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    conf: float


def _rolling_sum(x, window):
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    if window <= len(x):
        out[window - 1:] = c[window:] - c[:-window]
    return out


def _wcorr_rolling_1d(w1, w2, wavelet="sym4", window=64, conf=0.95):
    """Time-varying (trailing-window) wavelet correlation, by level.

    At each time t and level j, the correlation of the ``window`` level-j
    coefficients ending at t (zero-mean estimator, as in :func:`wcorr`).
    Windows that would include boundary-affected coefficients give NaN, so
    each value uses only data up to time t: with :func:`modwt_causal`
    coefficients the result is fully causal.

    Intervals are Fisher-z with ``floor(window / 2**j)`` effective samples
    (NaN when that is 3 or less), so long windows are needed at coarse levels.

    Parameters
    ----------
    w1, w2 : ndarray, shape (J+1, N)
        :func:`modwt` (periodic) or :func:`modwt_causal` output.
    window : int
        Number of coefficients per window.
    """
    w1 = np.asarray(w1, dtype=float)
    w2 = np.asarray(w2, dtype=float)
    if w1.ndim != 2 or w1.shape != w2.shape or w1.shape[0] < 2:
        raise ValueError("w1 and w2 must both have shape (J+1, N)")
    window = int(window)
    if window < 2:
        raise ValueError("window must be >= 2")
    J, n = w1.shape[0] - 1, w1.shape[1]
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    cor, lo, hi = (np.full((J, n), np.nan) for _ in range(3))
    for j in range(1, J + 1):
        b = boundary_count(wavelet, j, n)
        a, c = w1[j - 1].copy(), w2[j - 1].copy()
        a[:b] = 0.0
        c[:b] = 0.0
        a = np.nan_to_num(a)  # causal warm-up NaNs coincide with the boundary
        c = np.nan_to_num(c)
        sab, saa, scc = (_rolling_sum(v, window) for v in (a * c, a * a, c * c))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = sab / np.sqrt(saa * scc)
        r[: b + window - 1] = np.nan
        cor[j - 1] = r
        Nj = np.floor(window / 2 ** j)
        if Nj > 3:
            zr = np.arctanh(np.clip(r, -1 + 1e-15, 1 - 1e-15))
            d = z / np.sqrt(Nj - 3)
            lo[j - 1], hi[j - 1] = np.tanh(zr - d), np.tanh(zr + d)
    levels = np.arange(1, J + 1)
    return WaveletRollingCorrelation(
        level=levels, scale=2.0 ** (levels - 1), window=window,
        correlation=cor, lower=lo, upper=hi, conf=conf,
    )


# --------------------------------------------------------------------------
# Public functions: accept one series (J+1, N) or many (J+1, ..., N).
# --------------------------------------------------------------------------
def _batched(fn, ws, kwargs, array_fields):
    ws = [np.asarray(w, dtype=float) for w in ws]
    for w in ws:
        if w.ndim < 2 or w.shape[0] < 2:
            raise ValueError("coefficients must have shape (J+1, ..., N) as returned by modwt")
    if any(w.shape != ws[0].shape for w in ws):
        raise ValueError("coefficient arrays must have the same shape (same N and level)")
    batch = ws[0].shape[1:-1]
    if not batch:
        return fn(*ws, **kwargs)
    results = [fn(*[w[(slice(None),) + idx] for w in ws], **kwargs) for idx in np.ndindex(batch)]
    stacked = {
        f: np.stack([getattr(r, f) for r in results]).reshape(batch + getattr(results[0], f).shape)
        for f in array_fields
    }
    out = results[0]
    for f, v in stacked.items():
        setattr(out, f, v)
    return out


def wvar(w, wavelet="sym4", estimator="unbiased", ci_method="chi2eta3", conf=0.95,
         include_scaling=False):
    return _batched(
        _wvar_1d, [w],
        dict(wavelet=wavelet, estimator=estimator, ci_method=ci_method, conf=conf,
             include_scaling=include_scaling),
        ["variance", "lower", "upper", "n_coeffs"],
    )


def wcorr(w1, w2, wavelet="sym4", conf=0.95, n=None):
    return _batched(
        _wcorr_1d, [w1, w2], dict(wavelet=wavelet, conf=conf, n=n),
        ["covariance", "correlation", "lower", "upper", "n_coeffs"],
    )


def wxcorr(w1, w2, wavelet="sym4", max_lag=20, conf=0.95):
    return _batched(
        _wxcorr_1d, [w1, w2], dict(wavelet=wavelet, max_lag=max_lag, conf=conf),
        ["correlation", "lower", "upper", "n_coeffs"],
    )


def wcorr_rolling(w1, w2, wavelet="sym4", window=64, conf=0.95):
    return _batched(
        _wcorr_rolling_1d, [w1, w2], dict(wavelet=wavelet, window=window, conf=conf),
        ["correlation", "lower", "upper"],
    )


_BATCH_NOTE = """

    Several series at once: pass coefficients of shape ``(J+1, ..., N)``
    (e.g. ``modwt(X)`` for ``X`` of shape ``(n_series, N)``). Every array
    field of the result then gets the batch dimensions in front, e.g.
    ``variance`` has shape ``(n_series, J)``.
    """
for _pub, _one in ((wvar, _wvar_1d), (wcorr, _wcorr_1d), (wxcorr, _wxcorr_1d),
                   (wcorr_rolling, _wcorr_rolling_1d)):
    _pub.__doc__ = (_one.__doc__ or "").rstrip() + _BATCH_NOTE
