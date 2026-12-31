"""Causal (past-only) MODWT for forecasting without look-ahead leakage.

The MODWT pyramid filters only look backwards: the level-j coefficient at
time t is a weighted sum of x[t - L_j + 1 .. t]. The usual periodic
transform breaks this only at the start, where it wraps around and borrows
values from the *end* of the series. The causal transform below filters
linearly instead, so every coefficient uses past and present values only.
Where fewer than L_j samples exist, the coefficient is NaN ("warm-up").

Wherever both are defined, causal and periodic coefficients are identical.
The MRA (``modwtmra``) is zero-phase and therefore uses future values: never
use it to build forecasting features.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve

from ._filters import modwt_filters

__all__ = ["modwt_causal", "equivalent_filters", "warmup_length", "MODWTStream"]


def _upsample(f: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return np.asarray(f, float)
    out = np.zeros((len(f) - 1) * factor + 1)
    out[::factor] = f
    return out


def _equivalent(h, g, level):
    hs, gs = [], []
    acc = np.array([1.0])
    for j in range(1, level + 1):
        up = 2 ** (j - 1)
        hs.append(np.convolve(acc, _upsample(h, up)))
        acc = np.convolve(acc, _upsample(g, up))
        gs.append(acc.copy())
    return hs, gs


@lru_cache(maxsize=64)
def _equivalent_cached(wavelet: str, level: int):
    return _equivalent(*modwt_filters(wavelet), level)


def equivalent_filters(wavelet, level):
    """Level-j equivalent MODWT filters.

    Returns ``(H, G)``: lists of length ``level``; ``H[j-1]`` (wavelet) and
    ``G[j-1]`` (scaling) have length ``L_j = (2**j - 1)(L - 1) + 1``, so
    ``W_{j,t} = sum_l H[j-1][l] * x[t - l]``.
    """
    if isinstance(wavelet, str):
        return _equivalent_cached(wavelet, int(level))
    return _equivalent(*modwt_filters(wavelet), int(level))


def warmup_length(wavelet, level) -> int:
    """Number of leading NaN rows of the causal transform: ``L_J - 1``."""
    return len(equivalent_filters(wavelet, level)[1][-1]) - 1


def modwt_causal(x, wavelet="la8", level=3):
    """Past-only MODWT.

    Parameters
    ----------
    x : array_like, shape (..., N)
        Signal(s), time along the last axis, oldest first.
    wavelet : str or pywt.Wavelet
    level : int
        Number of levels J (no upper limit from N, but levels whose filter is
        longer than the series come out all-NaN).

    Returns
    -------
    w : ndarray, shape (J+1, ..., N)
        W1..WJ and VJ, the same layout as :func:`modwt`. Entry ``t`` of row
        ``j`` depends only on ``x[..., :t+1]``. The first ``L_j - 1`` entries
        of row j are NaN.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        raise ValueError("x must be at least 1-D")
    J = int(level)
    if J < 1:
        raise ValueError("level must be >= 1")
    n = x.shape[-1]
    H, G = equivalent_filters(wavelet, J)
    filters = list(H) + [G[-1]]
    out = np.empty((J + 1,) + x.shape)
    shape = (1,) * (x.ndim - 1) + (-1,)
    for j, f in enumerate(filters):
        if n:
            out[j] = fftconvolve(x, f.reshape(shape), mode="full", axes=-1)[..., :n]
        out[j, ..., : min(len(f) - 1, n)] = np.nan
    return out


class MODWTStream:
    """Update MODWT coefficients one new observation at a time.

    Gives exactly the same numbers as :func:`modwt_causal` on the series seen
    so far, at a cost of ``O(sum_j L_j)`` per observation. Useful for live
    forecasting.

    Parameters
    ----------
    wavelet : str or pywt.Wavelet
    level : int
    n_channels : int, optional
        Number of parallel series (default 1, scalar updates).

    Examples
    --------
    >>> s = MODWTStream("la8", level=3)
    >>> for value in incoming:          # doctest: +SKIP
    ...     coeffs = s.update(value)    # shape (4,): W1, W2, W3, V3 (NaN in warm-up)
    """

    def __init__(self, wavelet="la8", level=3, n_channels=1):
        self.wavelet = wavelet
        self.level = int(level)
        self.n_channels = int(n_channels)
        H, G = equivalent_filters(wavelet, self.level)
        filters = list(H) + [G[-1]]
        self._lens = np.array([len(f) for f in filters])
        self._size = int(self._lens.max())
        # Row j holds filter j reversed and left-padded, so a dot product with
        # the buffer (oldest -> newest) gives the coefficient at the newest time.
        bank = np.zeros((len(filters), self._size))
        for j, f in enumerate(filters):
            bank[j, self._size - len(f):] = f[::-1]
        self._bank = bank
        self.reset()

    def reset(self):
        """Forget all history."""
        self._buf = np.zeros((self._size, self.n_channels))
        self._count = 0

    @property
    def n_seen(self) -> int:
        return self._count

    def update(self, value):
        """Add one observation; return the coefficients at this time.

        Returns shape ``(J+1,)`` for one channel, else ``(J+1, n_channels)``.
        """
        v = np.asarray(value, dtype=float).reshape(-1)
        if v.size != self.n_channels:
            raise ValueError(f"expected {self.n_channels} value(s), got {v.size}")
        self._buf[:-1] = self._buf[1:]
        self._buf[-1] = v
        self._count += 1
        out = self._bank @ self._buf
        out[self._lens > self._count] = np.nan
        return out[:, 0] if self.n_channels == 1 else out

    def update_many(self, values):
        """Feed a sequence (time along axis 0); return coefficients for each step.

        Shape ``(J+1, n)`` for one channel, else ``(J+1, n_channels, n)``,
        the same layout as :func:`modwt_causal`.
        """
        vals = np.asarray(values, dtype=float)
        res = [self.update(v) for v in vals]
        return np.stack(res, axis=-1) if res else np.empty((self.level + 1, 0))
