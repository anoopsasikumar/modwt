"""Maximal overlap discrete wavelet transform: forward, inverse and MRA.

Implemented in the frequency domain (as in MATLAB's ``modwt``), so any
signal length works and every level costs one FFT-sized multiply.
"""
from __future__ import annotations

import numpy as np

from ._filters import _transfer, modwt_filters

__all__ = ["modwt", "imodwt", "modwtmra", "max_level"]

_BOUNDARIES = ("periodic", "reflection")


def max_level(n: int) -> int:
    """Largest allowed level for a signal of length ``n``: ``floor(log2(n))``."""
    if n < 2:
        raise ValueError("signal must have at least 2 samples")
    return int(np.floor(np.log2(n)))


def _check_boundary(boundary: str) -> str:
    if boundary not in _BOUNDARIES:
        raise ValueError(f"boundary must be one of {_BOUNDARIES}, got {boundary!r}")
    return boundary


def _equivalent_transfers(wavelet, n: int, level: int):
    """Transfer functions of the level-j equivalent MODWT filters.

    Returns ``(H, G)`` lists where ``H[j-1]`` is the level-j wavelet filter
    and ``G[j-1]`` the level-j scaling filter, both evaluated at the ``n``
    Fourier frequencies ``k/n``.
    """
    h, g = modwt_filters(wavelet)
    Hk, Gk = _transfer(h, n), _transfer(g, n)
    k = np.arange(n)
    H, G = [], []
    acc = np.ones(n, dtype=complex)  # product of upsampled scaling filters so far
    for j in range(1, level + 1):
        idx = (k * 2 ** (j - 1)) % n
        H.append(Hk[idx] * acc)
        acc = Gk[idx] * acc
        G.append(acc.copy())
    return H, G


def modwt(x, wavelet="sym4", level=None, boundary="periodic"):
    """Maximal overlap discrete wavelet transform.

    Parameters
    ----------
    x : array_like, shape (..., N)
        Signal(s). The transform runs along the last axis; any length N >= 2.
    wavelet : str or pywt.Wavelet
        Orthogonal wavelet, e.g. ``'haar'``, ``'db4'``, ``'sym4'`` (default,
        as in MATLAB), ``'coif2'``. Least-asymmetric LA(8) is ``'sym4'``.
    level : int, optional
        Number of levels J. Default ``floor(log2(N))``.
    boundary : {'periodic', 'reflection'}
        ``'reflection'`` transforms the series followed by its reversal and
        returns ``2N`` coefficients per row (as MATLAB and waveslim do).

    Returns
    -------
    w : ndarray, shape (J+1, ..., N) or (J+1, ..., 2N)
        Rows ``w[0] .. w[J-1]`` are wavelet coefficients W1..WJ, and ``w[J]``
        the scaling coefficients VJ (Percival & Walden convention, no
        circular shift applied).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        raise ValueError("x must be at least 1-D")
    _check_boundary(boundary)
    n0 = x.shape[-1]
    J = max_level(n0) if level is None else int(level)
    if J < 1:
        raise ValueError("level must be >= 1")
    if J > max_level(n0):
        raise ValueError(f"level {J} too large for N={n0}; max is {max_level(n0)}")
    if boundary == "reflection":
        x = np.concatenate([x, x[..., ::-1]], axis=-1)
    n = x.shape[-1]
    X = np.fft.fft(x, axis=-1)
    H, G = _equivalent_transfers(wavelet, n, J)
    out = np.empty((J + 1,) + x.shape)
    for j in range(J):
        out[j] = np.fft.ifft(H[j] * X, axis=-1).real
    out[J] = np.fft.ifft(G[J - 1] * X, axis=-1).real
    return out


def _components(w, wavelet):
    w = np.asarray(w, dtype=float)
    if w.ndim < 2 or w.shape[0] < 2:
        raise ValueError("w must have shape (J+1, ..., N) as returned by modwt")
    J, n = w.shape[0] - 1, w.shape[-1]
    H, G = _equivalent_transfers(wavelet, n, J)
    comps = np.empty_like(w)
    for j in range(J):
        comps[j] = np.fft.ifft(np.conj(H[j]) * np.fft.fft(w[j], axis=-1), axis=-1).real
    comps[J] = np.fft.ifft(np.conj(G[J - 1]) * np.fft.fft(w[J], axis=-1), axis=-1).real
    return comps


def _trim(a, boundary):
    if _check_boundary(boundary) == "reflection":
        n = a.shape[-1]
        if n % 2:
            raise ValueError("reflection coefficients must have even length 2N")
        return a[..., : n // 2]
    return a


def modwtmra(w, wavelet="sym4", boundary="periodic"):
    """MODWT multiresolution analysis.

    Parameters
    ----------
    w : ndarray, shape (J+1, ..., N)
        Output of :func:`modwt`.
    wavelet : str or pywt.Wavelet
        The wavelet used in the forward transform.
    boundary : {'periodic', 'reflection'}
        The boundary used in the forward transform. With ``'reflection'`` the
        result is cut back to the original length N.

    Returns
    -------
    mra : ndarray, shape (J+1, ..., N)
        Details D1..DJ followed by the smooth SJ. They are zero-phase (aligned
        in time with the signal) and add up exactly to it.
    """
    return _trim(_components(w, wavelet), boundary)


def imodwt(w, wavelet="sym4", boundary="periodic"):
    """Inverse MODWT: rebuild the signal from :func:`modwt` coefficients."""
    return _trim(_components(w, wavelet).sum(axis=0), boundary)
