"""MODWT filter construction (Percival & Walden convention).

Two naming schemes are accepted:

* Percival & Walden / waveslim names: ``'haar'``, ``'dN'`` (Daubechies
  extremal phase, N = filter length, e.g. ``'d4'``, ``'d8'``) and ``'laN'``
  (least asymmetric, e.g. ``'la8'``, ``'la16'``). These reproduce the
  coefficients of the R package waveslim and the WMTSA toolkit exactly.
* Fejér-Korovkin filters ``'fk4'``, ``'fk6'``, ``'fk8'``, ``'fk14'``,
  ``'fk22'`` (see ``_fk.py`` for their source).
* Any orthogonal PyWavelets name (``'db4'``, ``'sym4'``, ``'coif2'``, ...),
  using PyWavelets' reconstruction low-pass filter as the scaling filter.

``'dN'`` and ``'db{N/2}'`` are the same filter. ``'laN'`` and ``'sym{N/2}'``
are time-reversed versions of each other: they give the same MRA and the same
energy per level (biased wavelet variance), but different coefficients, so
unbiased variance and correlation estimates differ slightly. Use ``'laN'``
to match waveslim / WMTSA results.

In every case the wavelet filter is built from the scaling filter by the
quadrature-mirror rule ``h_l = (-1)**l * g_{L-1-l}`` (P&W eq. 75a).
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pywt

__all__ = ["modwt_filters", "wavelet_filter_length"]

_PW_NAME = re.compile(r"^(d|la)(\d+)$")

from ._fk import FEJER_KOROVKIN


def _check_orthogonal(w: pywt.Wavelet) -> pywt.Wavelet:
    if not w.orthogonal:
        raise ValueError(
            f"Wavelet {w.name!r} is not orthogonal. The MODWT needs an orthogonal "
            "wavelet (haar, dN, laN, dbN, symN, coifN, ...)."
        )
    return w


def _scaling_filter(wavelet) -> np.ndarray:
    """Level-1 DWT scaling filter g (sum = sqrt(2)) in P&W orientation."""
    if isinstance(wavelet, pywt.Wavelet):
        return np.asarray(_check_orthogonal(wavelet).rec_lo, dtype=float)
    if not isinstance(wavelet, str):
        raise TypeError("wavelet must be a name (str) or a pywt.Wavelet")
    if wavelet in FEJER_KOROVKIN:
        return np.asarray(FEJER_KOROVKIN[wavelet], dtype=float)
    if wavelet.startswith("fk"):
        raise ValueError(
            f"{wavelet!r} is not available; Fejer-Korovkin filters: "
            + ", ".join(FEJER_KOROVKIN)
        )
    m = _PW_NAME.match(wavelet)
    if m:
        kind, length = m.group(1), int(m.group(2))
        if length < 2 or length % 2:
            raise ValueError(f"{wavelet!r}: filter length must be even")
        if kind == "d":
            if length < 4:
                raise ValueError("'d2' is the Haar filter; use 'haar'")
            return np.asarray(pywt.Wavelet(f"db{length // 2}").rec_lo, dtype=float)
        if length < 8:
            raise ValueError("least-asymmetric filters start at 'la8'")
        name = f"sym{length // 2}"
        if name not in pywt.wavelist("sym"):
            raise ValueError(f"{wavelet!r} is not available (no {name} in PyWavelets)")
        # P&W's LA filters are PyWavelets' symlets time-reversed.
        return np.asarray(pywt.Wavelet(name).dec_lo, dtype=float)
    if wavelet not in pywt.wavelist(kind="discrete"):
        raise ValueError(
            f"Unknown wavelet {wavelet!r}. Use 'haar', 'dN', 'laN' or an orthogonal "
            "name from pywt.wavelist(kind='discrete'), e.g. 'db4', 'sym4', 'coif2'."
        )
    return np.asarray(_check_orthogonal(pywt.Wavelet(wavelet)).rec_lo, dtype=float)


def _build(g: np.ndarray):
    L = len(g)
    h = np.array([(-1) ** l * g[L - 1 - l] for l in range(L)])
    h_t, g_t = h / np.sqrt(2.0), g / np.sqrt(2.0)
    h_t.setflags(write=False)
    g_t.setflags(write=False)
    return h_t, g_t


@lru_cache(maxsize=128)
def _filters_by_name(name: str):
    return _build(_scaling_filter(name))


def modwt_filters(wavelet):
    """Return the MODWT wavelet and scaling filters ``(h_tilde, g_tilde)``.

    These follow Percival & Walden (2000), *Wavelet Methods for Time Series
    Analysis*: the DWT filters divided by ``sqrt(2)``, so that
    ``sum(g_tilde) = 1``, ``sum(h_tilde) = 0`` and
    ``sum(h_tilde**2) = sum(g_tilde**2) = 1/2``.
    """
    if isinstance(wavelet, str):
        return _filters_by_name(wavelet)
    return _build(_scaling_filter(wavelet))


def wavelet_filter_length(wavelet) -> int:
    """Length ``L`` of the level-1 filter."""
    return len(modwt_filters(wavelet)[0])


def _transfer(filt: np.ndarray, n: int) -> np.ndarray:
    """DFT of a filter periodized to length ``n`` (works when len(filt) > n)."""
    per = np.zeros(n)
    np.add.at(per, np.arange(len(filt)) % n, filt)
    return np.fft.fft(per)
