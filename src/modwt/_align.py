"""Circular-shift alignment of MODWT coefficients (time alignment).

MODWT coefficients lag the signal by an amount that grows with the level.
Shifting each row back by the filter's "center of energy" lines the
coefficients up with the events in the signal that produce them
(Percival & Walden 2000, Sec. 4.8; Wickerhauser 1994). The formula is the
one used by waveslim's ``phase.shift``, valid for any filter:

* wavelet row j:  round(2**(j-1) * (e_g + e_h) - e_g)
* scaling row J:  round((2**J - 1) * e_g)

where ``e_f = sum(l * f_l**2) / sum(f_l**2)``. Rounding is half-to-even, as
in R.

Aligned coefficients use values on both sides of each time, so like the MRA
they leak future values: do not use them as forecasting features.
"""
from __future__ import annotations

import numpy as np

from ._filters import modwt_filters

__all__ = ["phase_shifts", "align"]


def _center_of_energy(f: np.ndarray) -> float:
    f = np.asarray(f, float)
    return float(np.sum(np.arange(len(f)) * f ** 2) / np.sum(f ** 2))


def phase_shifts(wavelet, level: int) -> np.ndarray:
    """Number of samples each row (W1..WJ, VJ) is advanced by :func:`align`."""
    h, g = modwt_filters(wavelet)
    eg, eh = _center_of_energy(g), _center_of_energy(h)
    J = int(level)
    shifts = [np.round(2 ** (j - 1) * (eg + eh) - eg) for j in range(1, J + 1)]
    shifts.append(np.round((2 ** J - 1) * eg))
    return np.asarray(shifts, dtype=int)


def align(w, wavelet, inverse=False):
    """Circularly shift MODWT coefficients so they line up with the signal.

    Parameters
    ----------
    w : ndarray, shape (J+1, ..., N)
        :func:`modwt` output (periodic boundary).
    wavelet : str or pywt.Wavelet
    inverse : bool
        Undo a previous alignment (needed before :func:`imodwt`).

    Returns
    -------
    ndarray, same shape as ``w``.
    """
    w = np.asarray(w, dtype=float)
    if w.ndim < 2 or w.shape[0] < 2:
        raise ValueError("w must have shape (J+1, ..., N) as returned by modwt")
    shifts = phase_shifts(wavelet, w.shape[0] - 1)
    sign = 1 if inverse else -1
    return np.stack([np.roll(w[r], sign * s, axis=-1) for r, s in enumerate(shifts)])
