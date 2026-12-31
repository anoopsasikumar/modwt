"""modwt: the maximal overlap discrete wavelet transform for Python.

Any signal length, Percival & Walden scaling, zero-phase multiresolution
analysis, wavelet variance / correlation / cross-correlation with confidence
intervals, and a causal (past-only) transform for leak-free forecasting.

scikit-learn tools live in :mod:`modwt.forecast`, plots in :mod:`modwt.plot`
and the differentiable PyTorch backend in :mod:`modwt.torch`.
"""
from ._align import align, phase_shifts
from ._causal import MODWTStream, equivalent_filters, modwt_causal, warmup_length
from ._filters import modwt_filters, wavelet_filter_length
from ._stats import (
    WaveletCorrelation,
    WaveletCrossCorrelation,
    WaveletRollingCorrelation,
    WaveletVariance,
    boundary_count,
    wcorr,
    wcorr_rolling,
    wvar,
    wxcorr,
)
from ._transform import imodwt, max_level, modwt, modwtmra

__version__ = "0.3.0"

__all__ = [
    "modwt",
    "imodwt",
    "modwtmra",
    "max_level",
    "align",
    "phase_shifts",
    "modwt_causal",
    "MODWTStream",
    "warmup_length",
    "equivalent_filters",
    "wvar",
    "wcorr",
    "wxcorr",
    "wcorr_rolling",
    "boundary_count",
    "modwt_filters",
    "wavelet_filter_length",
    "WaveletVariance",
    "WaveletCorrelation",
    "WaveletCrossCorrelation",
    "WaveletRollingCorrelation",
    "__version__",
]
