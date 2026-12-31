"""PyTorch backend: differentiable MODWT on CPU or GPU.

Same transforms and output layout as the NumPy functions, computed with
``torch.fft`` on the tensor's device and dtype, so gradients flow through
them. Needs PyTorch (``pip install torch``).

    import torch
    from modwt import torch as mt

    x = torch.randn(32, 1000, device="cuda", requires_grad=True)
    w = mt.modwt(x, "la8", level=4)        # (5, 32, 1000)
    layer = mt.MODWTLayer("la8", level=4)   # (..., N) -> (..., J+1, N)

Filters are built once per (wavelet, length, level, device, dtype) and cached.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

try:
    import torch as _torch
except ImportError as e:  # pragma: no cover
    raise ImportError("modwt.torch needs PyTorch: pip install torch") from e

from ._causal import equivalent_filters
from ._transform import _check_boundary, _equivalent_transfers, max_level

__all__ = ["modwt", "imodwt", "modwtmra", "modwt_causal", "MODWTLayer"]


def _complex_dtype(dtype):
    return _torch.complex128 if dtype == _torch.float64 else _torch.complex64


@lru_cache(maxsize=64)
def _bank_np(wavelet, n, level):
    H, G = _equivalent_transfers(wavelet, n, level)
    return np.stack(list(H) + [G[-1]])  # (J+1, n) complex


_cache = {}


def _bank(wavelet, n, level, device, dtype):
    key = (wavelet, n, level, str(device), dtype)
    if key not in _cache:
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = _torch.as_tensor(_bank_np(wavelet, n, level), device=device,
                                       dtype=_complex_dtype(dtype))
    return _cache[key]


def _as_float(x):
    if not _torch.is_tensor(x):
        x = _torch.as_tensor(x, dtype=_torch.float64)
    if not x.is_floating_point():
        x = x.to(_torch.get_default_dtype())
    return x


def _expand(bank, total_dims):
    # bank (J+1, n) -> (J+1, 1, ..., 1, n) with total_dims dims, to broadcast
    # against a (J+1, ..., n) array
    return bank.reshape(bank.shape[:1] + (1,) * (total_dims - 2) + bank.shape[-1:])


def modwt(x, wavelet="sym4", level=None, boundary="periodic"):
    """Differentiable :func:`modwt.modwt`. ``x``: tensor (..., N) -> (J+1, ..., N)."""
    x = _as_float(x)
    _check_boundary(boundary)
    n0 = x.shape[-1]
    J = max_level(n0) if level is None else int(level)
    if not 1 <= J <= max_level(n0):
        raise ValueError(f"level must be between 1 and {max_level(n0)}")
    if boundary == "reflection":
        x = _torch.cat([x, _torch.flip(x, dims=[-1])], dim=-1)
    n = x.shape[-1]
    bank = _expand(_bank(wavelet, n, J, x.device, x.dtype), x.ndim + 1)
    X = _torch.fft.fft(x, dim=-1)
    return _torch.fft.ifft(bank * X.unsqueeze(0), dim=-1).real


def _components(w, wavelet):
    w = _as_float(w)
    if w.ndim < 2 or w.shape[0] < 2:
        raise ValueError("w must have shape (J+1, ..., N) as returned by modwt")
    J, n = w.shape[0] - 1, w.shape[-1]
    bank = _expand(_bank(wavelet, n, J, w.device, w.dtype), w.ndim)
    return _torch.fft.ifft(bank.conj() * _torch.fft.fft(w, dim=-1), dim=-1).real


def _trim(a, boundary):
    if _check_boundary(boundary) == "reflection":
        return a[..., : a.shape[-1] // 2]
    return a


def modwtmra(w, wavelet="sym4", boundary="periodic"):
    """Differentiable :func:`modwt.modwtmra`."""
    return _trim(_components(w, wavelet), boundary)


def imodwt(w, wavelet="sym4", boundary="periodic"):
    """Differentiable :func:`modwt.imodwt`."""
    return _trim(_components(w, wavelet).sum(dim=0), boundary)


def modwt_causal(x, wavelet="la8", level=3, fill_value=float("nan")):
    """Differentiable :func:`modwt.modwt_causal` (past-only).

    Warm-up entries are set to ``fill_value`` (NaN by default; use 0.0 to
    feed the output straight into a network).
    """
    x = _as_float(x)
    J = int(level)
    if J < 1:
        raise ValueError("level must be >= 1")
    n = x.shape[-1]
    H, G = equivalent_filters(wavelet, J)
    filters = list(H) + [G[-1]]
    L = max(len(f) for f in filters)
    nfft = 1 << int(np.ceil(np.log2(n + L - 1)))
    bank = np.zeros((J + 1, nfft))
    for j, f in enumerate(filters):
        bank[j, : len(f)] = f
    B = _torch.fft.rfft(_torch.as_tensor(bank, device=x.device, dtype=x.dtype), dim=-1)
    B = _expand(B, x.ndim + 1)
    out = _torch.fft.irfft(B * _torch.fft.rfft(x, n=nfft, dim=-1).unsqueeze(0), n=nfft, dim=-1)
    out = out[..., :n].clone()
    for j, f in enumerate(filters):
        out[j, ..., : min(len(f) - 1, n)] = fill_value
    return out


class MODWTLayer(_torch.nn.Module):
    """``nn.Module`` wrapper: input (..., N) -> output (..., J+1, N).

    The level axis is placed just before time, so for input (batch, channels,
    N) the output (batch, channels, J+1, N) can be flattened into
    ``channels * (J+1)`` feature maps. Has no trainable parameters.

    Parameters
    ----------
    wavelet, level :
        As in :func:`modwt`.
    causal : bool
        Use the past-only transform (warm-up filled with ``fill_value``).
    fill_value : float
        Warm-up value for the causal transform (default 0.0).
    """

    def __init__(self, wavelet="la8", level=3, causal=False, fill_value=0.0):
        super().__init__()
        self.wavelet = wavelet
        self.level = int(level)
        self.causal = bool(causal)
        self.fill_value = float(fill_value)

    def forward(self, x):
        if self.causal:
            w = modwt_causal(x, self.wavelet, self.level, fill_value=self.fill_value)
        else:
            w = modwt(x, self.wavelet, self.level)
        return w.movedim(0, -2)

    def extra_repr(self):
        return f"wavelet={self.wavelet!r}, level={self.level}, causal={self.causal}"
