# modwt user manual

**modwt** is a Python library for the maximal overlap discrete wavelet
transform (MODWT): the wavelet transform most used for analysing time series.
It follows the definitions in Percival & Walden's *Wavelet Methods for Time
Series Analysis* and is checked against the R package waveslim.

It gives you:

- the transform, its inverse and the multiresolution analysis (MRA), for a
  signal of **any length**;
- **wavelet statistics** with confidence intervals: variance by scale,
  correlation, cross-correlation at lags and correlation that changes over time;
- **leak-free forecasting** tools: a past-only transform, a live updater and a
  scikit-learn transformer;
- **plots** of every result;
- a **PyTorch backend** that runs on the GPU and supports gradients.

## Installation

modwt needs Python 3.10 or newer.

```bash
pip install modwt                # core: numpy, scipy, PyWavelets
pip install "modwt[forecast]"    # + scikit-learn (forecasting tools)
pip install "modwt[plot]"        # + matplotlib (plots)
pip install "modwt[torch]"       # + PyTorch (GPU backend)
pip install "modwt[all]"         # everything
```

To install from a copy of the source code instead, run the same commands from
the project folder with `.` in place of `modwt`, for example
`pip install ".[all]"`.

## Ten-line tour

```python
import numpy as np
import modwt as M

rng = np.random.default_rng(0)
x = np.cumsum(rng.standard_normal(1000))      # a random walk, any length

w = M.modwt(x, "la8", level=5)                # coefficients: W1..W5 and V5
mra = M.modwtmra(w, "la8")                    # details D1..D5 and smooth S5
assert np.allclose(mra.sum(axis=0), x)        # the MRA adds back up to x
assert np.allclose(M.imodwt(w, "la8"), x)     # and the inverse restores x

v = M.wvar(w, "la8")                          # wavelet variance with 95% intervals
print(v.variance.round(3))
```

## Where to go next

| If you want to... | Read |
|---|---|
| Decompose a signal and understand the output | [The transform](transform.md) |
| Choose a wavelet | [Wavelets](wavelets.md) |
| Measure variance or correlation by scale | [Statistics](statistics.md) |
| Build forecasting features without look-ahead bias | [Forecasting](forecasting.md) |
| Draw the results | [Plotting](plotting.md) |
| Run on a GPU or inside a neural network | [PyTorch](pytorch.md) |
| Know how the results were checked | [Validation](validation.md) |
| Look up a function | [API reference](api.md) |
| Fix a problem | [FAQ](faq.md) |

## Conventions used throughout

- **Time runs along the last axis.** A single signal is a 1-D array of length
  `N`; many signals are an array of shape `(..., N)`.
- **Coefficient arrays put the level first.** `modwt` returns shape
  `(J+1, ..., N)`: rows `0 .. J-1` are the wavelet coefficients W1..WJ and the
  last row is the scaling coefficients VJ.
- **Level j covers scale 2^(j-1) samples.** W1 holds changes over 1 sample,
  W2 over 2, W3 over 4, and so on. VJ holds what is left at scales of 2^J
  samples and longer.
- `import modwt as M` is used in every example.
