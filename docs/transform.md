# The transform

## What the MODWT does

The MODWT splits a signal into pieces that each describe one range of time
scales. Unlike the ordinary discrete wavelet transform (DWT), it keeps every
sample at every level, so:

- it works for **any signal length**, not just powers of two;
- shifting the signal in time shifts the coefficients the same way (the DWT
  does not have this property);
- its coefficients and its MRA line up with the original samples one for one.

The price is redundancy: `J` levels give `J+1` arrays of length `N`.

## Forward transform

```python
import numpy as np
import modwt as M

rng = np.random.default_rng(1)
t = np.arange(1000)
x = np.sin(2 * np.pi * t / 50) + 0.4 * rng.standard_normal(1000)

w = M.modwt(x, wavelet="la8", level=4)
print(w.shape)            # (5, 1000): W1, W2, W3, W4, V4
```

Arguments:

- `wavelet`: a wavelet name, see [Wavelets](wavelets.md). The default is
  `'sym4'`, MATLAB's default; `'la8'` reproduces waveslim and the
  Percival & Walden book.
- `level`: number of levels `J`. The default and the maximum are
  `floor(log2(N))`.
- `boundary`: `'periodic'` (default) or `'reflection'`, see below.

The transform conserves energy: the squared coefficients add up to the squared
signal.

```python
assert np.isclose(np.sum(w ** 2), np.sum(x ** 2))
```

## Inverse transform

```python
x_back = M.imodwt(w, "la8")
assert np.allclose(x_back, x)     # exact to about 1e-12
```

Use the same wavelet and boundary as in the forward transform.

## Multiresolution analysis (MRA)

The MRA turns the coefficients back into signals, one per level, that add up
exactly to the original:

```python
mra = M.modwtmra(w, "la8")        # D1, D2, D3, D4, S4
assert np.allclose(mra.sum(axis=0), x)
```

- **Details D1..DJ** hold the part of the signal at each scale.
- **The smooth SJ** holds the slow trend.
- Every component is **zero-phase**: its peaks and edges sit at the same times
  as in the signal.

> **Warning: do not use the MRA for forecasting features.** Zero-phase means
> each component at time *t* is built from values on both sides of *t*,
> including future ones. See [Forecasting](forecasting.md).

## Boundaries

The filters need values before the start of the signal. Two options fill them:

- **`'periodic'`** treats the signal as if it wrapped around: the start
  borrows values from the end. Results have length `N`. The first `L_j - 1`
  coefficients of level j are affected; `M.boundary_count(wavelet, j, N)` gives
  that number.
- **`'reflection'`** appends a reversed copy of the signal first, which avoids
  the jump between the end and the start. `modwt` then returns `2N` columns,
  like MATLAB and waveslim; `imodwt` and `modwtmra` cut the result back to `N`.

```python
wr = M.modwt(x, "la8", 4, boundary="reflection")
print(wr.shape)                                    # (5, 2000)
mra_r = M.modwtmra(wr, "la8", boundary="reflection")
print(mra_r.shape)                                 # (5, 1000)
print(M.boundary_count("la8", 4, 1000))            # 105 affected coefficients at level 4
```

## Time alignment

Raw coefficients lag the signal by an amount that grows with the level.
`align` shifts each row back by the filter's "center of energy", so peaks in
the coefficients sit over the events that caused them:

```python
a = M.align(w, "la8")
print(M.phase_shifts("la8", 4))                    # samples moved per row
assert np.array_equal(M.align(a, "la8", inverse=True), w)
```

Undo the alignment before calling `imodwt`. Aligned coefficients look at both
sides of each time, so like the MRA they must not be used as forecasting
features.

## Many signals at once

Every function works along the last axis, so a whole panel transforms in one
call:

```python
X = rng.standard_normal((20, 3, 500))              # 20 x 3 signals
W = M.modwt(X, "d4", 4)
print(W.shape)                                     # (5, 20, 3, 500)
assert np.allclose(M.imodwt(W, "d4"), X)
```

## Performance

The transform is computed with FFTs, so each level costs about as much as one
FFT of the signal. A million samples at 8 levels takes well under a second on
a laptop CPU; the [PyTorch backend](pytorch.md) is faster still, especially on
a GPU.
