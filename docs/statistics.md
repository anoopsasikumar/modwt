# Statistics

modwt estimates how a signal's variance, and two signals' correlation, are
spread across time scales, with confidence intervals. All the methods follow
Percival & Walden (2000, chapter 8) and Whitcher, Guttorp & Percival (2000).

Every statistic takes the output of `modwt` for one series, shape `(J+1, N)`,
or for many series, shape `(J+1, ..., N)` (see [Many series](#many-series)).
Statistics assume the periodic boundary.

## Wavelet variance

The wavelet variance at level j says how much of the signal's variability
happens at scale 2^(j-1) samples.

```python
import numpy as np
import modwt as M

rng = np.random.default_rng(0)
x = np.cumsum(rng.standard_normal(2000))
w = M.modwt(x, "la8", 6)

v = M.wvar(w, "la8")
print(v.to_frame().round(4))      # needs pandas
```

The result has the fields `level`, `scale`, `variance`, `lower`, `upper`,
`n_coeffs` and `labels`, plus the settings used.

**Reading it:** for white noise the variance halves at each level; for a
random walk it doubles. On a log-log plot of variance against scale, the slope
tells you about the kind of memory in the series.

### Options

| Argument | Choices | Meaning |
|---|---|---|
| `estimator` | `'unbiased'` (default), `'biased'` | Unbiased drops the boundary-affected coefficients; biased uses all N. |
| `ci_method` | `'chi2eta3'` (default), `'chi2eta1'`, `'gaussian'` | How the confidence interval is built (below). |
| `conf` | e.g. `0.95` | Coverage of the interval. |
| `include_scaling` | `False` (default), `True` | Add a final row for VJ, as MATLAB's `modwtvar` and waveslim do. |

### Confidence intervals

- **`chi2eta3`**: a chi-square interval with `max(M_j / 2^j, 1)` degrees of
  freedom, where `M_j` is the number of coefficients used. Simple and
  robust; the usual default.
- **`chi2eta1`**: a chi-square interval whose degrees of freedom are
  estimated from the coefficients' autocovariance. Adapts to the data.
- **`gaussian`**: a normal interval based on the same autocovariance. Its lower
  bound is not clipped and can be negative for short series.

### Too many levels for the data

With long filters and short series, every coefficient at a coarse level can be
boundary-affected. That level's variance is then `NaN` and a warning
explains what to change: fewer levels, a shorter wavelet, or
`estimator='biased'`.

## Wavelet correlation

```python
y = x + 3 * rng.standard_normal(2000)          # x plus noise
wy = M.modwt(y, "la8", 6)

c = M.wcorr(w, wy, "la8")
print(c.correlation.round(2))                   # low at fine scales, high at coarse
```

The result has `covariance`, `correlation`, `lower`, `upper` and `n_coeffs`
per level. The intervals use Fisher's z transform with `floor(M_j / 2^j)`
effective samples; they are `NaN` when that number is 3 or less.

To reproduce waveslim's `wave.correlation`, which counts effective samples
from the series length, pass `n=len(x)`.

## Cross-correlation at lags

`wxcorr` asks whether one series leads the other, scale by scale.

```python
lead = 4
s = rng.standard_normal(4000 + lead)
a, b = s[:-lead], s[lead:]                      # b leads a by 4 steps
xc = M.wxcorr(M.modwt(a, "d4", 3), M.modwt(b, "d4", 3), "d4", max_lag=10)
print(xc.lags[np.argmax(xc.correlation[0])])    # 4
```

`xc.correlation[j-1, i]` is the level-j correlation at lag `xc.lags[i]`.
**A peak at a positive lag k means the first series follows the second by k
steps.** The estimator is the same as waveslim's `spin.correlation`.
`xc.to_frame()` gives a long table with columns level, lag, correlation,
lower and upper.

## Correlation over time

`wcorr_rolling` measures the correlation in a trailing window, so you can see
a relationship strengthen or break down.

```python
n = 3000
common = rng.standard_normal(n)
p = common + 0.3 * rng.standard_normal(n)
q = np.where(np.arange(n) < 1500, common, rng.standard_normal(n)) + 0.3 * rng.standard_normal(n)
rc = M.wcorr_rolling(M.modwt(p, "haar", 3), M.modwt(q, "haar", 3), "haar", window=200)
before = np.nanmean(rc.correlation[0, 300:1500])
after = np.nanmean(rc.correlation[0, 1800:])
print(round(before, 2), round(after, 2))         # high before the break, near 0 after
```

`rc.correlation[j-1, t]` uses the `window` coefficients ending at time t.
Windows that would include boundary-affected coefficients give `NaN`. Each
value uses only data up to time t, so with [`modwt_causal`](forecasting.md)
coefficients the whole calculation is causal.

Coarse levels need long windows: the intervals use `floor(window / 2^j)`
effective samples.

## Many series

Pass a panel and every array in the result gains the batch dimensions in
front:

```python
X = np.cumsum(rng.standard_normal((50, 1000)), axis=1)   # 50 series
W = M.modwt(X, "la8", 5)                                  # (6, 50, 1000)
v = M.wvar(W, "la8")
print(v.variance.shape)                                   # (50, 5)
df = v.to_frame()                                         # long format, 'series' column
print(df.columns.tolist())
```

The same works for `wcorr`, `wxcorr` and `wcorr_rolling` with two panels of
the same shape. Results equal running each series on its own.

## References

- Percival, D. B. & Walden, A. T. (2000). *Wavelet Methods for Time Series
  Analysis*. Cambridge University Press.
- Whitcher, B., Guttorp, P. & Percival, D. B. (2000). Wavelet analysis of
  covariance with application to atmospheric time series. *Journal of
  Geophysical Research*, 105(D11), 14941-14962.
