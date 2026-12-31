# Plotting

`modwt.plot` draws every result with matplotlib (`pip install "modwt[plot]"`).
Each function returns the figure or axes it drew on, so you can keep styling
it with ordinary matplotlib calls. `plot_wvar` and `plot_wxcorr` also take
`ax=` to draw into a layout of your own.

```python
import numpy as np
import matplotlib.pyplot as plt
import modwt as M
from modwt import plot as P

rng = np.random.default_rng(0)
n = 1024
t = np.arange(n)
x = np.sin(2 * np.pi * t / 64) + 0.5 * np.sin(2 * np.pi * t / 8) + 0.3 * rng.standard_normal(n)
w = M.modwt(x, "la8", 5)
```

## Coefficients

```python
fig, axes = P.plot_modwt(w, x=x, wavelet="la8")
```

One panel per row, with the signal on top when `x` is given. Passing the
wavelet shades the boundary-affected start of each row.

![MODWT coefficients](images/modwt.png)

## Multiresolution analysis

```python
fig, axes = P.plot_mra(M.modwtmra(w, "la8"), x=x)
```

![MRA](images/mra.png)

## Wavelet variance

```python
X = np.stack([x, np.cumsum(rng.standard_normal(n)), rng.standard_normal(n)])
v = M.wvar(M.modwt(X, "la8", 6), "la8")
ax = P.plot_wvar(v, labels=["signal", "random walk", "white noise"])
```

Variance against scale on log-log axes, with interval bars. It takes one
series or up to three (pass `labels` for the legend); for more, plot subsets
or one panel per group. The scaling row is left out unless
`include_scaling=True`, because it is usually much larger.

![Wavelet variance](images/wvar.png)

## Cross-correlation

```python
y = np.roll(x, 5) + 0.5 * rng.standard_normal(n)
ax = P.plot_wxcorr(M.wxcorr(M.modwt(y, "la8", 5), w, "la8", max_lag=20))
```

A heatmap of levels against lags on a blue-grey-red scale from -1 to 1. A dot
marks the strongest correlation at each level; here it sits at lag 5.

![Cross-correlation](images/wxcorr.png)

## Rolling correlation

```python
z = np.where(t < 512, x, rng.standard_normal(n)) + 0.3 * rng.standard_normal(n)
rc = M.wcorr_rolling(M.modwt(x, "la8", 4), M.modwt(z, "la8", 4), "la8", window=160)
fig, axes = P.plot_wcorr_rolling(rc)
```

One panel per level with the confidence band shaded. Choose levels with
`levels=[1, 2]` and pass real time stamps with `t=`.

![Rolling correlation](images/rolling.png)

## Saving

```python
fig.savefig("rolling.png", dpi=150, bbox_inches="tight")
plt.close("all")
```

`examples/make_figures.py` regenerates the figures on this page.
