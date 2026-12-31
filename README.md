# modwt

[![tests](https://github.com/anoopsasikumar/modwt/actions/workflows/tests.yml/badge.svg)](https://github.com/anoopsasikumar/modwt/actions/workflows/tests.yml)
[![docs](https://github.com/anoopsasikumar/modwt/actions/workflows/docs.yml/badge.svg)](https://anoopsasikumar.github.io/modwt/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/anoopsasikumar/modwt/blob/main/LICENSE)

**[User manual](https://anoopsasikumar.github.io/modwt/)** (also readable in [`docs/`](https://github.com/anoopsasikumar/modwt/blob/main/docs/index.md))

The maximal overlap discrete wavelet transform (MODWT) for Python, done the
way Percival & Walden define it, with the statistics and forecasting tools
built on it:

- **Any signal length.** No "length must be a multiple of 2^J" restriction
  (unlike `pywt.swt`).
- **Percival & Walden scaling.** Filters are the DWT filters / √2, so energy
  is conserved and variance splits cleanly across scales.
- **Zero-phase multiresolution analysis.** `modwtmra` gives details D1..DJ and
  smooth SJ that line up in time with the signal and add up to it exactly.
- **Wavelet statistics.** Wavelet variance (with the scaling row, as MATLAB
  reports it), covariance, correlation, cross-correlation at lags and
  time-varying correlation, all with confidence intervals and all using only
  coefficients not affected by the boundary.
- **Leak-free forecasting.** A causal (past-only) transform, a streaming
  updater for live data and a scikit-learn transformer that carries history
  from training into test data.
- **Panels of series.** Every statistic accepts many series at once.
- **Time alignment.** `align` shifts coefficients to line up with the signal
  (matches waveslim's `phase.shift`).
- **Plots.** Variance by scale, coefficient and MRA panels, cross-correlation
  heatmaps and rolling correlation (matplotlib).
- **PyTorch backend.** Differentiable transforms on CPU or GPU, plus an
  `nn.Module` layer.
- **Validated against R's waveslim.** Coefficients, MRA, wavelet variance,
  correlation and cross-correlation match waveslim 1.8.4 to within its stored
  filter precision (1e-14 to 1e-8).
- Periodic or reflection boundaries, batched signals along the last axis,
  Percival & Walden filter names (`haar`, `d4`…`d20`, `la8`…`la40`),
  Fejér-Korovkin filters (`fk4`, `fk6`, `fk8`, `fk14`, `fk22`) and every
  orthogonal wavelet in PyWavelets (`dbN`, `symN`, `coifN`, ...). Fast: about
  half a second for a million points at 8 levels.

## Install

```bash
pip install modwt          # once released on PyPI
pip install .              # from this folder: numpy, scipy, PyWavelets
pip install ".[forecast]"  # + scikit-learn, for modwt.forecast
pip install ".[plot]"      # + matplotlib, for modwt.plot
pip install ".[torch]"     # + PyTorch, for modwt.torch
pip install ".[all]"       # everything
pip install ".[test]"      # + pytest, pandas, scikit-learn, matplotlib
```

## Quick start

```python
import numpy as np
import modwt as M

x = np.cumsum(np.random.default_rng(0).standard_normal(1000))  # any length

w   = M.modwt(x, "la8", level=5)    # shape (6, 1000): W1..W5, V5
xr  = M.imodwt(w, "la8")            # back to x (to ~1e-12)
mra = M.modwtmra(w, "la8")          # D1..D5, S5; mra.sum(axis=0) == x

v = M.wvar(w, "la8", include_scaling=True)   # unbiased variance, 95% CIs
print(v.to_frame())                          # needs pandas
```

## Wavelet statistics

```python
y = x + np.random.default_rng(1).standard_normal(1000)
wy = M.modwt(y, "la8", 5)

c  = M.wcorr(w, wy, "la8")                    # correlation by level, Fisher-z CIs
xc = M.wxcorr(w, wy, "la8", max_lag=20)       # xc.correlation[level-1, lag]
rc = M.wcorr_rolling(w, wy, "la8", window=128)  # rc.correlation[level-1, t]
```

- `wxcorr`: a peak at lag k > 0 means the first series follows the second by k
  steps. Same estimator as waveslim's `spin.correlation`.
- `wcorr_rolling`: each value uses the `window` coefficients ending at time t,
  so with `modwt_causal` input it is fully causal. Coarse levels need long
  windows for usable intervals (effective samples `window / 2^j`).

## Leak-free forecasting

**The trap:** decomposing the whole series and then splitting into train and
test. `modwtmra` is zero-phase: its components at time t use values after t.
`examples/leakage_demo.py` forecasts the next value of pure white noise, which
is unpredictable:

| Features | Out-of-sample R² |
|---|---|
| MRA of the full series | **+0.500** (fake) |
| Periodic MODWT coefficients, boundary rows dropped | −0.004 |
| `modwt_causal` | −0.004 |

Raw MODWT coefficients only look backwards. The periodic transform breaks
that only in its first `L_j − 1` rows, where it wraps around to the end of the
series. `modwt_causal` removes the wrap and marks those rows NaN.

```python
from modwt import modwt_causal, MODWTStream, warmup_length

c = modwt_causal(x, "la8", level=4)   # row t uses x[:t+1] only; NaN warm-up
warmup_length("la8", 4)                # 105 rows

stream = MODWTStream("la8", level=4)   # live data, one point at a time
for value in new_values:
    coeffs = stream.update(value)      # W1..W4, V4 at this time
```

scikit-learn, with `TimeSeriesSplit`:

```python
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from modwt.forecast import MODWTFeatures

pipe = make_pipeline(MODWTFeatures("d4", level=3),
                     HistGradientBoostingRegressor())   # tolerates warm-up NaNs
pipe.fit(X_train, y_train)
pipe.predict(X_test)   # test features start from the end of X_train: no NaNs, no leak
```

`MODWTFeatures` takes arrays or DataFrames (DataFrame in, DataFrame out, with
names like `price_W1`). `transform` assumes its input comes straight after
the training data. Options: `include_scaling`, `keep_input`, and
`warmup='nan'|'zero'`. `drop_warmup(X, y, n=f.n_warmup_)` trims warm-up rows
for models that reject NaNs. Short filters (`haar`, `d4`) need the shortest
warm-up.

## Several series at once

Transform a panel in one call and pass it to any statistic. Result arrays get
the batch dimensions in front; `to_frame()` returns long format with a
`series` column.

```python
X = np.random.default_rng(2).standard_normal((50, 2000)).cumsum(axis=1)  # 50 series
W = M.modwt(X, "la8", 6)              # (7, 50, 2000)
v = M.wvar(W, "la8")                  # v.variance.shape == (50, 6)
```

## Time alignment

Raw MODWT coefficients lag the signal by an amount that grows with the level.
`align` shifts each row back by the filter's center of energy so features
line up with the events that cause them (same formula as waveslim's
`phase.shift`, which it matches):

```python
a = M.align(w, "la8")                 # aligned rows
w_back = M.align(a, "la8", inverse=True)
M.phase_shifts("la8", 5)              # samples moved per row
```

Aligned coefficients look at values on both sides of each time, so, like the
MRA, they **must not be used as forecasting features**.

## Plots

```python
from modwt import plot as P

P.plot_modwt(w, x=x, wavelet="la8")      # coefficients, boundary region shaded
P.plot_mra(mra, x=x)                     # details and smooth
P.plot_wvar(M.wvar(W[:, :3], "la8"), labels=["a", "b", "c"])   # up to 3 series
P.plot_wxcorr(M.wxcorr(w, wy, "la8"))    # level x lag heatmap, peak marked
P.plot_wcorr_rolling(M.wcorr_rolling(w, wy, "la8", window=160))
```

| | |
|---|---|
| ![wavelet variance](https://raw.githubusercontent.com/anoopsasikumar/modwt/main/docs/images/wvar.png) | ![cross-correlation](https://raw.githubusercontent.com/anoopsasikumar/modwt/main/docs/images/wxcorr.png) |
| ![MODWT coefficients](https://raw.githubusercontent.com/anoopsasikumar/modwt/main/docs/images/modwt.png) | ![rolling correlation](https://raw.githubusercontent.com/anoopsasikumar/modwt/main/docs/images/rolling.png) |

`examples/make_figures.py` regenerates these.

## PyTorch (GPU, differentiable)

```python
import torch
from modwt import torch as mt

x = torch.randn(32, 1000, device="cuda", requires_grad=True)
w = mt.modwt(x, "la8", level=4)                 # (5, 32, 1000)
mra = mt.modwtmra(w, "la8"); xr = mt.imodwt(w, "la8")
c = mt.modwt_causal(x, "la8", 4, fill_value=0.0)

layer = mt.MODWTLayer("la8", level=4, causal=True)   # (..., N) -> (..., 5, N)
```

Same numbers as the NumPy functions (to ~1e-15 in float64, ~1e-6 in
float32), keeps the input's device and dtype, and passes
`torch.autograd.gradcheck`. Tested on CPU and on an NVIDIA Tesla T4 (Google
Colab): `tests/test_torch_gpu.py` runs every check on the GPU and is skipped
automatically on machines without one.

Speed on a Tesla T4 (`examples/gpu_benchmark.py`, `la8`, best of 5):

| Batch × length | Levels | NumPy | PyTorch CPU | PyTorch GPU | GPU vs NumPy |
|---|---|---|---|---|---|
| 1 × 1,000,000 | 8 | 785 ms | 258 ms | 4.0 ms | 198× |
| 64 × 16,384 | 6 | 186 ms | 85 ms | 2.2 ms | 84× |
| 1024 × 2,048 | 5 | 285 ms | 143 ms | 2.8 ms | 101× |

The GPU runs in float32 and NumPy in float64, and the timings exclude copying
data to the GPU, so treat the ratios as the gain for data already on the GPU
(for example inside a training loop).

## Fejér-Korovkin filters

`fk4`, `fk6`, `fk8`, `fk14` and `fk22` (Nielsen 2001) are available under
those names. Their coefficients come from the R package waveslim (BSD-3,
see `NOTICE.md`), refined to exact orthogonality: reconstruction is exact to
~1e-15. The refinement moved coefficients by at most 2.5e-9, except `fk22`,
whose published values miss the zero-sum condition by ~1e-5 and moved by
5.6e-7. There is no `fk18` (waveslim has none), and the coefficients have not
been compared with MATLAB's `fejerkorovkin`.

## API

| Function | What it does |
|---|---|
| `modwt(x, wavelet='sym4', level=None, boundary='periodic')` | Forward MODWT. Returns `(J+1, ..., N)`; reflection returns `2N` columns. Default level `floor(log2(N))`. |
| `imodwt(w, wavelet, boundary)` | Inverse MODWT. |
| `modwtmra(w, wavelet, boundary)` | Multiresolution analysis D1..DJ, SJ (zero-phase, **not** for features). |
| `modwt_causal(x, wavelet='la8', level=3)` | Past-only MODWT, NaN warm-up. |
| `MODWTStream(wavelet, level, n_channels=1)` | `update(value)` / `update_many(values)` for live data. |
| `warmup_length(wavelet, level)` | Leading NaN rows of the causal transform. |
| `wvar(w, wavelet, estimator='unbiased', ci_method='chi2eta3', conf=0.95, include_scaling=False)` | Wavelet variance by level. CI methods: `chi2eta3`, `chi2eta1`, `gaussian` (P&W §8.4). |
| `wcorr(w1, w2, wavelet, conf=0.95, n=None)` | Wavelet covariance and correlation, Fisher-z CIs (Whitcher et al. 2000). `n=len(x)` reproduces waveslim's `wave.correlation`. |
| `wxcorr(w1, w2, wavelet, max_lag=20, conf=0.95)` | Cross-correlation at lags −max_lag..max_lag, by level. |
| `wcorr_rolling(w1, w2, wavelet, window=64, conf=0.95)` | Trailing-window correlation over time, by level. |
| `align(w, wavelet, inverse=False)`, `phase_shifts(wavelet, level)` | Time alignment by circular shift (not for forecasting features). |
| `boundary_count(wavelet, j, N)` | Boundary-affected level-j coefficients, `L_j − 1`. |
| `modwt_filters(wavelet)`, `equivalent_filters(wavelet, level)` | Level-1 and level-j filters. |
| `modwt.forecast.MODWTFeatures`, `drop_warmup` | scikit-learn transformer and helper. |
| `modwt.plot.plot_modwt / plot_mra / plot_wvar / plot_wxcorr / plot_wcorr_rolling` | Plots (matplotlib). |
| `modwt.torch.modwt / imodwt / modwtmra / modwt_causal / MODWTLayer` | PyTorch backend. |

Statistics functions accept one series `(J+1, N)` or many `(J+1, ..., N)` and
return small result objects with a `to_frame()` method.

## Choosing a wavelet name

| You want | Use |
|---|---|
| Results identical to waveslim / WMTSA / Percival & Walden's book | `la8`, `la16`, `d4`, `d8`, `haar`, ... |
| PyWavelets' filters | `sym4`, `db4`, `coif2`, ... |

`dN` and `db{N/2}` are the same filter. `laN` and `sym{N/2}` are
time-reversed copies: the MRA and the energy per level are identical, but the
coefficients differ, so unbiased variance and correlation estimates differ
slightly.

## How it relates to R, MATLAB and PyWavelets

- **R waveslim:** `tests/test_waveslim.py` checks periodic and reflection
  coefficients, MRA, wavelet variance including the scaling row (eta3 and
  Gaussian intervals), correlation and cross-correlation against stored
  waveslim 1.8.4 output (`tests/data/make_waveslim_reference.R` regenerates
  it). One waveslim quirk: its Gaussian interval returns NA when boundary
  coefficients are masked, so the reference strips them first.
- Coefficients follow Percival & Walden's pyramid algorithm (eq. 177a)
  exactly; the tests also check this against a direct time-domain version.
- `pywt.swt(norm=True, trim_approx=True)` agrees on per-level energy and
  `pywt.mra` gives the identical MRA, where pywt can run at all (length a
  multiple of 2^J).
- [modwtpy](https://github.com/pistonly/modwtpy), which follows MATLAB's
  `modwt`, uses time-reversed filters. Its coefficients sit at a different
  time alignment, but per-level energies and the MRA match exactly.
  **Not yet checked against MATLAB output directly.**
- The scaling-row confidence interval uses eta3 with `2^(J+1)`, following
  waveslim; MATLAB may differ.

## Limitations (v0.3)

- Statistics use the periodic boundary only.
- Fejér-Korovkin coefficients are not checked against MATLAB, and `fk18` is
  missing.
- `MODWTStream` updates in pure numpy (fine for live data, slow for bulk
  backfills; use `modwt_causal` for those).

## Running the tests

```bash
pytest                          # ~270 tests; GPU tests run only on a CUDA machine
python examples/leakage_demo.py
```

## References

- Percival, D. B. & Walden, A. T. (2000). *Wavelet Methods for Time Series Analysis*. Cambridge University Press.
- Whitcher, B., Guttorp, P. & Percival, D. B. (2000). Wavelet analysis of covariance with application to atmospheric time series. *Journal of Geophysical Research*, 105(D11), 14941–14962.

## License

MIT. Fejér-Korovkin coefficients derive from waveslim (BSD-3); see `NOTICE.md`.
