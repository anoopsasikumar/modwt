# API reference

Every function has a full docstring: `help(M.wvar)` shows it.
`import modwt as M` throughout.

## Transforms

### `M.modwt(x, wavelet='sym4', level=None, boundary='periodic')`
Forward MODWT along the last axis.
- `x`: array of shape `(..., N)`, any `N >= 2`.
- `level`: `J`, from 1 to `floor(log2(N))` (the default).
- `boundary`: `'periodic'` or `'reflection'` (the latter returns `2N` columns).
- **Returns** an array of shape `(J+1, ..., N)`: W1..WJ, then VJ.

### `M.imodwt(w, wavelet='sym4', boundary='periodic')`
Inverse MODWT. **Returns** the signal, shape `(..., N)`.

### `M.modwtmra(w, wavelet='sym4', boundary='periodic')`
Multiresolution analysis. **Returns** shape `(J+1, ..., N)`: D1..DJ, then SJ.
Zero-phase; adds up exactly to the signal.

### `M.max_level(n)`
Largest allowed level for length `n`: `floor(log2(n))`.

### `M.align(w, wavelet, inverse=False)`
Circularly shift each row so coefficients line up with the signal
(waveslim's `phase.shift`). `inverse=True` undoes it. Not for forecasting
features.

### `M.phase_shifts(wavelet, level)`
The shifts `align` applies to each row (W1..WJ, VJ), in samples.

## Causal transform

### `M.modwt_causal(x, wavelet='la8', level=3)`
Past-only MODWT. **Returns** shape `(J+1, ..., N)`; entry `t` uses only
`x[..., :t+1]`; warm-up entries are `NaN`.

### `M.warmup_length(wavelet, level)`
Number of leading `NaN` rows of the causal transform, `L_J - 1`.

### `M.MODWTStream(wavelet='la8', level=3, n_channels=1)`
Live updater.
- `update(value)`: add one observation (a scalar, or `n_channels` values);
  **returns** shape `(J+1,)` or `(J+1, n_channels)`.
- `update_many(values)`: feed a block (time along axis 0); **returns** shape
  `(J+1, n)` or `(J+1, n_channels, n)`.
- `reset()`: forget all history. `n_seen`: observations so far.

## Statistics

All accept one series `(J+1, N)` or many `(J+1, ..., N)` (periodic boundary).
With many, every array field of the result gains the batch dimensions in
front. Each result has a `to_frame()` method (needs pandas).

### `M.wvar(w, wavelet='sym4', estimator='unbiased', ci_method='chi2eta3', conf=0.95, include_scaling=False)`
Wavelet variance by level.
- `estimator`: `'unbiased'` (drops boundary coefficients) or `'biased'`.
- `ci_method`: `'chi2eta3'`, `'chi2eta1'` or `'gaussian'`.
- `include_scaling`: add a row for VJ.
- **Returns** `WaveletVariance` with `level`, `scale`, `variance`, `lower`,
  `upper`, `n_coeffs`, `labels`, `estimator`, `ci_method`, `conf`.

### `M.wcorr(w1, w2, wavelet='sym4', conf=0.95, n=None)`
Wavelet covariance and correlation by level, Fisher-z intervals.
`n=len(x)` reproduces waveslim's `wave.correlation`.
**Returns** `WaveletCorrelation` with `level`, `scale`, `covariance`,
`correlation`, `lower`, `upper`, `n_coeffs`, `conf`.

### `M.wxcorr(w1, w2, wavelet='sym4', max_lag=20, conf=0.95)`
Cross-correlation at lags `-max_lag..max_lag`. A peak at lag k > 0 means
series 1 follows series 2 by k steps.
**Returns** `WaveletCrossCorrelation` with `lags`, `level`, `scale`,
`correlation` (level × lag), `lower`, `upper`, `n_coeffs`, `conf`.

### `M.wcorr_rolling(w1, w2, wavelet='sym4', window=64, conf=0.95)`
Trailing-window correlation over time.
**Returns** `WaveletRollingCorrelation` with `level`, `scale`, `window`,
`correlation` (level × time), `lower`, `upper`, `conf`.

### `M.boundary_count(wavelet, level, n)`
Number of boundary-affected level-j coefficients, `L_j - 1` (capped at `n`).

## Filters

### `M.modwt_filters(wavelet)`
**Returns** `(h, g)`: the level-1 MODWT wavelet and scaling filters.

### `M.equivalent_filters(wavelet, level)`
**Returns** `(H, G)`: lists of the level-1..J equivalent filters.

### `M.wavelet_filter_length(wavelet)`
Length `L` of the level-1 filter.

## `modwt.forecast` (needs scikit-learn)

### `MODWTFeatures(wavelet='la8', level=3, include_scaling=True, keep_input=False, warmup='nan')`
scikit-learn transformer producing causal coefficients for each input column.
Methods: `fit`, `transform`, `fit_transform`, `get_feature_names_out`, plus
the standard `get_params` / `set_params`. Attributes after fitting:
`n_features_in_`, `feature_names_in_` (DataFrame input), `n_warmup_`,
`history_`.

### `drop_warmup(X, *arrays, n)`
Drop the first `n` rows of `X` and of each extra array (e.g. `y`). Works with
arrays and pandas objects.

## `modwt.plot` (needs matplotlib)

| Function | Draws | Returns |
|---|---|---|
| `plot_modwt(w, t=None, x=None, wavelet=None, figsize=None, title=None)` | Coefficient panels; boundary shaded if `wavelet` given | `(fig, axes)` |
| `plot_mra(mra, x=None, t=None, figsize=None, title=None)` | MRA panels | `(fig, axes)` |
| `plot_wvar(res, ax=None, include_scaling=False, labels=None, title=...)` | Variance against scale, up to 3 series | `ax` |
| `plot_wxcorr(res, ax=None, title=...)` | Level × lag heatmap | `ax` |
| `plot_wcorr_rolling(res, t=None, levels=None, figsize=None, title=...)` | Rolling correlation panels | `(fig, axes)` |

## `modwt.torch` (needs PyTorch)

| Function | Notes |
|---|---|
| `modwt(x, wavelet='sym4', level=None, boundary='periodic')` | Tensor in, tensor out, same device and dtype |
| `imodwt(w, wavelet='sym4', boundary='periodic')` | |
| `modwtmra(w, wavelet='sym4', boundary='periodic')` | |
| `modwt_causal(x, wavelet='la8', level=3, fill_value=nan)` | Warm-up filled with `fill_value` |
| `MODWTLayer(wavelet='la8', level=3, causal=False, fill_value=0.0)` | `nn.Module`: `(..., N)` → `(..., J+1, N)` |

All are differentiable.
