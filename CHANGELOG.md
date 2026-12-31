# Changelog

## 0.3.0

- Time alignment: `align`, `phase_shifts` (matches waveslim's `phase.shift`).
- Fejér-Korovkin filters `fk4`, `fk6`, `fk8`, `fk14`, `fk22`.
- All statistics accept many series at once; `to_frame()` gives long format.
- `modwt.plot`: coefficients, MRA, variance, cross-correlation, rolling correlation.
- `modwt.torch`: differentiable PyTorch backend and `MODWTLayer`; tested on a Tesla T4 GPU.
- User manual in `docs/`.

## 0.2.0

- Causal transform `modwt_causal`, live updater `MODWTStream`, `warmup_length`.
- `modwt.forecast.MODWTFeatures` scikit-learn transformer and `drop_warmup`.
- Scaling-row variance (`include_scaling`), cross-correlation `wxcorr`,
  rolling correlation `wcorr_rolling`.

## 0.1.0

- `modwt`, `imodwt`, `modwtmra` for any length, periodic and reflection boundaries.
- Percival & Walden filter names (`haar`, `dN`, `laN`).
- Wavelet variance and correlation with confidence intervals.
- Validated against R's waveslim.
