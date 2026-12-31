# Forecasting without look-ahead bias

Wavelet features can help forecasting models, but they are easy to compute in
a way that quietly uses the future. This page explains the trap and the tools
that avoid it.

## The trap

A common recipe is: decompose the whole series with the MRA, split it into
training and test periods, then train a model on the components. The MRA is
zero-phase, so each component at time *t* is built partly from values after
*t*. The model sees the future and looks far better than it can ever be in
real use.

`examples/leakage_demo.py` shows how large the effect is. It forecasts the
next value of pure white noise, which cannot be predicted (the honest answer
is an R² of about 0):

| Features | Out-of-sample R² |
|---|---|
| MRA of the whole series | **+0.50** (fake) |
| Raw periodic MODWT coefficients, first boundary rows dropped | -0.004 |
| `modwt_causal` | -0.004 |

Raw MODWT coefficients only look backwards. The periodic transform breaks
that only in its first rows, where it wraps around to the end of the series.
The tools below remove that wrap and handle the bookkeeping for you.

Never use these as forecasting features: `modwtmra`, `align`, or anything
computed on the full series with `boundary='reflection'` near its end.

## The causal transform

```python
import numpy as np
import modwt as M

rng = np.random.default_rng(0)
x = np.cumsum(rng.standard_normal(500))

c = M.modwt_causal(x, "la8", level=3)
print(c.shape)                           # (4, 500): W1, W2, W3, V3
print(M.warmup_length("la8", 3))         # 49 leading rows are NaN
```

- Entry `t` of every row depends only on `x[:t+1]`.
- Where there is not yet enough history, the value is `NaN` (the "warm-up").
- Wherever both are defined, the values equal the ordinary `modwt` coefficients.

## Live data: one point at a time

`MODWTStream` updates the coefficients as each new observation arrives, giving
exactly the same numbers as `modwt_causal` on the data seen so far.

```python
stream = M.MODWTStream("la8", level=3)
for value in x[:60]:
    coeffs = stream.update(value)        # W1, W2, W3, V3 at this time
print(coeffs.round(3), stream.n_seen)
```

For several parallel series, create it with `n_channels=k` and pass `k`
values per update. `update_many(values)` feeds a whole block, and `reset()`
forgets the history.

## scikit-learn: `MODWTFeatures`

`MODWTFeatures` (needs scikit-learn) turns each input column into causal
coefficients, inside a normal scikit-learn pipeline.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from modwt.forecast import MODWTFeatures

X = x[:-1, None]                          # today's value...
y = x[1:]                                 # ...predicts tomorrow's
split = 400

model = make_pipeline(
    MODWTFeatures("d4", level=3),
    HistGradientBoostingRegressor(),      # accepts the NaN warm-up rows
)
model.fit(X[:split], y[:split])
pred = model.predict(X[split:])
print(pred[:3].round(2))
```

How it avoids leakage:

- `fit_transform` on training data computes past-only features.
- `transform` on later data starts from the **end of the training data**, so
  the first test rows are complete rather than `NaN`, and still use only the
  past. This is what `TimeSeriesSplit` and live forecasting need.

`transform` therefore assumes its input comes straight after the data passed
to `fit`. To transform unrelated data, set `history_ = None` first.

### Options

| Argument | Default | Meaning |
|---|---|---|
| `wavelet` | `'la8'` | Short filters (`'haar'`, `'d4'`) give the shortest warm-up. |
| `level` | `3` | Number of levels. |
| `include_scaling` | `True` | Add VJ. |
| `keep_input` | `False` | Pass the original columns through as well. |
| `warmup` | `'nan'` | `'zero'` fills the warm-up rows with zeros instead. |

DataFrames go in and come out with names such as `price_W1`;
`get_feature_names_out()` lists them.

### Models that reject NaN

Drop the warm-up rows from the training data before fitting:

```python
from sklearn.linear_model import Ridge
from modwt.forecast import drop_warmup

f = MODWTFeatures("d4", level=3)
F_train = f.fit_transform(X[:split])
F_train, y_train = drop_warmup(F_train, y[:split], n=f.n_warmup_)
ridge = Ridge().fit(F_train, y_train)
print(ridge.predict(f.transform(X[split:]))[:3].round(2))
```

### Cross-validation

```python
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

for train, test in TimeSeriesSplit(n_splits=3).split(X):
    fold = clone(model).fit(X[train], y[train])
    print(len(test), np.isfinite(fold.predict(X[test])).all())
```

## Statistics that stay causal

`wcorr_rolling` applied to `modwt_causal` coefficients uses only the past at
every time, so a rolling wavelet correlation can itself be a forecasting
feature.
