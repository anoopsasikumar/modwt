# FAQ and troubleshooting

## Why are my results different from PyWavelets' `swt`?

`pywt.swt` is a related but different transform: its default scaling is not
the MODWT's, and it needs a length that is a multiple of 2^J. With
`norm=True, trim_approx=True` the energy per level agrees with modwt, and
`pywt.mra(..., transform='swt')` gives the same MRA. The coefficients sit at
different time offsets.

## Why are my results different from MATLAB's?

MATLAB's `sym4` and waveslim's `la8` are time-reversed versions of each other,
which changes the coefficients but not the MRA. Try the matching name
([Wavelets](wavelets.md)). modwt has not yet been compared with MATLAB output
directly; differences in the confidence interval of the scaling row are
possible.

## `ValueError: level ... too large`

The maximum level is `floor(log2(N))`. Use fewer levels or a longer series.

## `ValueError: Wavelet ... is not orthogonal`

Biorthogonal wavelets (`bior*`, `rbio*`) cannot be used with the MODWT. Choose
an orthogonal one such as `la8`, `d4`, `db4`, `sym4` or `coif2`.

## My wavelet variance is NaN at the coarsest levels

Every coefficient at that level is affected by the boundary, so the unbiased
estimator has nothing to use. Use fewer levels, a shorter wavelet (`d4`,
`haar`), a longer series, or `estimator='biased'`.

## My correlation interval is NaN but the correlation is not

The Fisher-z interval needs more than 3 effective samples, counted as
`M_j / 2^j` (or `window / 2^j` for rolling correlation). Coarse levels need
long series or long windows.

## Is the MRA safe for forecasting?

No. It is zero-phase, so each value uses the future. Use `modwt_causal`,
`MODWTStream` or `MODWTFeatures` ([Forecasting](forecasting.md)). The same
applies to `align`.

## My scikit-learn model fails with NaN values

The first `n_warmup_` rows of training features are `NaN` because there is
not enough history yet. Use a model that accepts NaN
(`HistGradientBoostingRegressor`), drop the rows with `drop_warmup`, or
create the transformer with `warmup='zero'`.

## The first rows of my test features are NaN

`transform` fills them from the training data's last rows only if `fit` saw
the data just before. If you set `history_ = None`, or the test data does not
follow the training data, the warm-up comes back.

## `ImportError: modwt.forecast needs scikit-learn` (or plot / torch)

Install the matching extra: `pip install "modwt[forecast]"`, `"modwt[plot]"`
or `"modwt[torch]"`.

## Does it work on a GPU?

Yes, through `modwt.torch`, tested on an NVIDIA Tesla T4. See
[PyTorch](pytorch.md), including how to run the GPU tests on Google Colab.

## How do I cite modwt?

Use the "Cite this repository" button on GitHub, which reads `CITATION.cff`.
Please also cite Percival & Walden (2000) for the methods.
