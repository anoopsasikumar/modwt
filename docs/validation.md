# Validation

modwt is meant for research, so its results are checked against independent
implementations. The test suite (`pytest`) runs about 270 tests; 10 more run
only on a CUDA GPU, and 8 comparisons with modwtpy run only when a copy of
modwtpy sits next to the project (`../ext/modwtpy`).

## Against the R package waveslim

waveslim 1.8.4 implements Percival & Walden's methods and is widely used.
Stored waveslim output in `tests/data/` is compared with modwt for odd and
even series lengths:

| What | Wavelets | Largest difference |
|---|---|---|
| Coefficients, periodic and reflection | haar, d4, d6, d8, d16, la8, la16, la20 | 1e-14 to 5e-9 |
| MRA | same | same order |
| Wavelet variance, eta3 and Gaussian intervals, scaling row | same | relative 1e-8 |
| Wavelet correlation and intervals | same | 1e-8 |
| Cross-correlation (`spin.correlation`) | haar, d4, d6, d8, la8 | 1e-11 |
| Time alignment (`phase.shift`) | d4, d8, la8, la16, fk8 | 7e-9 |
| Fejér-Korovkin coefficients | fk4..fk14 / fk22 | 5e-8 / 4e-5 |

The remaining differences come from how many digits each library stores for
its filter coefficients. The Fejér-Korovkin differences come from refining
waveslim's values to exact orthogonality ([Wavelets](wavelets.md)).

`tests/data/make_waveslim_reference.R` regenerates the reference data.

Two waveslim quirks met along the way:

- its Gaussian interval for the wavelet variance returns `NA` whenever
  boundary coefficients are masked, because its autocovariance helper sees the
  missing values. The reference data strips them first.
- its `phase.shift` duplicates a sample when a shift is zero (Haar at level
  1), so Haar is left out of the alignment comparison.

## Other checks

- **Definition:** coefficients equal a direct, step-by-step implementation of
  Percival & Walden's pyramid algorithm (their equation 177a).
- **Exactness:** perfect reconstruction, energy conservation and MRA
  additivity for many wavelets and lengths, odd lengths included.
- **PyWavelets:** where `pywt.swt` can run (lengths a multiple of 2^J), the
  energy per level agrees with `pywt.swt(norm=True)` and the MRA equals
  `pywt.mra`.
- **modwtpy:** this MATLAB-matching script uses time-reversed filters; energy
  per level and the MRA match it exactly.
- **Causality:** changing future values never changes past outputs of
  `modwt_causal`; `MODWTStream` matches it exactly.
- **Statistics:** intervals cover the true variance of white noise about 95%
  of the time; cross-correlation finds a known lead; rolling correlation
  tracks a known break; batched results equal one-at-a-time results.
- **PyTorch:** matches NumPy on CPU and on a Tesla T4 GPU and passes
  `torch.autograd.gradcheck`.

## Not yet checked

- Direct comparison with MATLAB output (`modwt`, `modwtvar`,
  `fejerkorovkin`).
- The confidence interval for the scaling row follows waveslim's formula;
  MATLAB's may differ.

If you can run MATLAB and want to help, see `CONTRIBUTING.md`.
