# Wavelets

The MODWT needs an **orthogonal** wavelet. modwt accepts three families of
names.

## Percival & Walden names (match waveslim exactly)

| Name | Family | Filter length |
|---|---|---|
| `haar` | Haar | 2 |
| `d4`, `d6`, ..., `d20` | Daubechies extremal phase | the number in the name |
| `la8`, `la10`, ..., `la40` | Least asymmetric | the number in the name |

These names give exactly the coefficients of the R package waveslim and of
Percival & Walden's book. Use them when you need to reproduce published
results.

## Fejér-Korovkin filters

| Name | Filter length |
|---|---|
| `fk4`, `fk6`, `fk8`, `fk14`, `fk22` | the number in the name |

Fejér-Korovkin filters (Nielsen 2001) separate frequencies especially
sharply. Their coefficients come from waveslim (see `NOTICE.md`), refined to
exact orthogonality, so reconstruction is exact to about 1e-15. `fk18`, which
MATLAB offers, is not available because waveslim does not include it.

## PyWavelets names

Any orthogonal wavelet in PyWavelets works: `db1`..`db38`, `sym2`..`sym20`,
`coif1`..`coif17` and so on. List them with:

```python
import pywt
orthogonal = [n for n in pywt.wavelist(kind="discrete") if pywt.Wavelet(n).orthogonal]
print(len(orthogonal), orthogonal[:6])
```

Biorthogonal wavelets (`bior*`, `rbio*`) are rejected because the MODWT
requires orthogonality.

You can also pass a `pywt.Wavelet` object, including a custom one, as long as
it is orthogonal.

## How the names relate

- `dN` and `db{N/2}` are the **same filter**: `d8` is `db4`.
- `laN` and `sym{N/2}` are **time-reversed copies**: `la8` is `sym4` reversed.
  They give the same MRA and the same energy per level, but different
  coefficients, so unbiased variance and correlation estimates differ
  slightly. Use `laN` to match waveslim and Percival & Walden; use `symN` to
  match PyWavelets.

```python
import numpy as np
import modwt as M

x = np.random.default_rng(0).standard_normal(256)
same_filter = np.allclose(M.modwt(x, "d8", 3), M.modwt(x, "db4", 3))
same_mra = np.allclose(M.modwtmra(M.modwt(x, "la8", 3), "la8"),
                       M.modwtmra(M.modwt(x, "sym4", 3), "sym4"))
print(same_filter, same_mra)        # True True
```

## Choosing a wavelet

| Goal | Good choice | Why |
|---|---|---|
| General time-series analysis | `la8` | Smooth, nearly symmetric, the standard in the literature |
| Short warm-up for forecasting | `haar` or `d4` | Shortest filters, fewest boundary-affected samples |
| Sharp separation between scales | `la16`, `fk14`, `fk22` | Longer filters leak less between levels |
| Match MATLAB defaults | `sym4` | MATLAB's `modwt` default |
| Match waveslim / the book | `la8`, `d4`, `haar`, ... | Identical coefficients |

Longer filters separate scales better but have more boundary-affected
coefficients: `M.boundary_count(wavelet, j, N)` tells you how many at each
level, and `M.wavelet_filter_length(wavelet)` gives the filter length.

## Inspecting filters

```python
h, g = M.modwt_filters("la8")         # MODWT wavelet and scaling filters
print(len(h), round(g.sum(), 10), abs(round(h.sum(), 10)))   # 8 1.0 0.0

H, G = M.equivalent_filters("la8", 3) # level-j equivalent filters
print([len(f) for f in H])            # [8, 22, 50]
```

The MODWT filters are the DWT filters divided by √2, the convention of
Percival & Walden.
