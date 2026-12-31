# Contributing

Thanks for helping. Bug reports, fixes, examples and validation all help.

## Set up

```bash
git clone https://github.com/anoopsasikumar/modwt
cd modwt
pip install -e ".[test]"
pytest
```

PyTorch tests run when PyTorch is installed; GPU tests run on a CUDA machine.

## Guidelines

- Add a test for every fix or feature. Numerical results should be checked
  against an independent reference where one exists (waveslim, a direct
  implementation, a known closed form).
- Keep the NumPy and PyTorch backends in agreement; `tests/test_torch.py`
  compares them.
- Update the manual in `docs/` and `CHANGELOG.md` when behaviour changes.
  Preview the manual with `pip install "mkdocs<2" "mkdocs-material<10"` and
  `mkdocs serve` (MkDocs 2.0 breaks the theme, so stay below it).
- Never use zero-phase results (the MRA, `align`) inside the forecasting tools.

## Wanted: MATLAB comparison

modwt has not been checked against MATLAB directly. If you have MATLAB, run
`modwt`, `modwtmra`, `modwtvar` and `fejerkorovkin` on the series stored in
`tests/data/waveslim_reference.npz` (arrays `x100`, `x127`) and open an issue
or pull request with the output.

## Reference data

`tests/data/make_waveslim_reference.R` regenerates the waveslim reference
values (R with waveslim installed).
