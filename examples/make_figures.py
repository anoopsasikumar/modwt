"""Regenerate the README figures: python examples/make_figures.py"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

import modwt as M  # noqa: E402
from modwt import plot as P  # noqa: E402

out = pathlib.Path(__file__).resolve().parents[1] / "docs" / "images"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
n = 1024
t = np.arange(n)
x = np.sin(2 * np.pi * t / 64) + 0.5 * np.sin(2 * np.pi * t / 8) + 0.3 * rng.standard_normal(n) + np.linspace(0, 2, n)
w = M.modwt(x, "la8", 5)

fig, _ = P.plot_modwt(w, x=x, wavelet="la8", title="MODWT coefficients (boundary shaded)")
fig.savefig(out / "modwt.png", dpi=110)
fig, _ = P.plot_mra(M.modwtmra(w, "la8"), x=x, title="Multiresolution analysis")
fig.savefig(out / "mra.png", dpi=110)

X = np.stack([x, np.cumsum(rng.standard_normal(n)), rng.standard_normal(n)])
ax = P.plot_wvar(M.wvar(M.modwt(X, "la8", 6), "la8"), labels=["signal", "random walk", "white noise"])
ax.figure.tight_layout()
ax.figure.savefig(out / "wvar.png", dpi=110)

y = np.roll(x, 5) + 0.5 * rng.standard_normal(n)
ax = P.plot_wxcorr(M.wxcorr(M.modwt(y, "la8", 5), M.modwt(x, "la8", 5), "la8", max_lag=20))
ax.figure.tight_layout()
ax.figure.savefig(out / "wxcorr.png", dpi=110)

z = np.where(t < 512, x, rng.standard_normal(n)) + 0.3 * rng.standard_normal(n)
fig, _ = P.plot_wcorr_rolling(M.wcorr_rolling(M.modwt(x, "la8", 4), M.modwt(z, "la8", 4), "la8", window=160))
fig.savefig(out / "rolling.png", dpi=110)
print("figures written to", out)
