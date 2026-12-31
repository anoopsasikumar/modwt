"""Plots for MODWT results (needs matplotlib: ``pip install modwt[plot]``).

Every function draws on a given ``ax``/``fig`` or makes a new figure, and
returns what it drew on, so you can keep styling it with matplotlib.
"""
from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
except ImportError as e:  # pragma: no cover
    raise ImportError("modwt.plot needs matplotlib: pip install matplotlib") from e

from ._stats import boundary_count

__all__ = ["plot_modwt", "plot_mra", "plot_wvar", "plot_wxcorr", "plot_wcorr_rolling"]

# Palette: categorical slots (fixed order), text inks, recessive grid,
# blue <-> gray <-> red diverging map for correlations.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BOUNDARY = "#f2f2f2"
DIVERGING = LinearSegmentedColormap.from_list("modwt_div", ["#257de0", "#efefef", "#ec4647"])


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def _stacked(rows, labels, t, signal, signal_label, title, shade=None, figsize=None):
    n_panels = len(rows) + (signal is not None)
    fig, axes = plt.subplots(n_panels, 1, sharex=True, squeeze=False,
                             figsize=figsize or (9, 1.1 * n_panels + 0.6))
    axes = axes[:, 0]
    t = np.arange(rows.shape[-1]) if t is None else np.asarray(t)
    k = 0
    if signal is not None:
        axes[0].plot(t, signal, color=TEXT, linewidth=1.2)
        axes[0].set_ylabel(signal_label, rotation=0, ha="right", va="center", fontsize=9)
        k = 1
    for i, (row, lab) in enumerate(zip(rows, labels)):
        ax = axes[k + i]
        if shade is not None and shade[i] > 0:
            ax.axvspan(t[0], t[min(shade[i], len(t) - 1)], color=BOUNDARY, linewidth=0)
        ax.plot(t, row, color=SERIES[0], linewidth=1.2)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=9)
    for ax in axes:
        _style(ax, grid_axis=None)
        ax.yaxis.label.set_color(TEXT)
        ax.locator_params(axis="y", nbins=3)
    if title:
        axes[0].set_title(title, loc="left", fontsize=11)
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.4)
    return fig, axes


def plot_modwt(w, t=None, x=None, wavelet=None, figsize=None, title=None):
    """Stacked panels of W1..WJ and VJ (signal on top if ``x`` is given).

    With ``wavelet``, the boundary-affected start of each row is shaded.
    """
    w = np.asarray(w, dtype=float)
    if w.ndim != 2:
        raise ValueError("plot_modwt takes one series: w of shape (J+1, N)")
    J, n = w.shape[0] - 1, w.shape[1]
    labels = [f"W{j}" for j in range(1, J + 1)] + [f"V{J}"]
    shade = None
    if wavelet is not None:
        shade = [boundary_count(wavelet, min(r + 1, J), n) for r in range(J + 1)]
    return _stacked(w, labels, t, x, "x", title, shade, figsize)


def plot_mra(mra, x=None, t=None, figsize=None, title=None):
    """Stacked panels of the MRA details D1..DJ and smooth SJ."""
    mra = np.asarray(mra, dtype=float)
    if mra.ndim != 2:
        raise ValueError("plot_mra takes one series: mra of shape (J+1, N)")
    J = mra.shape[0] - 1
    labels = [f"D{j}" for j in range(1, J + 1)] + [f"S{J}"]
    return _stacked(mra, labels, t, x, "x", title, None, figsize)


def plot_wvar(res, ax=None, include_scaling=False, labels=None, title="Wavelet variance"):
    """Wavelet variance against scale (log-log) with confidence intervals.

    ``res`` is a :func:`modwt.wvar` result for one series or up to three
    series (batched). The scaling row is left out by default because it is
    usually much larger (as in MATLAB's plot).
    """
    var = np.atleast_2d(res.variance)
    lo, hi = np.atleast_2d(res.lower), np.atleast_2d(res.upper)
    if var.ndim > 2:
        var, lo, hi = (a.reshape(-1, a.shape[-1]) for a in (var, lo, hi))
    if len(var) > len(SERIES):
        raise ValueError("plot_wvar draws at most 3 series; plot subsets or facet")
    keep = np.ones(var.shape[-1], bool)
    if not include_scaling and len(res.labels) and res.labels[-1].startswith("V"):
        keep[-1] = False
    scale = np.asarray(res.scale)[keep]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    offsets = np.linspace(-0.04, 0.04, len(var)) if len(var) > 1 else [0.0]
    for i, (v, l, h) in enumerate(zip(var, lo, hi)):
        c = SERIES[i]
        xs = scale * 2 ** offsets[i]
        ax.vlines(xs, l[keep], h[keep], color=c, linewidth=1.6, alpha=0.55)
        ax.plot(xs, v[keep], color=c, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.2,
                label=None if labels is None else labels[i])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(scale)
    ax.set_xticklabels([f"{int(s)}" for s in scale])
    ax.set_xlabel("scale (samples)")
    ax.set_ylabel("wavelet variance")
    if labels is not None and len(var) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    ax.set_title(f"{title}  ({int(res.conf * 100)}% intervals)", loc="left", fontsize=11)
    _style(ax)
    ax.minorticks_off()
    return ax


def plot_wxcorr(res, ax=None, title="Wavelet cross-correlation"):
    """Heatmap of cross-correlation by level (rows) and lag (columns).

    A dot marks the strongest absolute correlation at each level.
    """
    cor = np.asarray(res.correlation)
    if cor.ndim != 2:
        raise ValueError("plot_wxcorr takes one pair of series")
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.5 * cor.shape[0] + 1.6))
    lags = res.lags
    step = lags[1] - lags[0] if len(lags) > 1 else 1
    extent = [lags[0] - step / 2, lags[-1] + step / 2, cor.shape[0] + 0.5, 0.5]
    im = ax.imshow(np.ma.masked_invalid(cor), aspect="auto", cmap=DIVERGING,
                   vmin=-1, vmax=1, extent=extent, interpolation="nearest")
    for j, row in enumerate(cor):
        if np.isfinite(row).any():
            k = np.nanargmax(np.abs(row))
            ax.plot(lags[k], j + 1, "o", color=TEXT, markersize=4)
    ax.set_yticks(range(1, cor.shape[0] + 1))
    ax.set_yticklabels([f"W{j}" for j in res.level])
    ax.set_xlabel("lag (positive: series 1 follows series 2)")
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    cb.set_label("correlation", color=TEXT_2, fontsize=8)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax, grid_axis=None)
    return ax


def plot_wcorr_rolling(res, t=None, levels=None, figsize=None,
                       title="Rolling wavelet correlation"):
    """Small multiples: rolling correlation over time, one panel per level,
    with the confidence band shaded."""
    cor = np.asarray(res.correlation)
    if cor.ndim != 2:
        raise ValueError("plot_wcorr_rolling takes one pair of series")
    levels = list(res.level) if levels is None else list(levels)
    t = np.arange(cor.shape[1]) if t is None else np.asarray(t)
    fig, axes = plt.subplots(len(levels), 1, sharex=True, sharey=True, squeeze=False,
                             figsize=figsize or (9, 1.3 * len(levels) + 0.7))
    axes = axes[:, 0]
    for ax, j in zip(axes, levels):
        r = cor[j - 1]
        ax.fill_between(t, res.lower[j - 1], res.upper[j - 1], color=SERIES[0],
                        alpha=0.18, linewidth=0)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.plot(t, r, color=SERIES[0], linewidth=1.6)
        ax.set_ylim(-1.05, 1.05)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel(f"W{j}", rotation=0, ha="right", va="center", fontsize=9)
        _style(ax)
        ax.yaxis.label.set_color(TEXT)
    axes[0].set_title(f"{title}  (window {res.window}, {int(res.conf * 100)}% band)",
                      loc="left", fontsize=11)
    fig.tight_layout(h_pad=1.2)
    return fig, axes
