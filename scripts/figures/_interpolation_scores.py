"""Held-out scores of the interpolation methods, as the interpolation accuracy figure draws them.

Reads, from scripts/interpolation_evaluation:

- ``paired/paired.csv`` (paired.py): every method's R² and the full model minus each method, on the
  same test channels, with 95% intervals over 10,000 resamples of the test mice; on all test
  channels, on the sparsely sampled ones and in each density bin; on the release split, the five
  folds pooled and each fold. The figures draw the opposite sign, each method minus the full model
  (``method_minus_model``), so that a method worse than the model is negative.
- ``heldout/bootstrap.csv`` (heldout.py): the same on the test channels that have a recording of
  another mouse within 50 µm, with the replicability ceiling (``unit`` "insertion, partner within
  50 µm").
"""
import numpy as np
import pandas as pd
from _release import interpolation_evaluation_dir

GROUPS = ("lf", "ap", "waveform")
GROUP_TITLES = {"lf": "LFP features (26)", "ap": "AP-band features (4)", "waveform": "Waveform features (13)"}
MODEL = "Interpolation: molecular + cellular"
# The channel-level model in the figure labels; the text calls it the context-conditioned neural
# network.
MODEL_NAME = "Context-conditioned NN"
CEILING = "Ceiling (other mice, same place)"
# Every method of the comparison, top to bottom, and its label.
METHODS = {
    "Region mean baseline": "Cosmos regions",
    "Region mean baseline (Beryl)": "Beryl regions",
    "Gaussian KDE 200 µm": "Smoothing, 200 µm",
    "Gaussian KDE 500 µm": "Smoothing, 500 µm",
    "Smoothing: one width chosen on validation (300 µm)": "Smoothing, 300 µm (val.)",
    "Smoothing: adaptive width, chosen on validation": "Smoothing, adaptive width",
    "Ridge regression": "Ridge regression",
    "Interpolation: cellular only": f"{MODEL_NAME}, cellular",
    "Interpolation: molecular only": f"{MODEL_NAME}, molecular",
    MODEL: f"{MODEL_NAME}, both",
}
TEST = "insertion"
CEILING_SET = "insertion, partner within 50 µm"
# paired.csv: the feature groups, and the sparsely sampled test channels (paired.SPARSE_MAX).
PAIRED_GROUPS = ("all",) + GROUPS
PAIRED_GROUP_TITLES = {"all": "All features (43)", **GROUP_TITLES}
SPARSE_MAX = 2


def bootstrap(unit=TEST) -> pd.DataFrame:
    """Rows of ``bootstrap.csv`` for one set of test channels: method, group, r2, lo, hi, ..."""
    b = pd.read_csv(interpolation_evaluation_dir / "heldout" / "bootstrap.csv")
    return b[b["unit"] == unit]


def draw_group_bars(axes, scores, colors, *, methods=None, intervals=True, xmax=0.72, fontsize=5.5):
    """One panel per feature group (``axes``, in GROUPS order): a horizontal bar per method, the
    full model saturated, the others lighter; lines, the 95% interval; dashed, the ceiling when
    ``scores`` holds it. ``colors``: group -> color."""
    methods = [m for m in (methods or METHODS) if m in set(scores["method"])]
    y = list(range(len(methods)))[::-1]
    for ax, g in zip(axes, GROUPS):
        d = scores[scores["group"] == g].set_index("method")
        for yi, m in zip(y, methods):
            r = d.loc[m]
            ax.barh(yi, r.r2, height=0.7, color=colors[g], alpha=1.0 if m == MODEL else 0.45, lw=0)
            if intervals:
                ax.plot([r.lo, r.hi], [yi, yi], color="black", lw=0.7)
            # The value inside the bar, at its start: clear of the interval and of the ceiling line.
            ax.text(0.008, yi, f"{r.r2:.2f}", va="center", ha="left", fontsize=fontsize,
                    color="white" if m == MODEL else "#222222")
        if CEILING in d.index:
            top = d.loc[CEILING, "r2"]
            ax.axvline(top, color="#555555", ls="--", lw=0.8)
            ax.text(top + 0.01, len(methods) - 0.55, f"ceiling {top:.2f}", ha="left", va="bottom",
                    fontsize=fontsize, color="#555555")
        ax.set_yticks(y)
        ax.set_yticklabels([METHODS[m] for m in methods])
        ax.set_ylim(-0.6, len(methods) - 0.1)
        ax.set_xlim(0, xmax)
        ax.set_title(GROUP_TITLES[g], loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    return methods


def paired(split="release", channels=None) -> pd.DataFrame:
    """Rows of ``paired.csv`` for one split ("release", "five folds pooled", "fold 0", ...) and,
    optionally, one channel subset ("all", "sparse", a density bin such as "3-4")."""
    p = pd.read_csv(interpolation_evaluation_dir / "paired" / "paired.csv")
    p = p[p["split"] == split]
    return p if channels is None else p[p["channels"] == channels]


def _row(table, method, group):
    return table[(table["method"] == method) & (table["group"] == group)].iloc[0]


def signed(value, digits=3):
    """``+0.011`` / ``−0.004`` with a minus sign, not a hyphen."""
    return f"{value:+.{digits}f}".replace("-", "−")


def method_minus_model(r):
    """A row's paired difference as the figures draw it, each method minus the full model:
    (difference, interval low, interval high)."""
    return -r.model_minus_method, -r.diff_hi, -r.diff_lo


def draw_difference(ax, yi, r, color, xlim, *, fontsize=5.5, values=True, ms=2.6, lw=0.8, marker="o",
                    face=None):
    """One paired difference at height ``yi``, the method minus the full model: the point, its 95%
    interval and, optionally, the value in a column just right of the axes (as in a forest plot).
    An interval or a point beyond an edge is cut there and ends in an arrowhead. ``face``: marker
    face color (default ``color``)."""
    d, lo, hi = method_minus_model(r)
    if np.isfinite(lo):
        ax.plot([max(lo, xlim[0]), min(hi, xlim[1])], [yi, yi], color=color, lw=lw, solid_capstyle="butt")
    for edge, beyond, arrow in ((xlim[0], d < xlim[0], "<"), (xlim[1], d > xlim[1], ">")):
        if beyond:
            ax.plot(edge, yi, marker=arrow, ms=ms + 0.6, color=color, mec="none", clip_on=False, zorder=3)
    if xlim[0] <= d <= xlim[1]:
        ax.plot(d, yi, marker=marker, ms=ms, color=face or color, mec=color if face else "white",
                mew=0.6 if face else 0.3, zorder=3)
        for edge, beyond, arrow in ((xlim[0], np.isfinite(lo) and lo < xlim[0], "<"),
                                    (xlim[1], np.isfinite(hi) and hi > xlim[1], ">")):
            if beyond:
                ax.plot(edge, yi, marker=arrow, ms=ms - 0.4, color=color, mec="none", clip_on=False, zorder=3)
    if values:
        ax.text(1.015, yi, signed(d), transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=fontsize, color="#222222", clip_on=False)


def draw_paired_grid(axes, colors, *, methods=None, groups=GROUPS, r2_xmax=0.6, diff_xlim=(-0.3, 0.1),
                     sparse_channels="sparse", fontsize=5.5, values=False):
    """One row of ``axes`` per feature group, with one or two columns that share the methods: (1)
    each method's held-out R² on all test channels, (2) if the row has a second axis, each method
    minus the full model on the sparsely sampled test channels. Lines, 95% intervals over resamples
    of the test mice; with ``values``, the value of each difference to its right. ``colors``: group ->
    color. Returns the scores on all and on the sparsely sampled test channels."""
    methods = list(methods or METHODS)
    every, sparse = paired(channels="all"), paired(channels=sparse_channels)
    y = np.arange(len(methods))[::-1]
    for row, g in zip(axes, groups):
        ax_r2, ax_sparse = row[0], (row[1] if len(row) > 1 else None)
        for yi, m in zip(y, methods):
            r = _row(every, m, g)
            ax_r2.barh(yi, r.r2, height=0.7, color=colors[g], alpha=1.0 if m == MODEL else 0.45, lw=0)
            ax_r2.plot([r.r2_lo, r.r2_hi], [yi, yi], color="black", lw=0.7)
            ax_r2.text(0.008, yi, f"{r.r2:.2f}", va="center", ha="left", fontsize=fontsize,
                       color="white" if m == MODEL else "#222222")
            if m != MODEL and ax_sparse is not None:
                draw_difference(ax_sparse, yi, _row(sparse, m, g), colors[g], diff_xlim, fontsize=fontsize,
                                values=values)
        if ax_sparse is not None:
            ax_sparse.axvline(0, color="#7a7a7a", lw=0.6, zorder=0)
            ax_sparse.set_xlim(*diff_xlim)
            ax_sparse.tick_params(labelleft=False)
        ax_r2.set_xlim(0, r2_xmax)
        for ax in row:
            ax.set_yticks(y)
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.spines[["top", "right"]].set_visible(False)
        ax_r2.set_yticklabels([METHODS[m] for m in methods])
    return every, sparse
