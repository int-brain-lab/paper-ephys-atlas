"""Held-out scores of the interpolation methods, drawn as panel d of the channel interpolation figure
and panel a of the interpolation accuracy figure draw them.

Reads ``heldout/bootstrap.csv`` of scripts/interpolation_evaluation: the R2 of every method on the
test insertions of the release, per feature group, with 95% intervals over 10,000 resamples of the
test insertions (``unit`` "insertion"), and the same on the test channels that have a recording of
another mouse within 50 µm, with the replicability ceiling (``unit`` "insertion, partner within
50 µm").
"""
import pandas as pd

from _release import interpolation_evaluation_dir

GROUPS = ("lf", "ap", "waveform")
GROUP_TITLES = {"lf": "LFP features (26)", "ap": "AP-band features (4)", "waveform": "Waveform features (13)"}
MODEL = "Interpolation: molecular + cellular"
CEILING = "Ceiling (other mice, same place)"
# The methods of the channel interpolation figure's panel d, top to bottom, and their labels.
METHODS = {
    "Region mean baseline": "Cosmos regions",
    "Gaussian KDE 200 µm": "Smoothing, 200 µm",
    "Gaussian KDE 500 µm": "Smoothing, 500 µm",
    "Smoothing: one width chosen on validation (300 µm)": "Smoothing, 300 µm (val.)",
    "Smoothing: adaptive width, chosen on validation": "Smoothing, adaptive width",
    "Ridge regression": "Ridge regression",
    "Interpolation: cellular only": "Model, cellular",
    "Interpolation: molecular only": "Model, molecular",
    MODEL: "Model, both",
}
TEST = "insertion"
CEILING_SET = "insertion, partner within 50 µm"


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
