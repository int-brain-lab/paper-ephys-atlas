"""The interpolation accuracy figure: how good the channel-level interpolation is, related to the
channel interpolation figure.

(a) Every interpolation method, per feature group: its held-out R² on all test channels (the
    sparsely sampled channels are in f).
(b) The replicability ceiling and the model, per feature group, on the test channels with a training
    recording of another mouse within 50 µm, the only channels where the ceiling exists; both with
    their 95% intervals.
(c) Gaussian spatial smoothing at every kernel width, per feature group, against the model.
(d) The best spatial smoothers (one width, a width per feature, a combination of widths, an
    adaptive width, the test-set oracle) and ridge regression, each minus the model, all features.
(e, f) Replication on the five folds by session: each method minus the model on the release split,
    on the five folds pooled (every insertion predicted by the fold that held it out) and in each
    fold, on all test channels (e) and on the sparsely sampled ones (f).

Differences are paired (every method on the same test channels) and drawn as the method minus the
model, so a method worse than the model is negative; lines, 95% intervals over 10,000 resamples of
the test mice. Reads the outputs of scripts/interpolation_evaluation
(``_release.interpolation_evaluation_dir``); writes FIGURES_DIR/interpolation_accuracy.{pdf,png}.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

import _interpolation_scores as interpolation_scores
from _interpolation_scores import draw_difference, method_minus_model, paired
from _panel_labels import panel_label, place_panel_labels
from _release import figures_dir as FIGURES_DIR
from _release import interpolation_evaluation_dir as EVAL_DIR
from channel_interpolation import GROUP_COLORS

# --- user-editable settings ---------------------------------------------------------------------
SAVE_PATH = FIGURES_DIR / "interpolation_accuracy.pdf"
FIG_HEIGHT_IN = 7.7
# -------------------------------------------------------------------------------------------------

COLORS = {"lf": GROUP_COLORS["LF"], "ap": GROUP_COLORS["AP"], "waveform": GROUP_COLORS["Waveform"], "all": "#3a3a3a"}
GROUP_NAMES = {"all": "All features", "lf": "LFP", "ap": "AP band", "waveform": "Waveform"}
# Method colors of the line plots: never a feature-group color (one meaning per color).
SMOOTH_C, RIDGE_C = "#eb6834", "#b8860b"
MODEL = interpolation_scores.MODEL
MODEL_LABEL = f"{interpolation_scores.MODEL_NAME}, both"
CEILING_NAME = interpolation_scores.CEILING
# The x range of the differences in panels a, d and e (one scale, so that they compare).
DIFF_XLIM = (-0.3, 0.1)
DIFF_TICKS = [-0.3, -0.2, -0.1, 0, 0.1]
# Panel a: the R² axis, wide enough for the ceiling and its value; the ceiling row sits above the
# methods, CEILING_GAP rows apart.
R2_XMAX = 0.7
CEILING_C = "#555555"
CEILING_GAP = 0.35
SMOOTHERS = {
    "Gaussian KDE 200 µm": "200 µm",
    "Gaussian KDE 500 µm": "500 µm",
    "Smoothing: one width chosen on validation (300 µm)": "300 µm (val.)",
    "Smoothing: one width per feature, chosen on validation": "Width per feature (val.)",
    "Smoothing: multi-scale combination, fitted on validation": "Combined widths (val.)",
    "Smoothing: best width per feature on the test set (oracle)": "Width per feature (test oracle)",
    "Smoothing: adaptive width, chosen on validation": "Adaptive width (val.)",
    "Ridge regression": "Ridge regression",
}
# Panels d, e: every method that the five folds have.
FOLD_METHODS = [m for m in interpolation_scores.METHODS if m != MODEL]
SPLIT_STYLE = {  # split -> marker, face color, vertical offset in the method's row
    "release": ("o", None, 0.17),
    "five folds pooled": ("D", "white", -0.17),
}


def _tick_labels(ticks, digits):
    """Tick labels with a minus sign, not a hyphen, and a bare 0."""
    return [f"{t:.{digits}f}".replace("-", "−") if t else "0" for t in ticks]


def _diff_ticks(ax):
    ax.set_xticks(DIFF_TICKS)
    ax.set_xticklabels(_tick_labels(DIFF_TICKS, 1))


def _ceiling_row(row, g, ceiling, n_methods):
    """The top row of one feature group: the ceiling as an outlined bar and, inside it, the model's
    R² on the same channels (with its 95% interval). A gray line parts it from the methods, whose
    R² is on all test channels; the sparse column stays empty there."""
    ax_r2 = row[0]
    yc = n_methods + CEILING_GAP
    top, model = ceiling.loc[(CEILING_NAME, g), "r2"], ceiling.loc[(MODEL, g)]
    ax_r2.barh(yc, top, height=0.8, fill=False, edgecolor=CEILING_C, lw=0.7)
    ax_r2.barh(yc, model.r2, height=0.5, color=COLORS[g], lw=0)
    ax_r2.plot([model.lo, model.hi], [yc, yc], color="black", lw=0.7)
    ax_r2.text(0.008, yc, f"{model.r2:.2f}", va="center", ha="left", fontsize=5.5, color="white")
    # Right of the ceiling and of the model's interval, into the gap between the columns.
    ax_r2.text(max(top, model.hi) + 0.012, yc, f"ceiling {top:.2f}", va="center", ha="left", fontsize=5.5,
               color=CEILING_C, clip_on=False)
    labels = [t.get_text() for t in ax_r2.get_yticklabels()]
    for ax in row:
        ax.axhline(n_methods - 0.5 + CEILING_GAP / 2, color="#bdbdbd", lw=0.5)
        ax.set_yticks(list(ax.get_yticks()) + [yc])
        ax.set_ylim(-0.6, yc + 0.6)
    ax_r2.set_yticklabels(labels + ["Within 50 µm of another mouse"])


def panel_compare(axes):
    """Every method, one row of ``axes`` (one axis each) per feature group: its held-out R² on all
    test channels. The ceiling is panel b; the sparsely sampled channels are in panel f (their
    differences are printed here)."""
    every, sparse = interpolation_scores.draw_paired_grid(axes, COLORS, diff_xlim=DIFF_XLIM, r2_xmax=R2_XMAX)
    ceiling = interpolation_scores.bootstrap(interpolation_scores.CEILING_SET).set_index(["method", "group"])
    for row, g in zip(axes, interpolation_scores.GROUPS):
        row[0].set_title(interpolation_scores.GROUP_TITLES[g], loc="left", pad=2)
    for row in axes[:-1]:
        for ax in row:
            ax.tick_params(labelbottom=False)
    axes[-1][0].set_xlabel("Held-out $R^2$ (all test channels)")
    print("[interpolation_accuracy panel a] held-out R² on all test channels; method minus model on the "
          "sparsely sampled ones [95% interval over test mice]:")
    sp = sparse.set_index(["method", "group"])
    for (method, group), r in every.set_index(["method", "group"]).iterrows():
        if group == "all" or method == MODEL or method not in interpolation_scores.METHODS:
            continue
        d, lo, hi = method_minus_model(sp.loc[(method, group)])
        print(f"  {method}, {group}: R2 {r.r2:.3f} [{r.r2_lo:.3f}, {r.r2_hi:.3f}] | {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    n = int(pd.read_csv(EVAL_DIR / "heldout" / "ceiling.csv").query("radius_um == 50").channels.iloc[0])
    print(f"[interpolation_accuracy panel a] ceiling and model on the {n:,} test channels with another mouse "
          "within 50 µm:")
    for g in ("all",) + interpolation_scores.GROUPS:
        top, model = ceiling.loc[(CEILING_NAME, g), "r2"], ceiling.loc[(MODEL, g), "r2"]
        print(f"  {g}: ceiling {top:.3f}, model {model:.3f} ({model / top:.0%} of the ceiling)")


def panel_ceiling(ax):
    """Per feature group, the replicability ceiling (outlined) and the model (filled) on the test
    channels with a training channel of another mouse within 50 µm, the only channels where the
    ceiling exists; lines, 95% intervals of each (bootstrap.csv, over resamples of the test
    insertions)."""
    ceiling = interpolation_scores.bootstrap(interpolation_scores.CEILING_SET).set_index(["method", "group"])
    n = int(pd.read_csv(EVAL_DIR / "heldout" / "ceiling.csv").query("radius_um == 50").channels.iloc[0])
    groups = ("all",) + interpolation_scores.GROUPS
    y = np.arange(len(groups))[::-1].astype(float)
    for yi, g in zip(y, groups):
        top, model = ceiling.loc[(CEILING_NAME, g)], ceiling.loc[(MODEL, g)]
        yc, ym = yi + 0.21, yi - 0.21
        ax.barh(yc, top.r2, height=0.38, fill=False, edgecolor=CEILING_C, lw=0.7)
        ax.plot([top.lo, top.hi], [yc, yc], color=CEILING_C, lw=0.7)
        ax.text(top.hi + 0.012, yc, f"ceiling {top.r2:.2f}", va="center", ha="left", fontsize=5.2,
                color=CEILING_C)
        ax.barh(ym, model.r2, height=0.38, color=COLORS[g], lw=0)
        ax.plot([model.lo, model.hi], [ym, ym], color="black", lw=0.7)
        ax.text(model.hi + 0.012, ym, f"{model.r2:.2f} ({model.r2 / top.r2:.0%})", va="center",
                ha="left", fontsize=5.2, color="#222222")
    ax.set_yticks(y, [GROUP_NAMES[g] for g in groups])
    for tick, g in zip(ax.get_yticklabels(), groups):
        tick.set_color(COLORS[g])
    ax.set_ylim(-0.6, len(groups) - 0.4)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel(f"Held-out $R^2$ ({n:,} test channels within 50 µm of another mouse)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Ceiling (outline) and model (filled; % of the ceiling)", loc="left")


def panel_sweep(ax):
    s = pd.read_csv(EVAL_DIR / "heldout" / "smoothing.csv")
    model = paired(channels="all").query("method == @MODEL").set_index("group")["r2"]
    for g in ("all", "lf", "ap", "waveform"):
        ax.plot(s.sigma_um, s[f"{g}_test"], "-o", ms=2, lw=1.0, color=COLORS[g], label=GROUP_NAMES[g])
        ax.axhline(model[g], color=COLORS[g], ls="--", lw=0.7)
    best = int(s.loc[s.all_val.idxmax(), "sigma_um"])
    ax.axvline(best, color="#bdbdbd", lw=0.7, zorder=0)
    ax.set_xscale("log")
    ticks = [25, 50, 100, 200, 500, 1000, 2000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(-0.3, 0.5)
    ax.set_xlabel("Gaussian kernel width σ (µm); gray, the width chosen on validation")
    ax.set_ylabel(r"Held-out $R^2$")
    ax.set_title("Smoothing (solid) and the context-conditioned NN (dashed)", loc="left")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=5.5, handlelength=1.2, columnspacing=0.8)


def panel_best(ax):
    """Each of the best spatial smoothers and ridge regression minus the model, all features, all
    test channels; each method's own R² in its label."""
    t = paired(channels="all").query("group == 'all'").set_index("method")
    methods = sorted(SMOOTHERS, key=lambda m: -t.loc[m, "model_minus_method"])
    y = np.arange(len(methods))
    xlim = (-0.085, 0.01)
    for yi, m in zip(y, methods):
        draw_difference(ax, yi, t.loc[m], RIDGE_C if m == "Ridge regression" else SMOOTH_C, xlim)
    ax.axvline(0, color="#7a7a7a", lw=0.6, zorder=0)
    ax.set_xlim(*xlim)
    ticks = [-0.08, -0.06, -0.04, -0.02, 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels(_tick_labels(ticks, 2))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{SMOOTHERS[m]}, $R^2$ {t.loc[m, 'r2']:.3f}" for m in methods])
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_xlabel(rf"Method minus {MODEL_LABEL} ($R^2$ {t.loc[MODEL, 'r2']:.3f}), all features")
    ax.set_title("Best spatial smoothers", loc="left")


def panel_replication(ax, channels, title):
    """Each method minus the model, all features: release split, five folds pooled, and each fold
    (point values, small gray ticks on the pooled row)."""
    y = np.arange(len(FOLD_METHODS))[::-1]
    for split, (marker, face, dy) in SPLIT_STYLE.items():
        t = paired(split, channels).query("group == 'all'").set_index("method")
        for yi, m in zip(y, FOLD_METHODS):
            draw_difference(ax, yi + dy, t.loc[m], "#222222", DIFF_XLIM, marker=marker, face=face, ms=2.4,
                            fontsize=5)
    folds = [s for s in pd.read_csv(EVAL_DIR / "paired" / "paired.csv", usecols=["split"])["split"].unique()
             if s.startswith("fold")]
    for split in folds:
        t = paired(split, channels).query("group == 'all'").set_index("method")
        for yi, m in zip(y, FOLD_METHODS):
            d = -t.loc[m, "model_minus_method"]
            if d >= DIFF_XLIM[0]:
                ax.plot(d, yi + SPLIT_STYLE["five folds pooled"][2], marker="|", ms=4, mew=0.6, color="#a0a0a0",
                        zorder=2)
    ax.axvline(0, color="#7a7a7a", lw=0.6, zorder=0)
    ax.set_xlim(*DIFF_XLIM)
    _diff_ticks(ax)
    ax.set_yticks(y)
    ax.set_yticklabels([interpolation_scores.METHODS[m] for m in FOLD_METHODS])
    ax.set_ylim(-0.6, len(FOLD_METHODS) - 0.4)
    ax.set_xlabel(rf"Method minus {MODEL_LABEL} ($R^2$), all features")
    ax.set_title(title, loc="left")


def main():
    figure_style()
    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], FIG_HEIGHT_IN)
    outer = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.0], hspace=0.3)

    # a, every method; b, the ceiling, and c, d, the smoothers beside it.
    top = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.8, 1], wspace=0.75)
    gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=top[0, 0], hspace=0.34)
    a_axes = [[fig.add_subplot(gs[i, 0])] for i in range(3)]
    panel_compare(a_axes)
    panel_label([ax for row in a_axes for ax in row], "a")
    gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=top[0, 1], height_ratios=[0.75, 1, 1], hspace=0.75)
    ax_b, ax_c, ax_d = (fig.add_subplot(gs[i, 0]) for i in range(3))
    panel_ceiling(ax_b)
    panel_sweep(ax_c)
    panel_best(ax_d)
    panel_label(ax_b, "b")
    panel_label(ax_c, "c")
    panel_label(ax_d, "d")

    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.3)
    ax_e, ax_f = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    every = paired(channels="all").iloc[0]
    sparse = paired(channels="sparse").iloc[0]
    pooled, pooled_sparse = (paired("five folds pooled", c).iloc[0] for c in ("all", "sparse"))
    panel_replication(ax_e, "all", "All test channels")
    panel_replication(ax_f, "sparse", "Channels at sparsely sampled voxels")
    ax_f.tick_params(labelleft=False)
    panel_label(ax_e, "e")
    panel_label(ax_f, "f")

    fig.subplots_adjust(left=0.13, right=0.965, top=0.975, bottom=0.075)
    # The legend of e and f, under them.
    handles = [Line2D([], [], color="#222222", marker="o", ms=2.6, lw=0.8,
                      label=f"Release split ({every.insertions} test insertions, {every.mice} mice; "
                            f"sparse: {sparse.test_channels:,} channels)"),
               Line2D([], [], color="#222222", marker="D", ms=2.6, mfc="white", lw=0.8,
                      label=f"Five folds pooled ({pooled.insertions} insertions, {pooled.mice} mice; "
                            f"sparse: {pooled_sparse.test_channels:,} channels)"),
               Line2D([], [], color="#a0a0a0", marker="|", ms=4, mew=0.6, ls="none", label="Each fold")]
    box_e, box_f = ax_e.get_position(), ax_f.get_position()
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=5.5, handlelength=1.6,
               columnspacing=1.2, bbox_to_anchor=((box_e.x0 + box_f.x1) / 2, box_e.y0 - 0.05))
    place_panel_labels(fig)
    fig.savefig(SAVE_PATH, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(SAVE_PATH.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {SAVE_PATH}")


if __name__ == "__main__":
    main()
