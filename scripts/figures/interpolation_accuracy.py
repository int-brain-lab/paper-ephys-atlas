"""The interpolation accuracy figure: how good the channel-level interpolation is, related to the
channel interpolation figure.

(a) Replicability ceiling: every method and the ceiling on the test channels with a training
    recording of another mouse within 50 µm, per feature group.
(b) Gaussian spatial smoothing at every kernel width, per feature group, against the model.
(c) The best spatial smoothers (one width, a width per feature, a combination of widths, an
    adaptive width, the test-set oracle), ridge regression and the model, all features.
(d, e) Sampling density, controlled: on the test channels with at least 16 (d) or 64 (e) training
    insertions within 500 µm, all but k of them removed.
(f) Sampling density as sampled: all test channels grouped by their nearby training insertions.
(g, h) Five-fold cross-validation by session: R² of each method in each fold, and the full model
    minus each method.

Reads the outputs of scripts/interpolation_evaluation (``_release.interpolation_evaluation_dir``);
writes FIGURES_DIR/interpolation_accuracy.{pdf,png}.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig
from matplotlib.gridspec import GridSpecFromSubplotSpec

import _interpolation_scores as interpolation_scores
from _panel_labels import panel_label, place_panel_labels
from _release import figures_dir as FIGURES_DIR
from _release import interpolation_evaluation_dir as EVAL_DIR
from channel_interpolation import GROUP_COLORS

# --- user-editable settings ---------------------------------------------------------------------
SAVE_PATH = FIGURES_DIR / "interpolation_accuracy.pdf"
FIG_HEIGHT_IN = 9.6
# -------------------------------------------------------------------------------------------------

COLORS = {"lf": GROUP_COLORS["LF"], "ap": GROUP_COLORS["AP"], "waveform": GROUP_COLORS["Waveform"], "all": "#3a3a3a"}
GROUP_NAMES = {"all": "All features", "lf": "LFP", "ap": "AP band", "waveform": "Waveform"}
# Method colors of the line plots: never a feature-group color (one meaning per color).
MODEL_C, SMOOTH_C, REGION_C, RIDGE_C = "#111111", "#eb6834", "#9a9a9a", "#b8860b"
MODEL = interpolation_scores.MODEL
SMOOTHERS = {
    "Gaussian KDE 200 µm": "200 µm",
    "Gaussian KDE 500 µm": "500 µm",
    "Smoothing: one width chosen on validation (300 µm)": "300 µm (val.)",
    "Smoothing: one width per feature, chosen on validation": "Width per feature (val.)",
    "Smoothing: multi-scale combination, fitted on validation": "Combined widths (val.)",
    "Smoothing: best width per feature on the test set (oracle)": "Width per feature (test oracle)",
    "Smoothing: adaptive width, chosen on validation": "Adaptive width (val.)",
    "Ridge regression": "Ridge regression",
    MODEL: "Model, both",
}
FOLD_METHODS = {
    "Region mean baseline": "Cosmos regions",
    "Smoothing 200 µm": "Smoothing, 200 µm",
    "Smoothing 500 µm": "Smoothing, 500 µm",
    "Smoothing, width chosen on validation": "Smoothing, width (val.)",
    "Smoothing, adaptive width": "Smoothing, adaptive",
    "Ridge regression": "Ridge regression",
    "cellular": "Model, cellular",
    "molecular": "Model, molecular",
    "molecular + cellular": "Model, both",
}


def panel_ceiling(axes):
    scores = interpolation_scores.bootstrap(interpolation_scores.CEILING_SET)
    interpolation_scores.draw_group_bars(axes, scores, COLORS, intervals=False, xmax=0.72)
    n = int(pd.read_csv(EVAL_DIR / "heldout" / "ceiling.csv").query("radius_um == 50").channels.iloc[0])
    axes[0].set_xlabel(r"Held-out $R^2$")
    axes[1].set_xlabel(rf"Held-out $R^2$ ({n:,} test channels with another mouse within 50 µm)")
    axes[2].set_xlabel(r"Held-out $R^2$")


def panel_sweep(ax):
    s = pd.read_csv(EVAL_DIR / "heldout" / "smoothing.csv")
    model = interpolation_scores.bootstrap().query("method == @MODEL").set_index("group")["r2"]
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
    ax.set_title("Smoothing (solid) and the model (dashed)", loc="left")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=5.5, handlelength=1.2, columnspacing=0.8)


def panel_best(ax):
    b = interpolation_scores.bootstrap().query("group == 'all'").set_index("method")
    methods = sorted(SMOOTHERS, key=lambda m: b.loc[m, "r2"])
    y = np.arange(len(methods))
    for yi, m in zip(y, methods):
        r = b.loc[m]
        color = MODEL_C if m == MODEL else RIDGE_C if m == "Ridge regression" else SMOOTH_C
        ax.barh(yi, r.r2, height=0.7, color=color, lw=0)
        ax.plot([r.lo, r.hi], [yi, yi], color="black", lw=0.7)
        ax.text(r.hi + 0.004, yi, f"{r.r2:.3f}", va="center", fontsize=5.5)
    ax.set_yticks(y)
    ax.set_yticklabels([SMOOTHERS[m] for m in methods])
    ax.set_xlim(0.25, 0.46)
    ax.set_xlabel(r"Held-out $R^2$, all features (lines, 95% intervals)")
    ax.set_title("Best spatial smoothers", loc="left")


def panel_controlled(ax, k_min):
    d = pd.read_csv(EVAL_DIR / "density" / "controlled.csv").query("k_min == @k_min")
    curves, flat = d[d.seed >= 0], d[d.seed < 0].set_index("method")
    smooth = [m for m in curves.method.unique() if m.startswith("Gaussian KDE") and m != "Gaussian KDE 200 µm"]
    styles = [(MODEL, MODEL_C, "-", "Model, both"), ("Gaussian KDE 200 µm", SMOOTH_C, ":", "Smoothing, 200 µm")]
    styles += [(m, SMOOTH_C, "-", f"Smoothing, {m.split()[-2]} µm (val.)") for m in smooth]
    ks = sorted(curves.k.unique())
    for m, color, ls, label in styles:
        q = curves[curves.method == m].groupby("k")["r2_all"].agg(["mean", "min", "max"])
        x = np.log2(q.index.to_numpy() + 1)
        ax.plot(x, q["mean"], ls, color=color, lw=1.1, marker="o", ms=1.8, label=label)
        ax.fill_between(x, q["min"], q["max"], color=color, alpha=0.15, lw=0)
    ax.axhline(flat.loc["Ridge regression (all neighbours)", "r2_all"], color=RIDGE_C, ls="-.", lw=0.7, label="Ridge regression")
    ax.axhline(flat.loc["Region mean baseline (all neighbours)", "r2_all"], color=REGION_C, ls="-.", lw=0.7, label="Cosmos regions")
    ax.set_xticks(np.log2(np.asarray(ks) + 1))
    ax.set_xticklabels([str(k) if k in (0, 1, 2, 4, 8, 16, 32, 64) else "" for k in ks])
    n = int(curves.channels.iloc[0])
    ax.set_title(f"{n:,} test channels with ≥{k_min} nearby", loc="left")
    ax.set_xlabel("Training insertions kept within 500 µm")
    ax.set_ylabel(r"Held-out $R^2$, all features")


def panel_observed(ax):
    obs = pd.read_csv(EVAL_DIR / "density" / "observational.csv")
    bins = obs.drop_duplicates(["from", "to"])
    labels = [f"{a}" if a == b else (f"{a}–{b}" if b < 1000 else f"≥{a}") for a, b in zip(bins["from"], bins["to"])]
    x = np.arange(len(bins))
    for m, color, label in (("Region mean baseline", REGION_C, "Cosmos regions"),
                            ("Smoothing: adaptive width, chosen on validation", SMOOTH_C, "Smoothing, adaptive"),
                            (MODEL, MODEL_C, "Model, both")):
        v = obs[obs.method == m].set_index(["from", "to"]).loc[list(zip(bins["from"], bins["to"])), "r2_all"]
        ax.plot(x, v.to_numpy(), "-o", ms=2, lw=1.0, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab} ({n / 1000:.1f}k)" for lab, n in zip(labels, bins.channels)], fontsize=5,
                       rotation=45, ha="right")
    ax.set_xlabel("Training insertions within 500 µm\n(thousands of test channels)")
    ax.set_ylabel(r"Held-out $R^2$, all features")
    ax.set_title("All test channels, as sampled", loc="left")
    ax.legend(frameon=False, fontsize=5, loc="upper left")


def panel_folds(ax_r2, ax_diff):
    s = pd.read_csv(EVAL_DIR / "cv" / "summary.csv")
    folds = s[s.fold != "pooled"]
    methods = [m for m in FOLD_METHODS if m in set(folds.method)]
    x = np.arange(len(methods))
    t = folds.pivot(index="fold", columns="method", values="all")[methods]
    dt = folds.pivot(index="fold", columns="method", values="model_minus_all")[methods]
    for _, row in t.iterrows():
        ax_r2.plot(x, row.to_numpy(), color="#c8c8c8", lw=0.6, zorder=1)
        ax_r2.scatter(x, row.to_numpy(), s=5, color=COLORS["all"], zorder=2, lw=0)
    for xi, m in enumerate(methods):
        ax_diff.scatter(np.full(len(dt), xi), dt[m], s=5, color=COLORS["all"], zorder=2, lw=0)
    ax_diff.axhline(0, color="black", lw=0.6)
    for ax in (ax_r2, ax_diff):
        ax.set_xticks(x)
        ax.set_xticklabels([FOLD_METHODS[m] for m in methods], rotation=50, ha="right")
    ax_r2.set_ylabel(rf"Held-out $R^2$, all features ({len(t)} folds)")
    ax_diff.set_ylabel("Model, both minus method")
    ax_r2.set_title("Five-fold cross-validation by session", loc="left")


def main():
    figure_style()
    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], FIG_HEIGHT_IN)
    outer = fig.add_gridspec(4, 1, height_ratios=[1.25, 1.15, 1.1, 1.35], hspace=0.62)

    gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.08)
    a_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    panel_ceiling(a_axes)
    panel_label(a_axes, "a")

    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.35, 1], wspace=0.55)
    ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    panel_sweep(ax_b)
    panel_best(ax_c)
    panel_label(ax_b, "b")
    panel_label(ax_c, "c")

    gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], width_ratios=[1, 1, 1.15], wspace=0.42)
    ax_d, ax_e, ax_f = (fig.add_subplot(gs[0, i]) for i in range(3))
    panel_controlled(ax_d, 16)
    panel_controlled(ax_e, 64)
    panel_observed(ax_f)
    ax_e.set_ylabel("")
    for ax, lab in ((ax_d, "d"), (ax_e, "e"), (ax_f, "f")):
        panel_label(ax, lab)

    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[3], wspace=0.3)
    ax_g, ax_h = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    panel_folds(ax_g, ax_h)
    panel_label(ax_g, "g")
    panel_label(ax_h, "h")

    fig.subplots_adjust(left=0.13, right=0.985, top=0.975, bottom=0.075)
    # The legend of d and e, in the gap under them, clear of every curve.
    box_d, box_e = ax_d.get_position(), ax_e.get_position()
    fig.legend(*ax_d.get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=5.5,
               handlelength=1.8, columnspacing=1.2, bbox_to_anchor=((box_d.x0 + box_e.x1) / 2, box_d.y0 - 0.042))
    place_panel_labels(fig)
    fig.savefig(SAVE_PATH, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(SAVE_PATH.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {SAVE_PATH}")


if __name__ == "__main__":
    main()
