"""Supplementary Figure 1: the automatic quality control (QC) of the insertions.

a. The logic of the QC: nine model-free failure cases, robust z-scores, the level rule, and the
   per-component labels.
b. Insertions failing each failure case at the limit of the chosen level (2.5 robust SD).
c. Insertions marked bad at each of the five nested levels, by what is bad; the chosen level and,
   for it, the released set each bad insertion came from.
d. Calibration: the share of problems planted in held-out probes that each level marks bad, and
   the share of the unmodified held-out probes it marks bad (an upper bound on false alarms).
e. Agreement with independent evidence: the share marked bad among the insertions excluded by the
   manual alignment review, the others, and the 50 insertions whose histology auto-alignment lands
   farthest from the manual alignment (neither label is used by the QC).
f. The channel-level model retrained without the insertions bad at each level (and with the
   manually excluded insertions that pass it): held-out R2 change against the published model.

Inputs (outside the repository, ``RESULTS_DIR/qc/<vintage>``): the QC table and the planted problems
written by the ``levels`` stage of ibleatools ``scripts/build_pid_qc_filter.py`` (``ephysatlas.qc``),
the insertions excluded by the manual review (``ephysatlas.fixtures.misaligned_pids``), and the
retraining scores of the QC report (``v4/report/v4_retrain_r2.csv``).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephys_atlas.paths import RESULTS_DIR
from ephysatlas.fixtures import misaligned_pids

from _release import VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
QC_DIR = RESULTS_DIR / "qc" / VINTAGE
QC_TABLE = QC_DIR / "qc_levels.pqt"  # one row per insertion: z-scores and labels at every level
FAKES_TABLE = QC_DIR / "fakes_levels.pqt"  # the planted problems, scored like real insertions
RETRAIN_R2 = QC_DIR / "v4" / "report" / "v4_retrain_r2.csv"  # retraining at each level
LEVEL = "L2"  # the level used for the released filter
LEVELS = ("L1", "L2", "L3", "L4", "L5")
LEVEL_RULES = {  # number of tests > limit (SD); "+": or the rule of L2
    "L1": "2 > 2.5",
    "L2": "1 > 2.5",
    "L3": "+ 2 > 1.5",
    "L4": "+ 2 > 1.25",
    "L5": "+ 2 > 1",
}
LIMIT_SD = 2.5  # the one-test limit of LEVEL
TRAINING_SIZE = {"published": 528, "L1": 798, "L2": 756, "L3": 670, "L4": 612, "L5": 529}
N_HARD = 50  # the insertions whose auto-alignment is farthest from the manual one (robust z)
SAVE_PATH = FIGURES_DIR / "supp_fig_qc_filter.pdf"

# Categorical colors (fixed order; validated adjacent-pair palette).
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, INK, MUTED = "#8a8985", "#0b0b0b", "#52514e"

TESTS = {  # name: (label, family)
    "lf_outlier": ("LF unlike nearby probes", "band"),
    "ap_outlier": ("AP unlike nearby probes", "band"),
    "wf_outlier": ("Waveforms unlike nearby probes", "band"),
    "lf_signal": ("LF signal unusual", "signal"),
    "ap_signal": ("AP signal unusual / dead channels", "signal"),
    "wf_signal": ("Waveform signal unusual", "signal"),
    "depth": ("More typical at another depth", "position"),
    "relocation": ("More typical at the auto-alignment", "position"),
    "swap": ("More typical on the other probe's track", "position"),
}
FAMILY_COLOR = {"band": BLUE, "signal": ORANGE, "position": AQUA}
FAMILY_LABEL = {
    "band": "Band vs local reference",
    "signal": "Signal anywhere",
    "position": "Position",
}
BAD_TYPES = {  # bad type of the QC table -> (label, color)
    "alignment": ("Alignment", BLUE),
    "lf": ("LF only", ORANGE),
    "ap/waveform": ("AP / waveform only", AQUA),
    "several": ("LF and AP / waveform", YELLOW),
}
PLANTED = {  # family -> (label, color, planted problems)
    "position": ("Position errors", AQUA, ("shift_deeper_500", "shift_shallower_500", "lateral_1mm")),
    "lf": ("Foreign or noisy LF band", ORANGE, ("lf_swap_full", "lf_swap_half", "lf_noise")),
    "ap": ("Foreign or noisy AP band", BLUE, ("ap_swap_full", "ap_swap_half", "ap_noise")),
}
SPLIT_LABEL = {
    "train": "Training",
    "validation": "Validation",
    "test": "Held-out test",
    "excluded": "Excluded by manual review",
}


def bad_type(t: str) -> str:
    if t == "alignment":
        return "alignment"
    if t == "lf":
        return "lf"
    if t in ("ap+waveform", "waveform", "ap"):
        return "ap/waveform"
    return "several"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def panel_label(fig, ax, label, dx=-0.05, dy=0.012):
    box = ax.get_position()
    fig.text(box.x0 + dx, box.y1 + dy, label, fontweight="bold", fontsize=9, ha="left", va="bottom")


# %% Panel a: the logic ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, *, fc="white", ec=INK, fs=5.5, weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.6, transform=ax.transAxes, clip_on=False))
    tx = x + w / 2 if ha == "center" else x + 0.008
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight=weight,
            transform=ax.transAxes, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7,
                                 color=INK, transform=ax.transAxes, clip_on=False))


def plot_logic(ax):
    ax.set_axis_off()
    # Inputs.
    inputs = [
        "Recorded features\n(LF, AP, waveform; per channel)",
        "Manually aligned\nchannel positions",
        "Other probes' recordings\nwithin 300 µm (local reference)",
        "Histology auto-alignment\n(raises suspicion only)",
    ]
    ys = [0.76, 0.52, 0.28, 0.04]
    for y, t in zip(ys, inputs):
        _box(ax, 0.0, y, 0.17, 0.19, t, fc="#f3f2ee")
    ax.text(0.085, 1.0, "Inputs", ha="center", va="bottom", fontsize=6, fontweight="bold",
            transform=ax.transAxes)

    # Failure cases, three families.
    fams = [
        ("band", "Band unlike what nearby probes record\n(at the manual positions; median over features and channels)",
         "LF  ·  AP  ·  waveforms"),
        ("signal", "Signal unusual wherever the probe is\n(robust fingerprints of all probes)",
         "LF fingerprint, 1/f fit  ·  AP fingerprint, ≥20% dead or noisy channels  ·  waveforms"),
        ("position", "Recording more typical elsewhere",
         "another depth (±1 mm)  ·  the auto-aligned positions, when far  ·  "
         "the other probe's track"),
    ]
    x0, w = 0.215, 0.45
    for (fam, head, body), y in zip(fams, (0.68, 0.36, 0.04)):
        ax.add_patch(FancyBboxPatch((x0, y), w, 0.27, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc="white", ec=FAMILY_COLOR[fam], lw=1.0, transform=ax.transAxes,
                                    clip_on=False))
        ax.text(x0 + 0.01, y + 0.185, head, ha="left", va="center", fontsize=5.5,
                fontweight="bold", color=INK, transform=ax.transAxes, linespacing=1.2)
        ax.text(x0 + 0.01, y + 0.06, body, ha="left", va="center", fontsize=5.1, color=MUTED,
                transform=ax.transAxes, wrap=True)
    ax.text(x0 + w / 2, 1.0, "Nine failure cases (no model prediction is used)", ha="center",
            va="bottom", fontsize=6, fontweight="bold", transform=ax.transAxes)
    for y in ys:
        _arrow(ax, 0.172, y + 0.095, 0.215, np.clip(y + 0.095, 0.17, 0.82))

    # z-scores and decision.
    _box(ax, 0.70, 0.36, 0.13, 0.42,
         "Robust z per case\n\nYeo–Johnson transform,\nmedian and MAD\nover all insertions,\n"
         "two passes", fc="#f3f2ee")
    _box(ax, 0.87, 0.56, 0.13, 0.32, f"Level {LEVEL}\n\nbad when any case\nexceeds {LIMIT_SD:g} SD",
         fc="white", weight="bold")
    _box(ax, 0.87, 0.08, 0.13, 0.36,
         "Labels per component\nalignment · LF ·\nAP · waveform\n(good / review / bad)", fc="white")
    for y in (0.815, 0.495, 0.175):
        _arrow(ax, 0.668, y, 0.697, 0.57)
    _arrow(ax, 0.832, 0.62, 0.865, 0.70)
    _arrow(ax, 0.935, 0.555, 0.935, 0.445)


# %% Panels b-f ------------------------------------------------------------------------------------
def plot_failures(ax, q: pd.DataFrame):
    names = list(TESTS)[::-1]
    fail = q[[f"{LEVEL}_fail_{n}" for n in names]].sum().to_numpy()
    y = np.arange(len(names))
    colors = [FAMILY_COLOR[TESTS[n][1]] for n in names]
    ax.barh(y, fail, color=colors, height=0.7)
    for yi, v in zip(y, fail):
        ax.text(v + 0.6, yi, f"{v}", va="center", fontsize=5.5, color=INK)
    ax.set_yticks(y, [TESTS[n][0] for n in names], fontsize=5.5)
    ax.set_xlabel(f"Insertions failing at {LIMIT_SD:g} SD")
    ax.set_xlim(0, max(fail) * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    ax.legend(handles, FAMILY_LABEL.values(), frameon=False, fontsize=5, loc="lower right")
    style_axes(ax)


def plot_levels(ax, q: pd.DataFrame):
    x = np.arange(len(LEVELS))
    bottom = np.zeros(len(LEVELS))
    test = q["split"].eq("test")
    for key, (label, color) in BAD_TYPES.items():
        v = np.array([(q[f"{L}_bad"] & q[f"{L}_bad_type"].map(bad_type).eq(key)).sum() for L in LEVELS])
        ax.bar(x, v, bottom=bottom, color=color, width=0.65, label=label, edgecolor="white", lw=0.5)
        bottom += v
    for xi, L, tot in zip(x, LEVELS, bottom):
        held = 100 * q.loc[test, f"{L}_bad"].mean()
        ax.text(xi, tot + 6, f"{tot:.0f}\n({held:.0f}%)", ha="center", va="bottom", fontsize=5,
                fontweight="bold" if L == LEVEL else "normal")
    ax.set_xticks(x, [f"{L}\n{LEVEL_RULES[L]}" for L in LEVELS], fontsize=5)
    for lab in ax.get_xticklabels():
        if lab.get_text().startswith(LEVEL):
            lab.set_fontweight("bold")
    ax.text(-0.02, -0.075, "tests > SD", transform=ax.transAxes, ha="right", va="top", fontsize=5,
            color=MUTED)
    ax.set_ylabel(f"Insertions marked bad (of {len(q):,})")
    ax.set_ylim(0, bottom.max() * 1.3)
    ax.legend(frameon=False, fontsize=5, loc="upper left",
              title="Bad insertions (held-out flagged) above bars", title_fontsize=5, alignment="left")
    style_axes(ax)


def plot_removed(ax, q: pd.DataFrame):
    """The insertions bad at LEVEL, by the set of the released split they came from."""
    bad = q[q[f"{LEVEL}_bad"]]
    left = 0
    colors = [BLUE, AQUA, ORANGE, GREY]
    for (split, label), color in zip(SPLIT_LABEL.items(), colors):
        n = int(bad["split"].eq(split).sum())
        tot = int(q["split"].eq(split).sum())
        ax.barh(0, n, left=left, color=color, height=0.8, edgecolor="white", lw=0.5,
                label=f"{label}: {n} of {tot}")
        ax.text(left + n / 2, 0, f"{n}", ha="center", va="center", fontsize=5, color="white",
                fontweight="bold")
        left += n
    ax.set_xlim(0, left)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"The {len(bad)} insertions bad at {LEVEL}, by set of the released split", fontsize=6,
                 pad=2)
    ax.legend(frameon=False, fontsize=4.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.05),
              handlelength=1.0, columnspacing=1.2)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def detection(fakes: pd.DataFrame, q: pd.DataFrame, level: str, kinds) -> tuple:
    """Share of the planted problems of ``kinds`` marked bad, among those planted in held-out probes
    that the level does not already mark bad: mean, min and max over the kinds, in %."""
    src_bad = fakes["source_pid"].map(q[f"{level}_bad"]).fillna(False).astype(bool)
    rates = [fakes.loc[fakes["fake"].eq(k) & ~src_bad, f"{level}_bad"].mean() for k in kinds]
    return 100 * float(np.mean(rates)), 100 * float(np.min(rates)), 100 * float(np.max(rates))


def plot_calibration(ax, q: pd.DataFrame, fakes: pd.DataFrame):
    x = np.arange(len(LEVELS))
    for fam, (label, color, kinds) in PLANTED.items():
        d = np.array([detection(fakes, q, L, kinds) for L in LEVELS])
        ax.fill_between(x, d[:, 1], d[:, 2], color=color, alpha=0.15, lw=0)
        ax.plot(x, d[:, 0], color=color, lw=1.4, marker="o", ms=3, label=label)
    held = [100 * q.loc[q["split"].eq("test"), f"{L}_bad"].mean() for L in LEVELS]
    ax.plot(x, held, color=INK, lw=1.2, ls=(0, (3, 2)), marker="o", ms=2.5,
            label="Unmodified held-out probes")
    ax.axvline(LEVELS.index(LEVEL), color=GREY, lw=0.6, zorder=0)
    ax.set_xticks(x, LEVELS)
    ax.set_ylabel("Marked bad (%)")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=4.8, loc="upper left")
    ax.set_title("Planted problems (151 held-out probes)", fontsize=6, pad=2)
    style_axes(ax)


def plot_external(ax, q: pd.DataFrame):
    x = np.arange(len(LEVELS))
    old = pd.Series(q.index.isin(set(map(str, misaligned_pids))), index=q.index)
    hard = q.index.isin(q["z_suspicion"].nlargest(N_HARD).index)
    groups = [
        (f"Auto-alignment farthest ({N_HARD})", hard, AQUA),
        (f"Excluded by manual review ({old.sum()})", old, ORANGE),
        (f"Kept by manual review ({(~old).sum()})", ~old, BLUE),
    ]
    for label, mask, color in groups:
        v = [100 * q.loc[mask, f"{L}_bad"].mean() for L in LEVELS]
        ax.plot(x, v, color=color, lw=1.4, marker="o", ms=3, label=label)
    ax.axvline(LEVELS.index(LEVEL), color=GREY, lw=0.6, zorder=0)
    ax.set_xticks(x, LEVELS)
    ax.set_ylabel("Marked bad (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=4.8, loc="upper left")
    ax.set_title("Evidence not used by the QC", fontsize=6, pad=2)
    style_axes(ax)


def plot_retrain(ax, r2: pd.DataFrame):
    r2 = r2[r2["band"].eq("all")]
    old = r2[r2["model"].str.startswith("old_")]
    x = np.arange(len(LEVELS))
    subsets = [
        ("all 151 test probes", "All 151 held-out probes", INK, -0.12),
        ("test probes bad at no level", "112 held-out probes bad at no level", BLUE, 0.12),
    ]
    for subset, label, color, dx in subsets:
        rows = r2[r2["subset"].eq(subset)].set_index("model").reindex([f"{L}_s0" for L in LEVELS])
        y, lo, hi = 100 * rows["delta_vs_old"], 100 * rows["lo"], 100 * rows["hi"]
        ax.errorbar(x + dx, y, yerr=[y - lo, hi - y], fmt="o", ms=3, color=color, lw=0.9, capsize=1.5,
                    label=label)
    spread = 100 * old.loc[old["subset"].eq("all 151 test probes"), "delta_vs_old"]
    ax.axhspan(spread.min(), spread.max(), color=GREY, alpha=0.25, lw=0, label="Published model, 3 seeds")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(x, [f"{L}\n{TRAINING_SIZE[L]}" for L in LEVELS])
    ax.text(-0.02, -0.11, "training\ninsertions", transform=ax.transAxes, ha="right", va="top", fontsize=4.8,
            color=MUTED)
    ax.set_ylabel("Held-out R² change vs published (×100)")
    ax.legend(frameon=False, fontsize=4.8, loc="lower left")
    ax.set_title(f"Retrained channel-level model (published: {TRAINING_SIZE['published']})", fontsize=6, pad=2)
    style_axes(ax)


def make_figure(save_path: Path = SAVE_PATH):
    figure_style()
    q = pd.read_parquet(QC_TABLE)
    fakes = pd.read_parquet(FAKES_TABLE)
    r2 = pd.read_csv(RETRAIN_R2)
    print(f"[supp_fig_qc] {len(q)} insertions; {LEVEL}: {int(q[f'{LEVEL}_bad'].sum())} bad, "
          f"{int(q[f'{LEVEL}_review'].sum())} review; held-out flagged "
          f"{100 * q.loc[q['split'].eq('test'), f'{LEVEL}_bad'].mean():.1f}%")

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 8.2)
    outer = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.25, 1.1], hspace=0.28,
                             left=0.07, right=0.98, top=0.96, bottom=0.07)

    ax_a = fig.add_subplot(outer[0])
    plot_logic(ax_a)

    gs_b = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], width_ratios=[1.0, 1.15],
                                   height_ratios=[1.0, 0.16], wspace=0.55, hspace=0.75)
    ax_b = fig.add_subplot(gs_b[:, 0])
    plot_failures(ax_b, q)
    ax_c = fig.add_subplot(gs_b[0, 1])
    plot_levels(ax_c, q)
    ax_c2 = fig.add_subplot(gs_b[1, 1])
    plot_removed(ax_c2, q)

    gs_d = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.42)
    ax_d, ax_e, ax_f = (fig.add_subplot(gs_d[i]) for i in range(3))
    plot_calibration(ax_d, q, fakes)
    plot_external(ax_e, q)
    plot_retrain(ax_f, r2)

    panel_label(fig, ax_a, "a", dx=-0.06, dy=0.0)
    panel_label(fig, ax_b, "b", dx=-0.17)
    panel_label(fig, ax_c, "c", dx=-0.075)
    for ax, lab in zip((ax_d, ax_e, ax_f), "def"):
        panel_label(fig, ax, lab)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    make_figure()
