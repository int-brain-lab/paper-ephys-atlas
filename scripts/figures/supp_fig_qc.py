"""Supplementary Figure 1: the automatic quality control (QC) of the insertions.

a. The logic of the QC: eight failure cases that compare an insertion's recording with other
   insertions' recordings, robust z-scores, the level rule, and the per-component labels. No model,
   auto-alignment or manual label enters it.
b. Insertions failing each failure case beyond 2.5 and 1.5 robust SD.
c. Insertions marked bad at each of the five nested levels, by what is bad, and, for the released
   level, by set of the automatic split.
d. Problems planted in a random sample of insertions: the share each level marks bad, and the share
   of the same insertions, unmodified, that it marks bad.
e-f. Post hoc, on the held-out test insertions of the automatic split, with the channel-level model
   trained without any QC: held-out R2 (e) and histology auto-alignment error (f) of the test
   insertions that pass and that fail each level.
g. The channel-level model retrained without the insertions bad at each level: held-out R2 on the
   test insertions that pass every level, against the model trained without any QC.

Inputs (outside the repository): the QC table and the planted problems of the ``levels`` stage of
ibleatools ``scripts/build_pid_qc_filter.py`` (``RESULTS_DIR/qc/<vintage>``), and the per-level
retraining (``scripts/qc_retraining/``; ``RESULTS_DIR/qc/<vintage>/v5/retrain``).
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

from _release import VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
QC_DIR = RESULTS_DIR / "qc" / VINTAGE
QC_TABLE = QC_DIR / "qc_levels.pqt"  # one row per insertion: z-scores and labels at every level
FAKES_TABLE = QC_DIR / "fakes_levels.pqt"  # the planted problems, scored like real insertions
RETRAIN_DIR = QC_DIR / "v5" / "retrain"  # scripts/qc_retraining outputs
SPLIT_ALL = QC_DIR / "v5" / "split_v5.json"  # the automatic split of every insertion (= make_release_split.py before the QC)
LEVEL = "L3"  # the level of the released filter
LEVELS = ("L1", "L2", "L3", "L4", "L5")
LEVEL_RULES = {  # number of tests > limit (SD); "+": or the rule of L2
    "L1": "1 > 3",
    "L2": "1 > 2.5",
    "L3": "+ 2 > 1.5",
    "L4": "+ 2 > 1.25",
    "L5": "+ 2 > 1",
}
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
    "swap": ("More typical on the other probe's track", "position"),
}
FAMILY_COLOR = {"band": BLUE, "signal": ORANGE, "position": AQUA}
FAMILY_LABEL = {"band": "Band vs local reference", "signal": "Signal anywhere", "position": "Position"}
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
SPLIT_LABEL = {"train": "Training", "validation": "Validation", "test": "Test"}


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
def _box(ax, x, y, w, h, text, *, fc="white", ec=INK, fs=5.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.6, transform=ax.transAxes, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight,
            transform=ax.transAxes, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7,
                                 color=INK, transform=ax.transAxes, clip_on=False))


def plot_logic(ax):
    ax.set_axis_off()
    inputs = [
        "Recorded features\n(LF, AP, waveforms; per channel)",
        "Recorded channel\npositions",
        "Other insertions' recordings\nwithin 300 µm (local reference)",
        "Signals of all insertions\n(robust fingerprints)",
    ]
    ys = [0.76, 0.52, 0.28, 0.04]
    for y, t in zip(ys, inputs):
        _box(ax, 0.0, y, 0.17, 0.19, t, fc="#f3f2ee")
    ax.text(0.085, 1.0, "Inputs (data only)", ha="center", va="bottom", fontsize=6, fontweight="bold",
            transform=ax.transAxes)
    fams = [
        ("band", "Band unlike what nearby insertions record\n(at the recorded positions; median over features and channels)",
         "LF  ·  AP  ·  waveforms"),
        ("signal", "Signal unusual wherever the probe is",
         "LF fingerprint, 1/f fit  ·  AP fingerprint, ≥20% dead or noisy channels  ·  waveforms"),
        ("position", "Recording more typical elsewhere",
         "at another depth along the probe (±1 mm)  ·  on the other probe's track (same session)"),
    ]
    x0, w = 0.215, 0.45
    for (fam, head, body), y in zip(fams, (0.68, 0.36, 0.04)):
        ax.add_patch(FancyBboxPatch((x0, y), w, 0.27, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc="white", ec=FAMILY_COLOR[fam], lw=1.0, transform=ax.transAxes,
                                    clip_on=False))
        ax.text(x0 + 0.01, y + 0.185, head, ha="left", va="center", fontsize=5.5, fontweight="bold",
                color=INK, transform=ax.transAxes, linespacing=1.2)
        ax.text(x0 + 0.01, y + 0.06, body, ha="left", va="center", fontsize=5.1, color=MUTED,
                transform=ax.transAxes)
    ax.text(x0 + w / 2, 1.0, "Eight failure cases (no model, no auto-alignment, no label)", ha="center",
            va="bottom", fontsize=6, fontweight="bold", transform=ax.transAxes)
    for y in ys:
        _arrow(ax, 0.172, y + 0.095, 0.21, np.clip(y + 0.095, 0.17, 0.82))
    _box(ax, 0.70, 0.36, 0.13, 0.42,
         "Robust z per case\n\nYeo–Johnson transform,\nmedian and MAD\nover all insertions,\ntwo passes", fc="#f3f2ee")
    _box(ax, 0.87, 0.52, 0.13, 0.40,
         f"Level {LEVEL}\n\nbad when one case\nexceeds 2.5 SD,\nor two exceed 1.5 SD", fc="white", weight="bold")
    _box(ax, 0.87, 0.06, 0.13, 0.36,
         "Labels per component\nalignment · LF ·\nAP · waveform\n(good / review / bad)", fc="white")
    for y in (0.815, 0.495, 0.175):
        _arrow(ax, 0.668, y, 0.697, 0.57)
    _arrow(ax, 0.832, 0.62, 0.865, 0.70)
    _arrow(ax, 0.935, 0.515, 0.935, 0.425)


# %% Panels b-g ------------------------------------------------------------------------------------
def plot_failures(ax, q: pd.DataFrame):
    names = list(TESTS)[::-1]
    y = np.arange(len(names))
    strong = np.array([int((q[f"z_{n}"] > 2.5).sum()) for n in names])
    moderate = np.array([int((q[f"z_{n}"] > 1.5).sum()) for n in names])
    if "sig_bad_channel_frac" in q:  # the dead-channel rule of the AP signal test
        k = names.index("ap_signal")
        dead = q["sig_bad_channel_frac"] > 0.2
        strong[k] = int(((q["z_ap_signal"] > 2.5) | dead).sum())
        moderate[k] = int(((q["z_ap_signal"] > 1.5) | dead).sum())
    colors = [FAMILY_COLOR[TESTS[n][1]] for n in names]
    ax.barh(y, moderate, color=colors, alpha=0.35, height=0.72, label="> 1.5 SD")
    ax.barh(y, strong, color=colors, height=0.72, label="> 2.5 SD")
    for yi, a, b in zip(y, strong, moderate):
        ax.text(b + 1.5, yi, f"{a} / {b}", va="center", fontsize=5.2, color=INK)
    ax.set_yticks(y, [TESTS[n][0] for n in names], fontsize=5.5)
    ax.set_xlabel("Insertions failing (> 2.5 SD / > 1.5 SD)")
    ax.set_xlim(0, moderate.max() * 1.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    ax.legend(handles, FAMILY_LABEL.values(), frameon=False, fontsize=5, loc="lower right")
    style_axes(ax)


def plot_levels(ax, q: pd.DataFrame):
    x = np.arange(len(LEVELS))
    bottom = np.zeros(len(LEVELS))
    for key, (label, color) in BAD_TYPES.items():
        v = np.array([(q[f"{L}_bad"] & q[f"{L}_bad_type"].map(bad_type).eq(key)).sum() for L in LEVELS])
        ax.bar(x, v, bottom=bottom, color=color, width=0.65, label=label, edgecolor="white", lw=0.5)
        bottom += v
    for xi, L, tot in zip(x, LEVELS, bottom):
        ax.text(xi, tot + 6, f"{tot:.0f}\n({100 * tot / len(q):.0f}%)", ha="center", va="bottom", fontsize=5,
                fontweight="bold" if L == LEVEL else "normal")
    ax.set_xticks(x, [f"{L}\n{LEVEL_RULES[L]}" for L in LEVELS], fontsize=5)
    for lab in ax.get_xticklabels():
        if lab.get_text().startswith(LEVEL):
            lab.set_fontweight("bold")
    ax.text(-0.02, -0.075, "tests > SD", transform=ax.transAxes, ha="right", va="top", fontsize=5, color=MUTED)
    ax.set_ylabel(f"Insertions marked bad (of {len(q):,})")
    ax.set_ylim(0, bottom.max() * 1.3)
    ax.legend(frameon=False, fontsize=5, loc="upper left")
    style_axes(ax)


def plot_removed(ax, q: pd.DataFrame, split: dict):
    """The insertions bad at LEVEL, by set of the automatic split (``split``: before the QC)."""
    which = {p: s for s in ("train", "validation", "test") for p in split[f"{s}_pids"]}
    bad = q[q[f"{LEVEL}_bad"]]
    sets = pd.Series([which.get(p, "?") for p in bad.index], index=bad.index)
    total = pd.Series([which.get(p, "?") for p in q.index], index=q.index)
    left = 0
    for (s, label), color in zip(SPLIT_LABEL.items(), (BLUE, AQUA, ORANGE)):
        n, tot = int(sets.eq(s).sum()), int(total.eq(s).sum())
        ax.barh(0, n, left=left, color=color, height=0.8, edgecolor="white", lw=0.5, label=f"{label}: {n} of {tot}")
        ax.text(left + n / 2, 0, f"{n}", ha="center", va="center", fontsize=5, color="white", fontweight="bold")
        left += n
    ax.set_xlim(0, left)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"The {len(bad)} insertions bad at {LEVEL}, by set of the automatic split", fontsize=6, pad=2)
    ax.legend(frameon=False, fontsize=4.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.05),
              handlelength=1.0, columnspacing=1.2)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def detection(fakes, q, level, kinds):
    src_bad = fakes["source_pid"].map(q[f"{level}_bad"]).fillna(False).astype(bool)
    rates = [fakes.loc[fakes["fake"].eq(k) & ~src_bad, f"{level}_bad"].mean() for k in kinds]
    return 100 * float(np.mean(rates)), 100 * float(np.min(rates)), 100 * float(np.max(rates))


def plot_calibration(ax, q, fakes):
    x = np.arange(len(LEVELS))
    for label, color, kinds in PLANTED.values():
        d = np.array([detection(fakes, q, L, kinds) for L in LEVELS])
        ax.fill_between(x, d[:, 1], d[:, 2], color=color, alpha=0.15, lw=0)
        ax.plot(x, d[:, 0], color=color, lw=1.4, marker="o", ms=3, label=label)
    sources = fakes["source_pid"].unique()
    flagged = [100 * q.loc[sources, f"{L}_bad"].mean() for L in LEVELS]
    ax.plot(x, flagged, color=INK, lw=1.2, ls=(0, (3, 2)), marker="o", ms=2.5, label="The same insertions, unmodified")
    ax.axvline(LEVELS.index(LEVEL), color=GREY, lw=0.6, zorder=0)
    ax.set_xticks(x, LEVELS)
    ax.set_ylabel("Marked bad (%)")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=4.8, loc="upper left")
    ax.set_title(f"Planted problems ({len(sources)} random insertions)", fontsize=6, pad=7)
    style_axes(ax)


def plot_posthoc_r2(ax, post: pd.DataFrame):
    x = np.arange(len(LEVELS))
    post = post.set_index("level").reindex(LEVELS)
    ax.plot(x, post["r2_pass"], color=BLUE, lw=1.4, marker="o", ms=3, label="Test insertions that pass")
    ax.plot(x, post["r2_fail"], color=ORANGE, lw=1.4, marker="o", ms=3, label="Test insertions that fail")
    for xi, n in zip(x, post["n_fail"]):
        ax.text(xi, 1.0, f"{n}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5, color=MUTED)
    ax.axvline(LEVELS.index(LEVEL), color=GREY, lw=0.6, zorder=0)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xticks(x, LEVELS)
    ax.set_ylabel("Held-out R² (model trained without QC)")
    ax.legend(frameon=False, fontsize=4.8, loc="center right")
    ax.set_title("Post hoc: atlas fit (n failing above)", fontsize=6, pad=10)
    style_axes(ax)


def plot_posthoc_alignment(ax, al: pd.DataFrame, q: pd.DataFrame):
    x = np.arange(len(LEVELS))
    d = al.set_index("pid")["mean_distance_um"]
    for k, (bad, color, label) in enumerate(((False, BLUE, "pass"), (True, ORANGE, "fail"))):
        med, lo, hi = [], [], []
        for L in LEVELS:
            v = d[q.loc[d.index, f"{L}_bad"].to_numpy() == bad]
            med.append(v.median())
            lo.append(v.quantile(0.25))
            hi.append(v.quantile(0.75))
        med, lo, hi = map(np.array, (med, lo, hi))
        dx = (k - 0.5) * 0.18
        ax.errorbar(x + dx, med, yerr=[med - lo, hi - med], fmt="o", ms=3, color=color, lw=0.9, capsize=1.5,
                    label=f"Test insertions that {label}")
    ax.axvline(LEVELS.index(LEVEL), color=GREY, lw=0.6, zorder=0)
    ax.set_xticks(x, LEVELS)
    ax.set_ylabel("Auto-alignment error (µm; median, IQR)")
    ax.set_ylim(0, 1150)
    ax.legend(frameon=False, fontsize=4.8, loc="upper center")
    ax.set_title("Post hoc: auto-alignment error", fontsize=6, pad=10)
    style_axes(ax)


def plot_retrain(ax, r2: pd.DataFrame):
    r2 = r2.set_index("model")
    x = np.arange(len(LEVELS))
    y = 100 * r2.loc[list(LEVELS), "delta_common"]
    lo = 100 * r2.loc[list(LEVELS), "lo_common"]
    hi = 100 * r2.loc[list(LEVELS), "hi_common"]
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=3, color=INK, lw=0.9, capsize=1.5)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(LEVELS.index(LEVEL), color=GREY, lw=0.6, zorder=0)
    ax.set_xticks(x, [f"{L}\n{int(r2.loc[L, 'n_train'])}" for L in LEVELS])
    ax.text(-0.02, -0.11, "training\ninsertions", transform=ax.transAxes, ha="right", va="top", fontsize=4.8,
            color=MUTED)
    ax.set_ylabel("Held-out R² change vs no QC (×100)")
    ax.set_title("Retrained without the bad insertions\n(test insertions that pass every level)",
                 fontsize=6, pad=2)
    style_axes(ax)


def make_figure(save_path: Path = SAVE_PATH):
    import json

    figure_style()
    q = pd.read_parquet(QC_TABLE)
    fakes = pd.read_parquet(FAKES_TABLE)
    r2 = pd.read_csv(RETRAIN_DIR / "r2_levels.csv")
    post = pd.read_csv(RETRAIN_DIR / "r2_posthoc.csv")
    al = pd.read_csv(RETRAIN_DIR / "alignment_metrics_v5.csv")
    al = al[al["model"].eq("none") & al["error"].isna()]
    split = json.loads(SPLIT_ALL.read_text())  # the automatic split, before the QC exclusion
    print(f"[supp_fig_qc] {len(q)} insertions; {LEVEL}: {int(q[f'{LEVEL}_bad'].sum())} bad")

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 9.0)
    outer = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.2, 1.15], hspace=0.3,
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
    plot_removed(ax_c2, q, split)
    gs_d = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[2], wspace=0.55)
    ax_d, ax_e, ax_f, ax_g = (fig.add_subplot(gs_d[i]) for i in range(4))
    plot_calibration(ax_d, q, fakes)
    plot_posthoc_r2(ax_e, post)
    plot_posthoc_alignment(ax_f, al, q)
    plot_retrain(ax_g, r2)
    panel_label(fig, ax_a, "a", dx=-0.06, dy=0.0)
    panel_label(fig, ax_b, "b", dx=-0.17)
    panel_label(fig, ax_c, "c", dx=-0.075)
    for ax, lab in zip((ax_d, ax_e, ax_f, ax_g), "defg"):
        panel_label(fig, ax, lab, dx=-0.055)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    make_figure()
