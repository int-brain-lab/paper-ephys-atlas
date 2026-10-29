"""Supplementary Figure 1: the automatic quality control (QC) of the insertions.

a. Schematic of the QC. Eight tests in three groups compare each insertion's recording with other
   insertions' recordings: its bands with those recorded nearby, its signal with every insertion's,
   and its recording at its recorded positions with the same recording placed elsewhere. Each test
   gives a robust z-score, and a level rule marks the insertion bad. No model and no label enters it.
b. Insertions failing each test beyond 2.5 and 1.5 robust SD.
c. Insertions marked bad at each of the five nested levels, and the groups of the tests that marked
   them (an insertion can fail tests of several groups); for the released level, by set of the
   automatic split.
d. Problems planted in a random sample of insertions: the share the released level marks bad, for
   the insertions as recorded and for each planted problem (the same insertions, the same tests).

Colors: blue, orange and green are the three groups of tests (a-c); gray, insertions as recorded,
whatever they fail (c, d); plum, insertions with a planted problem (d).

Inputs (outside the repository): the QC table and the planted problems of the ``levels`` stage of
ibleatools ``scripts/build_pid_qc_filter.py`` (``RESULTS_DIR/qc/<vintage>``) and the automatic split
(``RESULTS_DIR/qc/<vintage>/v5/split_v5.json``).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import blended_transform_factory

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephys_atlas.paths import RESULTS_DIR

from _panel_labels import panel_label, place_panel_labels
from _release import VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
QC_DIR = RESULTS_DIR / "qc" / VINTAGE
QC_TABLE = QC_DIR / "qc_levels.pqt"  # one row per insertion: z-scores and labels at every level
FAKES_TABLE = QC_DIR / "fakes_levels.pqt"  # the planted problems, scored like real insertions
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
LEVEL_LIMITS = {  # (one test beyond, two tests beyond) in SD; reproduces the <level>_bad columns
    "L1": (3.0, None),
    "L2": (2.5, None),
    "L3": (2.5, 1.5),
    "L4": (2.5, 1.25),
    "L5": (2.5, 1.0),
}
BAD_CHANNEL_FRAC = 0.2  # a fifth of the channels dead or noisy fails the AP signal test
N_BOOT, SEED = 10_000, 0  # bootstrap over the insertions of the planted problems
SAVE_PATH = FIGURES_DIR / "supp_fig_qc_filter.pdf"

# Categorical colors (fixed order; validated adjacent-pair palette). PLUM, for the planted problems,
# stays apart from the three group colors (CVD Delta E >= 9, normal vision >= 18; OKLab x100).
BLUE, ORANGE, AQUA, PLUM = "#2a78d6", "#eb6834", "#1baf7a", "#8a3f9e"
GREY, INK, MUTED, PAPER = "#8a8985", "#0b0b0b", "#52514e", "#f3f2ee"
REGION_COLORS = ("#ece6da", "#f4e0dd", "#e2e5f1", "#dfece3")  # backdrop of the schematic: four brain regions

GROUPS = {  # group of tests: (name, color)
    "band": ("Unlike nearby insertions", BLUE),
    "signal": ("Unusual signal", ORANGE),
    "position": ("More typical elsewhere", AQUA),
}
TESTS = {  # name: (label, group)
    "lf_outlier": ("LF band", "band"),
    "ap_outlier": ("AP band", "band"),
    "wf_outlier": ("Waveforms", "band"),
    "lf_signal": ("LF signal", "signal"),
    "ap_signal": ("AP signal, dead channels", "signal"),
    "wf_signal": ("Waveform signal", "signal"),
    "depth": ("At another depth", "position"),
    "swap": ("On the other probe's track", "position"),
}
PLANTED = {  # family heading -> its planted problems, top to bottom: (planted problem, label)
    "Moved probe": (("shift_deeper_500", "500 µm deeper"), ("shift_shallower_500", "500 µm shallower"),
                    ("lateral_1mm", "1 mm sideways")),
    "LF band": (("lf_swap_full", "replaced"), ("lf_swap_half", "half replaced"), ("lf_noise", "noise added")),
    "AP band, waveforms": (("ap_swap_full", "replaced"), ("ap_swap_half", "half replaced"),
                           ("ap_noise", "noise added")),
}
AS_RECORDED = "As recorded"
SPLIT_LABEL = {"train": "Training", "validation": "Validation", "test": "Test"}
SPLIT_HATCH = {"train": None, "validation": "/////", "test": "....."}


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def failed_groups(q: pd.DataFrame, level: str) -> pd.DataFrame:
    """Per insertion bad at ``level``: whether it failed a test of each group (the tests of the rule
    that marked it, ``<level>_failed``)."""
    bad = q[q[f"{level}_bad"]]
    failed = bad[f"{level}_failed"].fillna("").str.split(";")
    return pd.DataFrame({g: failed.map(lambda ts, g=g: any(TESTS.get(t, ("", ""))[1] == g for t in ts))
                         for g in GROUPS}, index=bad.index)


def level_bad(df: pd.DataFrame, level: str, tests=tuple(TESTS)) -> np.ndarray:
    """Whether each insertion is bad at ``level`` from its z-scores, with only ``tests`` (the rule of
    ``ephysatlas.qc.levels.label``: one test beyond the first limit, or two beyond the second)."""
    one, two = LEVEL_LIMITS[level]

    def fails(k):
        f = df[[f"z_{t}" for t in tests]].gt(k).to_numpy().copy()
        if "ap_signal" in tests:
            f[:, list(tests).index("ap_signal")] |= (pd.to_numeric(df["sig_bad_channel_frac"]) > BAD_CHANNEL_FRAC).to_numpy()
        return f

    bad = fails(one).sum(axis=1) >= 1
    if two is not None:
        bad |= fails(two).sum(axis=1) >= 2
    return bad


def planted_rates(q: pd.DataFrame, fakes: pd.DataFrame, level: str = LEVEL) -> pd.DataFrame:
    """Share marked bad at ``level`` of the source insertions as recorded and of each planted problem.

    The planted copies have no swap test (no other probe of their session), so the sources are
    scored here with the other seven tests. Intervals: 95% bootstrap over the source insertions,
    the same resamples for every row; ``diff``: planted minus as recorded, paired."""
    for d in (q, fakes):  # the rule reproduces the QC's labels
        assert (level_bad(d, level) == d[f"{level}_bad"].to_numpy()).all(), level
    sources = pd.Index(fakes["source_pid"].unique())
    tests = tuple(t for t in TESTS if t != "swap")
    rows = {AS_RECORDED: level_bad(q.loc[sources], level, tests)}
    for kind, _ in (p for family in PLANTED.values() for p in family):
        f = fakes[fakes["fake"].eq(kind)].set_index("source_pid")
        rows[kind] = f.loc[sources, f"{level}_bad"].to_numpy(bool)
    x = np.array(list(rows.values()), float)  # [rows, sources]
    idx = np.random.default_rng(SEED).integers(0, len(sources), (N_BOOT, len(sources)))
    boot = x[:, idx].mean(axis=2)  # [rows, resamples]
    diff = boot - boot[:1]
    out = pd.DataFrame({
        "n": len(sources),
        "rate": 100 * x.mean(axis=1),
        "lo": 100 * np.percentile(boot, 2.5, axis=1),
        "hi": 100 * np.percentile(boot, 97.5, axis=1),
        "diff": 100 * (x.mean(axis=1) - x[0].mean()),
        "diff_lo": 100 * np.percentile(diff, 2.5, axis=1),
        "diff_hi": 100 * np.percentile(diff, 97.5, axis=1),
    }, index=list(rows))
    return out


# %% Panel a: schematic ---------------------------------------------------------------------------
def _brain(ax, x0, y0, w, h):
    """A piece of brain: four regions stacked in depth, inside a rounded outline."""
    outline = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc="none", ec=GREY, lw=0.5,
                             zorder=2)
    ax.add_patch(outline)
    edges = y0 + h * np.array([0.0, 0.3, 0.52, 0.76, 1.0])
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        band = Rectangle((x0, a), w, b - a, fc=REGION_COLORS[k], ec="none", zorder=1)
        ax.add_patch(band)
        band.set_clip_path(outline)


def _probe(ax, x, y_tip, y_top, color, *, lw=0.6, ls="-", fill=None, channels=True, z=4):
    """A probe shank from its tip to the top; channels as dots."""
    w = 0.75
    shape = Polygon([(x - w / 2, y_top), (x + w / 2, y_top), (x + w / 2, y_tip + 0.9), (x, y_tip),
                     (x - w / 2, y_tip + 0.9)], closed=True, fc=fill or "white", ec=color, lw=lw, ls=ls, zorder=z)
    ax.add_patch(shape)
    if channels:
        ys = np.arange(y_tip + 1.3, y_top - 0.3, 1.0)
        ax.scatter(np.full(len(ys), x), ys, s=1.2, color=color, lw=0, zorder=z + 1)


def _arrow(ax, p0, p1, *, color=INK, style="-|>", lw=0.6, rad=0.0, ms=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=6))


def _heading(ax, x, name, color, sub):
    ax.text(x, 26.0, name, ha="left", va="top", fontsize=6.5, fontweight="bold", color=color)
    ax.text(x, 24.2, sub, ha="left", va="top", fontsize=5.2, color=MUTED, linespacing=1.15)


def plot_schematic(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.set_axis_off()

    # 1. Unlike nearby insertions: each band against the recordings within 300 um.
    name, color = GROUPS["band"]
    _heading(ax, 0.3, name, color, "each band against the recordings\nof other insertions within 300 µm")
    _brain(ax, 0.5, 1.5, 12.5, 18.0)
    for x, tip in ((3.0, 6.5), (4.9, 9.5), (9.6, 5.0), (11.3, 8.5)):
        _probe(ax, x, tip, 19.5, GREY, channels=False)
    ax.add_patch(Circle((7.25, 11.5), 4.8, fc="none", ec=color, lw=0.6, ls=(0, (2, 1.5)), zorder=3))
    _probe(ax, 7.25, 3.5, 19.5, color, lw=0.8)
    _arrow(ax, (7.25, 11.5), (7.25 + 4.8 * np.cos(-0.6), 11.5 + 4.8 * np.sin(-0.6)), color=color, style="-", lw=0.5)
    ax.text(11.6, 7.4, "300 µm", fontsize=4.6, color=color, ha="center", va="top", zorder=7)
    # Depth profiles of one feature: the nearby insertions (grey) and this insertion (blue).
    y = np.linspace(3.0, 19.5, 80)
    for k, phase in enumerate((0.0, 0.6, 1.1)):
        ax.plot(18.0 + 1.2 * np.sin(y / 2.6 + phase) + 0.3 * k, y, color=GREY, lw=0.6)
    bump = 3.6 * np.exp(-((y - 11.5) / 3.2) ** 2)
    ax.plot(18.3 + 1.2 * np.sin(y / 2.6 + 0.4) + bump, y, color=color, lw=0.9)
    _arrow(ax, (14.6, 19.5), (14.6, 3.0), color=MUTED, lw=0.5, ms=4)
    ax.text(14.1, 11.2, "depth", rotation=90, fontsize=4.6, color=MUTED, ha="right", va="center")
    ax.text(18.8, 1.4, "LF · AP · waveforms", fontsize=4.6, color=MUTED, ha="center", va="center")

    # 2. Unusual signal: the insertion's fingerprint against every insertion's.
    name, color = GROUPS["signal"]
    _heading(ax, 27.0, name, color, "fingerprint of each band against\nall insertions, wherever they are")
    xs = np.linspace(27.5, 47.0, 200)
    dens = 12.5 * np.exp(-((xs - 34.0) / 3.4) ** 2) + 2.2 * np.exp(-((xs - 39.5) / 4.0) ** 2)
    ax.fill_between(xs, 4.0, 4.0 + dens, color=GREY, alpha=0.35, lw=0)
    ax.plot(xs, 4.0 + dens, color=GREY, lw=0.6)
    ax.plot([27.5, 47.0], [4.0, 4.0], color=MUTED, lw=0.5)
    ax.text(33.6, 9.0, "all\ninsertions", fontsize=4.8, color=MUTED, ha="center", va="center", linespacing=1.1)
    ax.plot([44.6, 44.6], [4.0, 9.5], color=color, lw=1.1)
    ax.scatter([44.6], [9.5], s=7, color=color, lw=0, zorder=5)
    ax.text(44.6, 10.6, "this\ninsertion", fontsize=4.8, color=color, ha="center", va="bottom", linespacing=1.1)
    ax.text(37.2, 2.4, "fingerprint (percentiles of each feature)", fontsize=4.6, color=MUTED, ha="center", va="center")
    _probe(ax, 50.8, 3.5, 19.5, color, lw=0.8)
    for yy in (6.3, 7.3, 12.3, 15.3, 16.3):
        ax.plot(50.8, yy, marker="x", ms=2.6, mew=0.6, color=INK, zorder=7)
    ax.text(49.6, 0.9, "≥ 20% dead\nor noisy channels", fontsize=4.6, color=MUTED, ha="center", va="center",
            linespacing=1.1)

    # 3. More typical elsewhere: the recording placed at another depth, or on the other probe's track.
    name, color = GROUPS["position"]
    _heading(ax, 55.0, name, color, "the same recording at another depth,\nor on the session's other probe track")
    _brain(ax, 55.2, 1.5, 15.0, 18.0)
    _probe(ax, 66.8, 6.0, 19.5, GREY, channels=False)
    ax.text(66.8, 4.6, "other probe,\nsame session", fontsize=4.4, color=MUTED, ha="center", va="top", linespacing=1.1)
    _probe(ax, 61.6, 6.6, 18.0, color, lw=0.5, ls=(0, (1.5, 1.2)), channels=False, z=3)
    _probe(ax, 60.0, 4.0, 19.5, color, lw=0.8)
    _arrow(ax, (58.2, 10.5), (58.2, 16.5), color=color, style="<|-|>", lw=0.5, ms=4)
    ax.text(57.8, 13.5, "±1 mm", rotation=90, fontsize=4.6, color=color, ha="right", va="center")
    _arrow(ax, (61.0, 15.8), (65.9, 15.8), color=color, style="<|-|>", lw=0.5, rad=-0.35, ms=4)
    ax.text(63.5, 17.6, "swap", fontsize=4.6, color=color, ha="center", va="bottom")

    # 4. Robust z-scores and the level rule.
    _heading(ax, 77.0, "8 tests → robust z-scores", INK, "Yeo–Johnson transform, median and MAD\nover all insertions, two passes")
    x0, x1, zmax = 78.0, 99.0, 4.0
    to_x = lambda z: x0 + (x1 - x0) * z / zmax  # noqa: E731
    yl = 15.0
    ax.plot([x0, x1], [yl, yl], color=MUTED, lw=0.5)
    for zt, lab in ((0, "0"), (1.5, "1.5"), (2.5, "2.5 SD")):
        ax.plot([to_x(zt)] * 2, [yl - 0.5, yl + 0.5], color=MUTED, lw=0.5)
        ax.text(to_x(zt), yl - 1.0, lab, fontsize=4.6, color=MUTED, ha="center", va="top")
    for zt in (1.5, 2.5):
        ax.plot([to_x(zt)] * 2, [yl + 0.5, yl + 2.6], color=MUTED, lw=0.4, ls=(0, (1.5, 1.2)))
    example = {"band": (0.3, 1.9, 0.8), "signal": (0.5, 1.7, 0.2), "position": (0.9, 0.4)}  # an insertion bad at L3
    for g, zs in example.items():
        ax.scatter([to_x(zv) for zv in zs], [yl + 1.5] * len(zs), s=9, color=GROUPS[g][1], lw=0, zorder=5)
    ax.text(x0, yl + 3.0, "the 8 tests of one insertion:\ntwo beyond 1.5 SD", fontsize=4.6, color=MUTED, ha="left",
            va="bottom", linespacing=1.1)
    ax.add_patch(FancyBboxPatch((78.0, 1.5), 21.0, 8.0, boxstyle="round,pad=0,rounding_size=0.8", fc=PAPER, ec=INK,
                                lw=0.6))
    ax.text(88.5, 7.6, f"Level {LEVEL}: bad when", fontsize=5.6, fontweight="bold", ha="center", va="center")
    ax.text(88.5, 4.4, "one test exceeds 2.5 SD,\nor two exceed 1.5 SD", fontsize=5.4, ha="center", va="center",
            linespacing=1.2)
    _arrow(ax, (88.5, 12.2), (88.5, 9.8))
    for xa, ya in ((24.6, 11.0), (53.0, 11.0), (71.0, 11.0)):
        _arrow(ax, (xa, ya), (xa + 1.6, ya), color=MUTED, lw=0.5, ms=4)


# %% Panels b-d ----------------------------------------------------------------------------------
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
    colors = [GROUPS[TESTS[n][1]][1] for n in names]
    ax.barh(y, moderate, color=colors, alpha=0.35, height=0.72)
    ax.barh(y, strong, color=colors, height=0.72)
    for yi, a, b in zip(y, strong, moderate):
        ax.text(b + 1.5, yi, f"{a} / {b}", va="center", fontsize=5.2, color=INK)
    ax.set_yticks(y, [TESTS[n][0] for n in names], fontsize=5.5)
    for tick, n in zip(ax.get_yticklabels(), names):
        tick.set_color(GROUPS[TESTS[n][1]][1])
    ax.set_xlabel("Insertions failing the test")
    ax.set_xlim(0, moderate.max() * 1.3)
    # The colors are the groups of tests of panel a (and the tick labels); the shades, the two limits.
    handles = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.35)]
    ax.legend(handles, ["beyond 2.5 SD", "beyond 1.5 SD"], frameon=False, fontsize=5, loc="lower right",
              handlelength=1.2)
    style_axes(ax)


def plot_levels(ax, q: pd.DataFrame):
    x = np.arange(len(LEVELS))
    total = np.array([int(q[f"{L}_bad"].sum()) for L in LEVELS])
    ax.bar(x, total, width=0.8, color=PAPER, edgecolor=GREY, lw=0.5, label="Marked bad")
    width = 0.2
    for k, (g, (name, color)) in enumerate(GROUPS.items()):
        v = np.array([int(failed_groups(q, L)[g].sum()) for L in LEVELS])
        ax.bar(x + (k - 1) * width, v, width=width * 0.92, color=color, label=f"failing: {name.lower()}")
    for xi, L, tot in zip(x, LEVELS, total):
        ax.text(xi, tot + 6, f"{tot}\n({100 * tot / len(q):.0f}%)", ha="center", va="bottom", fontsize=5,
                fontweight="bold" if L == LEVEL else "normal")
    ax.set_xticks(x, [f"{L}\n{LEVEL_RULES[L]}" for L in LEVELS], fontsize=5)
    for lab in ax.get_xticklabels():
        if lab.get_text().startswith(LEVEL):
            lab.set_fontweight("bold")
    ax.text(-0.02, -0.075, "tests > SD", transform=ax.transAxes, ha="right", va="top", fontsize=5, color=MUTED)
    ax.set_ylabel(f"Insertions (of {len(q):,})")
    ax.set_ylim(0, total.max() * 1.32)
    ax.legend(frameon=False, fontsize=4.8, loc="upper left", handlelength=1.2)
    style_axes(ax)


def plot_removed(ax, q: pd.DataFrame, split: dict):
    """The insertions bad at LEVEL, by set of the automatic split (``split``: before the QC)."""
    which = {p: s for s in ("train", "validation", "test") for p in split[f"{s}_pids"]}
    bad = q[q[f"{LEVEL}_bad"]]
    sets = pd.Series([which.get(p, "?") for p in bad.index], index=bad.index)
    total = pd.Series([which.get(p, "?") for p in q.index], index=q.index)
    left = 0
    # The bad insertions keep the gray of panel c; the texture, not a color, gives the set.
    for s, label in SPLIT_LABEL.items():
        n, tot = int(sets.eq(s).sum()), int(total.eq(s).sum())
        ax.barh(0, n, left=left, color=PAPER, height=0.8, edgecolor=GREY, lw=0.5, hatch=SPLIT_HATCH[s],
                label=f"{label}: {n} of {tot}")
        if SPLIT_HATCH[s] is None:
            ax.text(left + n / 2, 0, f"{n}", ha="center", va="center", fontsize=5, color=INK, fontweight="bold")
        left += n
    ax.set_xlim(0, left)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"The {len(bad)} insertions bad at {LEVEL}, by set of the split", fontsize=5.5, pad=2)
    ax.legend(frameon=False, fontsize=4.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.05),
              handlelength=0.9, columnspacing=0.9, handletextpad=0.4)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def plot_planted(ax, q, fakes):
    """The share marked bad at LEVEL: the source insertions as recorded (gray, as the bad insertions of
    panel c) and with each planted problem (plum), with 95% bootstrap intervals."""
    r = planted_rates(q, fakes, LEVEL)
    rows, y, yy, headings = [(AS_RECORDED, AS_RECORDED)], [0.0], 0.0, []
    for heading, family in PLANTED.items():
        yy += 1.1  # the family's heading takes a row
        headings.append((heading, yy))
        for kind, label in family:
            yy += 1.0
            rows.append((kind, label))
            y.append(yy)
    y = np.array(y)
    for heading, yh in headings:  # bold, right-aligned with the tick labels
        ax.annotate(heading, (0, yh), xycoords=("axes fraction", "data"), xytext=(-3.5, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=5.5, fontweight="bold",
                    color=INK)
    for (key, _), yi in zip(rows, y):
        rate, lo, hi = r.loc[key, ["rate", "lo", "hi"]]
        recorded = key == AS_RECORDED
        ax.barh(yi, rate, height=0.72, color=PAPER if recorded else PLUM, edgecolor=GREY if recorded else "none",
                lw=0.5)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=0.6, solid_capstyle="butt")
        ax.text(hi + 1.2, yi, f"{rate:.0f}%", va="center", fontsize=5.2, color=INK)
    base = r.loc[AS_RECORDED, "rate"]
    ax.plot([base, base], [y[0] - 0.5, y[-1] + 0.5], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_yticks(y, [label for _, label in rows], fontsize=5.5)
    ax.set_ylim(y[-1] + 0.7, y[0] - 0.7)
    ax.set_xlim(0, 60)
    ax.set_xlabel(f"Marked bad at {LEVEL} (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=PAPER, ec=GREY, lw=0.5), plt.Rectangle((0, 0), 1, 1, color=PLUM)]
    # On the first heading's row, which has no bar.
    ax.legend(handles, ["As recorded", "Planted problem"], frameon=False, fontsize=5, loc="center right",
              bbox_to_anchor=(1.0, headings[0][1]), bbox_transform=blended_transform_factory(ax.transAxes, ax.transData),
              handlelength=1.2, borderaxespad=0.0)
    ax.set_title(f"Problems planted in {int(r['n'].iloc[0])} random insertions", fontsize=6, pad=3)
    style_axes(ax)


def make_figure(save_path: Path = SAVE_PATH):
    figure_style()
    q = pd.read_parquet(QC_TABLE)
    fakes = pd.read_parquet(FAKES_TABLE)
    split = json.loads(SPLIT_ALL.read_text())  # the automatic split, before the QC exclusion
    groups = failed_groups(q, LEVEL)
    print(f"[supp_fig_qc] {len(q)} insertions; {LEVEL}: {len(groups)} bad; failing a test of each group:",
          groups.sum().to_dict(), "; of one group only:", groups[groups.sum(axis=1).eq(1)].sum().to_dict())

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 4.9)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.3, left=0.07, right=0.985, top=0.95,
                             bottom=0.1)
    row = outer[0].get_position(fig)
    ax_a = fig.add_axes([0.005, row.y0, row.x1 - 0.005, row.height])  # the schematic spans the full width
    plot_schematic(ax_a)
    gs = GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], width_ratios=[1.0, 1.0, 0.85],
                                 height_ratios=[1.0, 0.13], wspace=0.5, hspace=0.95)
    ax_b = fig.add_subplot(gs[:, 0])
    plot_failures(ax_b, q)
    ax_c = fig.add_subplot(gs[0, 1])
    plot_levels(ax_c, q)
    ax_c2 = fig.add_subplot(gs[1, 1])
    plot_removed(ax_c2, q, split)
    ax_d = fig.add_subplot(gs[:, 2])
    plot_planted(ax_d, q, fakes)
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    panel_label([ax_c, ax_c2], "c")
    panel_label(ax_d, "d")
    place_panel_labels(fig, columns=["ab"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    make_figure()
