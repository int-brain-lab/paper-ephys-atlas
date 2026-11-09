"""The QC filter figure: the automatic quality control (QC) of the insertions.

a. Schematic of the QC. Each insertion's recording is compared with what the other insertions record
   in the same brain regions (is it unusual there, or more typical elsewhere?), and its channels are
   counted. The tests give MAD z-scores, and a level rule marks the insertion bad. No model and no
   label enters it.
b. Insertions marked bad at the released level, per group of tests.
c. Insertions marked bad at each of the five nested levels; for the released level, by set of the
   automatic split.
d. Problems planted in a random sample of insertions: the share the released level marks bad, for the
   insertions as recorded and for each family of planted problems (the same insertions, the same
   tests).

Colors: blue, green and orange are the three groups of tests (a, b); gray, insertions as recorded
(a, c, d); plum, insertions with a planted problem (d).

Inputs (outside the repository): the QC table and the planted problems of the ``levels`` stage of
ibleatools ``scripts/build_pid_qc_filter.py`` (``RESULTS_DIR/qc/<vintage>``) and the automatic split
(``RESULTS_DIR/releases/splits/split_<tag>_all.json`` of make_release_split.py).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephys_atlas.paths import RESULTS_DIR

from _panel_labels import panel_label, place_panel_labels
from _release import CHANNEL_MODEL_TAG, VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
QC_DIR = RESULTS_DIR / "qc" / VINTAGE
QC_TABLE = QC_DIR / "qc_levels.pqt"  # one row per insertion: z-scores and labels at every level
PLANTED_TABLE = QC_DIR / "planted_levels.pqt"  # the planted problems, scored like real insertions
SPLIT_ALL = RESULTS_DIR / "releases" / "splits" / f"split_{CHANNEL_MODEL_TAG}_all.json"  # every insertion, before the QC
LEVEL = "L3"  # the level of the released filter
LEVEL_LIMITS = {  # (band tests, position tests, track rank)
    "L1": (7, 5, 0.9),
    "L2": (6, 4, 0.8),
    "L3": (5, 3.5, 0.65),
    "L4": (4.5, 3, 0.55),
    "L5": (4, 2.5, 0.45),
}
LEVELS = tuple(LEVEL_LIMITS)
N_BOOT, SEED = 10_000, 0  # bootstrap over the insertions of the planted problems
SAVE_PATH = FIGURES_DIR / "qc_filter.pdf"

# Categorical colors (fixed order; validated adjacent-pair palette). PLUM, for the planted problems,
# stays apart from the three group colors (CVD Delta E >= 9, normal vision >= 18; OKLab x100).
BLUE, ORANGE, AQUA, PLUM = "#2a78d6", "#eb6834", "#1baf7a", "#8a3f9e"
GREY, INK, MUTED, PAPER = "#8a8985", "#0b0b0b", "#52514e", "#f3f2ee"
REGION_COLORS = ("#ece6da", "#f4e0dd", "#e2e5f1", "#dfece3")  # backdrop of the schematic: four brain regions

GROUPS = {  # group of tests: (name, color, tests)
    "regions": (
        "Unusual for its regions",
        BLUE,
        ("lf_level", "lf_shape", "ap_level", "ap_shape", "wf_level", "wf_shape"),
    ),
    "elsewhere": ("More typical elsewhere", AQUA, ("depth", "sideways", "track", "swap")),
    "channels": ("Dead or noisy channels", ORANGE, ("channels",)),
}
PLANTED = {  # family of planted problems: its kinds, top to bottom
    "Along the probe, 0.5 mm": ("shift_deeper_500", "shift_shallower_500"),
    "Along the probe, 1 mm": ("shift_deeper_1000", "shift_shallower_1000"),
    "Along the probe, 2 mm": ("shift_deeper_2000", "shift_shallower_2000"),
    "Sideways, 1 mm": ("lateral_1mm",),
    "Band replaced": ("lf_swap_full", "ap_swap_full"),
    "Half a band replaced": ("lf_swap_half", "ap_swap_half"),
    "Noise added": ("lf_noise", "ap_noise"),
}
AS_RECORDED = "As recorded"
SPLIT_LABEL = {"train": "Training", "validation": "Validation", "test": "Test"}
SPLIT_HATCH = {"train": None, "validation": "/////", "test": "....."}


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def failed_groups(q: pd.DataFrame, level: str) -> pd.DataFrame:
    """Per insertion bad at ``level``: whether it fails a test of each group."""
    bad = q[q[f"{level}_bad"]]
    return pd.DataFrame(
        {g: bad[[f"{level}_fail_{t}" for t in spec[2]]].any(axis=1) for g, spec in GROUPS.items()},
        index=bad.index,
    )


def planted_rates(q: pd.DataFrame, planted: pd.DataFrame, level: str = LEVEL) -> pd.DataFrame:
    """Share marked bad at ``level`` of the source insertions as recorded and with each family of
    planted problems (the mean over its kinds). Intervals: 95% bootstrap over the source insertions,
    the same resamples for every row; ``diff``: planted minus as recorded, paired."""
    sources = pd.Index(planted["source_pid"].astype(str).unique())
    rows = {AS_RECORDED: q.loc[sources, f"{level}_bad"].to_numpy(float)}
    for family, kinds in PLANTED.items():
        marked = [planted[planted["fake"].eq(k)].set_index("source_pid").loc[sources, f"{level}_bad"].to_numpy(float) for k in kinds]
        rows[family] = np.mean(marked, axis=0)
    x = np.array(list(rows.values()))  # [rows, sources]
    idx = np.random.default_rng(SEED).integers(0, len(sources), (N_BOOT, len(sources)))
    boot = x[:, idx].mean(axis=2)  # [rows, resamples]
    diff = boot - boot[:1]
    return pd.DataFrame(
        {
            "n": len(sources),
            "rate": 100 * x.mean(axis=1),
            "lo": 100 * np.percentile(boot, 2.5, axis=1),
            "hi": 100 * np.percentile(boot, 97.5, axis=1),
            "diff": 100 * (x.mean(axis=1) - x[0].mean()),
            "diff_lo": 100 * np.percentile(diff, 2.5, axis=1),
            "diff_hi": 100 * np.percentile(diff, 97.5, axis=1),
        },
        index=list(rows),
    )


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
    return edges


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


def _profile(ax, x0, y, mean, this, color, label):
    """One feature along the probe: what the other insertions record in each region, and this one."""
    ax.plot(x0 + mean, y, color=GREY, lw=1.0)
    ax.plot(x0 + this, y, color=color, lw=0.9)
    ax.text(x0 + 0.6, 1.4, label, fontsize=4.8, color=color, ha="center", va="center")


def plot_schematic(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.set_axis_off()

    # 1. Unusual for its regions: each band against the other insertions in the same regions.
    name, color, _ = GROUPS["regions"]
    _heading(ax, 0.3, name, color, "each band against the other insertions\nin the same brain regions, in MADs")
    _brain(ax, 0.5, 1.5, 12.5, 18.0)
    for x, tip in ((2.4, 6.5), (4.4, 9.0), (10.0, 5.0), (11.6, 8.0)):
        _probe(ax, x, tip, 19.5, GREY, channels=False)
    _probe(ax, 7.25, 3.5, 19.5, color, lw=0.8)
    _arrow(ax, (14.3, 19.5), (14.3, 3.0), color=MUTED, lw=0.5, ms=4)
    ax.text(13.9, 11.2, "depth", rotation=90, fontsize=4.6, color=MUTED, ha="right", va="center")
    y = np.linspace(3.0, 19.5, 120)
    edges = np.array([1.5, 6.9, 10.86, 15.18, 19.5])
    steps = np.array([0.0, 2.4, 0.8, 2.0])[np.clip(np.searchsorted(edges, y) - 1, 0, 3)]
    wiggle = 0.25 * np.sin(y * 1.4)
    _profile(ax, 16.0, y, steps, steps + wiggle + 1.5, color, "level")
    bump = 2.4 * np.exp(-(((y - 8.5) / 2.2) ** 2))
    _profile(ax, 21.2, y, steps, steps + 0.5 * wiggle + bump, color, "shape")

    # 2. More typical elsewhere: the recording placed at another depth, sideways, on another track.
    name, color, _ = GROUPS["elsewhere"]
    _heading(ax, 28.0, name, color, "the recording deeper, shallower, sideways,\non other tracks, or swapped in the mouse")
    _brain(ax, 28.2, 1.5, 19.0, 18.0)
    _probe(ax, 43.8, 6.0, 19.5, GREY, channels=False)
    ax.text(43.8, 4.6, "other probe,\nsame mouse", fontsize=4.4, color=MUTED, ha="center", va="top", linespacing=1.1)
    _probe(ax, 34.0, 1.9, 13.4, color, lw=0.5, ls=(0, (1.5, 1.2)), channels=False, z=3)
    _probe(ax, 38.0, 6.6, 18.0, color, lw=0.5, ls=(0, (1.5, 1.2)), channels=False, z=3)
    _probe(ax, 34.0, 6.0, 19.5, color, lw=0.8)
    _arrow(ax, (31.6, 7.5), (31.6, 14.5), color=color, style="<|-|>", lw=0.5, ms=4)
    ax.text(31.2, 11.0, "±2 mm", rotation=90, fontsize=4.6, color=color, ha="right", va="center")
    _arrow(ax, (34.6, 16.6), (37.5, 16.6), color=color, style="<|-|>", lw=0.5, ms=4)
    ax.text(36.0, 17.0, "±1 mm", fontsize=4.2, color=color, ha="center", va="bottom")
    _arrow(ax, (38.4, 11.0), (43.3, 11.0), color=color, style="<|-|>", lw=0.5, rad=-0.3, ms=4)
    ax.text(41.0, 12.6, "swap", fontsize=4.6, color=color, ha="center", va="bottom")

    # 3. Dead or noisy channels.
    name, color, _ = GROUPS["channels"]
    _heading(ax, 52.0, name, color, "a fifth of the channels")
    _probe(ax, 58.5, 3.5, 19.5, color, lw=0.8)
    for yy in (6.3, 7.3, 9.3, 12.3, 15.3, 16.3):
        ax.plot(58.5, yy, marker="x", ms=2.6, mew=0.6, color=INK, zorder=7)
    ax.text(58.5, 1.6, "≥ 20% dead or noisy", fontsize=4.6, color=MUTED, ha="center", va="center")

    # 4. z-scores and the level rule.
    _heading(ax, 69.0, "MAD z-scores → levels", INK, "(x − median) / (1.4826 MAD)\nover all insertions")
    x0, x1, zmax = 70.0, 98.0, 6.0
    to_x = lambda z: x0 + (x1 - x0) * z / zmax  # noqa: E731
    yl = 15.0
    limit, limit_position, limit_track = LEVEL_LIMITS[LEVEL]
    ax.plot([x0, x1], [yl, yl], color=MUTED, lw=0.5)
    for zt, lab in ((0, "0"), (limit, f"{limit} SD")):
        ax.plot([to_x(zt)] * 2, [yl - 0.5, yl + 0.5], color=MUTED, lw=0.5)
        ax.text(to_x(zt), yl - 1.0, lab, fontsize=4.6, color=MUTED, ha="center", va="top")
    ax.plot([to_x(limit)] * 2, [yl + 0.5, yl + 2.6], color=MUTED, lw=0.4, ls=(0, (1.5, 1.2)))
    example = {"regions": (0.3, 0.7, 1.2, 0.2, 0.9, 5.6), "elsewhere": (0.5, 1.1)}  # an insertion bad at L3
    for g, zs in example.items():
        ax.scatter([to_x(zv) for zv in zs], [yl + 1.5] * len(zs), s=9, color=GROUPS[g][1], lw=0, zorder=5)
    ax.text(x0, yl + 3.0, "the z-scores of one insertion:\none beyond the limit", fontsize=4.6, color=MUTED, ha="left",
            va="bottom", linespacing=1.1)
    ax.add_patch(FancyBboxPatch((70.0, 1.5), 28.0, 8.0, boxstyle="round,pad=0,rounding_size=0.8", fc=PAPER, ec=INK,
                                lw=0.6))
    ax.text(84.0, 7.6, f"Level {LEVEL}: bad when", fontsize=5.6, fontweight="bold", ha="center", va="center")
    ax.text(84.0, 4.2, f"a band test exceeds {limit} SD, a position test\n{limit_position} SD, {100 * limit_track:.0f}% of the tracks fit as well\nas its own, a swap fits better, or ≥ 20% dead",
            fontsize=4.7, ha="center", va="center", linespacing=1.15)
    _arrow(ax, (84.0, 12.2), (84.0, 9.8))
    for xa, ya in ((48.6, 11.0), (63.0, 11.0)):
        _arrow(ax, (xa, ya), (xa + 1.6, ya), color=MUTED, lw=0.5, ms=4)


# %% Panels b-d ----------------------------------------------------------------------------------
def plot_groups(ax, q: pd.DataFrame):
    """One number per group of tests: the insertions it marks bad at the released level."""
    counts = failed_groups(q, LEVEL).sum()
    y = np.arange(len(GROUPS))[::-1]
    for yi, (g, (name, color, _)) in zip(y, GROUPS.items()):
        ax.barh(yi, counts[g], color=color, height=0.62)
        ax.text(counts[g] + 1.0, yi, f"{counts[g]}", va="center", fontsize=6, color=INK)
    ax.set_yticks(y, [spec[0] for spec in GROUPS.values()], fontsize=5.5)
    for tick, spec in zip(ax.get_yticklabels(), GROUPS.values()):
        tick.set_color(spec[1])
    ax.set_xlabel(f"Insertions marked bad at {LEVEL}")
    ax.set_xlim(0, counts.max() * 1.2)
    ax.set_ylim(-0.6, len(GROUPS) - 0.4)
    style_axes(ax)


def plot_levels(ax, q: pd.DataFrame):
    x = np.arange(len(LEVELS))
    total = np.array([int(q[f"{L}_bad"].sum()) for L in LEVELS])
    ax.bar(x, total, width=0.72, color=PAPER, edgecolor=GREY, lw=0.5)
    for xi, L, tot in zip(x, LEVELS, total):
        ax.text(xi, tot + 2.5, f"{tot}\n({100 * tot / len(q):.0f}%)", ha="center", va="bottom", fontsize=5,
                fontweight="bold" if L == LEVEL else "normal")
    ax.set_xticks(x, [f"{L}\n> {LEVEL_LIMITS[L][0]:g} / {LEVEL_LIMITS[L][1]:g}\n> {LEVEL_LIMITS[L][2]:g}" for L in LEVELS], fontsize=5)
    for lab in ax.get_xticklabels():
        if lab.get_text().startswith(LEVEL):
            lab.set_fontweight("bold")
    ax.text(-0.02, -0.075, "SD", transform=ax.transAxes, ha="right", va="top", fontsize=5, color=MUTED)
    ax.text(-0.02, -0.135, "Rank", transform=ax.transAxes, ha="right", va="top", fontsize=5, color=MUTED)
    ax.set_ylabel(f"Insertions marked bad\n(of {len(q):,})")
    ax.set_ylim(0, total.max() * 1.28)
    style_axes(ax)


def plot_removed(ax, q: pd.DataFrame, split: dict):
    """The insertions bad at LEVEL, by set of the automatic split (``split``: before the QC)."""
    which = {p: s for s in ("train", "validation", "test") for p in split[f"{s}_pids"]}
    bad = q[q[f"{LEVEL}_bad"]]
    sets = pd.Series([which.get(p, "?") for p in bad.index], index=bad.index)
    total = pd.Series([which.get(p, "?") for p in q.index], index=q.index)
    left = 0
    # The bad insertions keep the gray of the panel above; the texture, not a color, gives the set.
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


def plot_planted(ax, q, planted):
    """One number per family: the share marked bad at LEVEL of the source insertions as recorded
    (gray, as the bad insertions of panel c) and with a planted problem (plum), with 95% intervals."""
    r = planted_rates(q, planted, LEVEL)
    y = np.r_[0.0, 1.5 + np.arange(len(PLANTED))]
    for key, yi in zip(r.index, y):
        rate, lo, hi = r.loc[key, ["rate", "lo", "hi"]]
        recorded = key == AS_RECORDED
        ax.barh(yi, rate, height=0.66, color=PAPER if recorded else PLUM, edgecolor=GREY if recorded else "none", lw=0.5)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=0.6, solid_capstyle="butt")
        ax.text(hi + 1.5, yi, f"{rate:.0f}%", va="center", fontsize=5.5, color=INK)
    base = r.loc[AS_RECORDED, "rate"]
    ax.plot([base, base], [y[0] - 0.5, y[-1] + 0.5], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_yticks(y, list(r.index), fontsize=5.5)
    ax.set_ylim(y[-1] + 0.7, y[0] - 0.7)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Marked bad at {LEVEL} (%)")
    ax.set_title(f"Problems planted in {int(r['n'].iloc[0])} random insertions", fontsize=6, pad=3)
    style_axes(ax)


def make_figure(save_path: Path = SAVE_PATH):
    figure_style()
    q = pd.read_parquet(QC_TABLE)
    planted = pd.read_parquet(PLANTED_TABLE)
    split = json.loads(SPLIT_ALL.read_text())  # the automatic split, before the QC exclusion
    groups = failed_groups(q, LEVEL)
    print(f"[qc_filter] {len(q)} insertions; {LEVEL}: {len(groups)} bad; failing a test of each group:",
          groups.sum().to_dict())

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 4.9)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.3, left=0.07, right=0.985, top=0.95,
                             bottom=0.1)
    row = outer[0].get_position(fig)
    ax_a = fig.add_axes([0.005, row.y0, row.x1 - 0.005, row.height])  # the schematic spans the full width
    plot_schematic(ax_a)
    gs = GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], width_ratios=[0.85, 1.0, 1.0],
                                 height_ratios=[1.0, 0.13], wspace=0.55, hspace=0.95)
    ax_b = fig.add_subplot(gs[:, 0])
    plot_groups(ax_b, q)
    ax_c = fig.add_subplot(gs[0, 1])
    plot_levels(ax_c, q)
    ax_c2 = fig.add_subplot(gs[1, 1])
    plot_removed(ax_c2, q, split)
    ax_d = fig.add_subplot(gs[:, 2])
    plot_planted(ax_d, q, planted)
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
