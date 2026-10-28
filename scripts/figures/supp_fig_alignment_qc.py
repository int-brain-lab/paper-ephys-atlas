"""Supplementary Figure 7: histology-based auto-alignment on all insertions, by quality control
(QC), and what re-aligning insertions by the auto-alignment changes.

a-c. Agreement between the auto-alignment along the reconstructed histology track and the manual
     alignment, for all insertions of the release, those that pass the QC and those it marks bad:
     Cosmos accuracy, Beryl accuracy and mean channel distance (cumulative distributions).
d-e. The same by set of the released split: the channel-level model was trained on the training
     insertions, so their auto-alignments are in-sample; the held-out test and validation
     insertions and the insertions excluded by the manual review were never trained on.
f.   The auto-alignment's shift along the probe against the model-free depth scan of the QC (the
     shift, within +-1 mm, at which the recording is most typical of what other probes record):
     two independent estimates of where the probe sits on its track.
g.   How much more typical of other probes' recordings each insertion's recording is at its
     auto-aligned positions than at its manual ones, for the insertions the auto-alignment moves
     by more than 200 um: QC pass, and QC alignment failures with and without the relocation test
     (which uses this quantity, so its failures are positive by construction).
h.   The channel-level model retrained at each QC level with the insertions whose auto-alignment
     clearly improves the model-free fit metrics taken at their auto-aligned positions: held-out
     R2 change against the same level without them.

Inputs (outside the repository): the dataset-wide auto-alignment of ibleatools
``scripts/run_alignment_dataset.py`` (``RESULTS_DIR/alignment/dataset_all_<vintage>``), the QC table
(``RESULTS_DIR/qc/<vintage>``, ibleatools ``scripts/build_pid_qc_filter.py``) and the re-alignment
retraining scores of the QC report (``v4/report/v4_realign_r2.csv``).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy.stats import mannwhitneyu, spearmanr

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephys_atlas.paths import RESULTS_DIR

from _release import VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"dataset_all_{VINTAGE}"
QC_DIR = RESULTS_DIR / "qc" / VINTAGE
QC_TABLE = QC_DIR / "qc_levels.pqt"  # the levels stage of ibleatools scripts/build_pid_qc_filter.py
REALIGN_R2 = QC_DIR / "v4" / "report" / "v4_realign_r2.csv"
REALIGN_ADDED = {"L1": 6, "L2": 10, "L3": 20, "L4": 22, "L5": 24}  # re-aligned insertions the level marks bad
LEVEL = "L2"
LEVELS = ("L1", "L2", "L3", "L4", "L5")
MOVED_UM = 200.0  # panel g: insertions the auto-alignment moves by more than this
DISTANCE_MAX_UM = 2000.0
SHIFTS_CACHE = FIGURES_DIR / "supp_fig_alignment_qc_shifts.csv"  # per insertion, auto-alignment shift along the probe
SAVE_PATH = FIGURES_DIR / "supp_fig_alignment_qc.pdf"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, MUTED = "#8a8985", "#0b0b0b", "#52514e"
GROUPS = {  # name -> (label, color, line style)
    "all": ("All insertions", GREY, (0, (3, 1.5))),
    "pass": ("QC pass", BLUE, "-"),
    "fail": ("QC bad", ORANGE, "-"),
}
SETS = {
    "test": "Held-out\ntest",
    "validation": "Validation",
    "train": "Training",
    "excluded": "Excluded by\nmanual review",
}


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def panel_label(fig, ax, label, dx=-0.05, dy=0.012):
    box = ax.get_position()
    fig.text(box.x0 + dx, box.y1 + dy, label, fontweight="bold", fontsize=9, ha="left", va="bottom")


def probe_axis(xyz: np.ndarray) -> np.ndarray:
    """Unit vector along the probe, from its first to its last channel row (towards the tip)."""
    p = xyz[np.isfinite(xyz).all(axis=1)]
    axis = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0]
    return -axis if np.dot(axis, p[-1] - p[0]) < 0 else axis


def auto_shifts(pids) -> pd.Series:
    """Median shift (µm, positive deeper) of the auto-aligned channels along the probe, relative to
    the manually aligned ones (cached in SHIFTS_CACHE)."""
    if SHIFTS_CACHE.exists():
        return pd.read_csv(SHIFTS_CACHE, index_col="pid")["auto_shift_um"]
    from ephysatlas.alignment.data import ChannelDataset

    ds = ChannelDataset.load(VINTAGE, exclude_pids=[])
    out = {}
    for i, pid in enumerate(ds.pids):
        path = ALIGNMENT_DIR / "results" / "histology" / f"{pid}.npz"
        if str(pid) not in set(pids) or not path.exists():
            continue
        res = np.load(path, allow_pickle=True)
        human, auto = ds.human_xyz[i], res["channel_xyz"]
        ok = np.isfinite(human).all(axis=1) & np.isfinite(auto).all(axis=1) & res["valid"]
        if ok.sum() >= 10:
            out[str(pid)] = float(np.median((auto[ok] - human[ok]) @ probe_axis(human)) * 1e6)
    s = pd.Series(out, name="auto_shift_um").rename_axis("pid")
    s.to_csv(SHIFTS_CACHE)
    return s


def load_table() -> pd.DataFrame:
    m = pd.read_csv(ALIGNMENT_DIR / "alignment_metrics.csv")
    m = m[m["method"].eq("histology") & m["error"].isna()].set_index("pid")
    q = pd.read_parquet(QC_TABLE)
    cols = ["L2_bad", "L2_alignment", "L2_fail_relocation", "reloc_gain", "auto_dist_um", "depth_best",
            "z_depth"]
    d = m.join(q[[c.replace("L2", LEVEL) for c in cols]].set_axis(cols, axis=1), how="inner")
    d["auto_shift_um"] = auto_shifts(d.index.astype(str)).reindex(d.index)
    return d


def group_masks(d: pd.DataFrame) -> dict:
    return {"all": np.ones(len(d), bool), "pass": ~d["L2_bad"].to_numpy(), "fail": d["L2_bad"].to_numpy()}


def plot_ecdf(ax, d: pd.DataFrame, column: str, xlabel: str, fmt: str, clip=None):
    for g, mask in group_masks(d).items():
        label, color, ls = GROUPS[g]
        v = np.sort(d.loc[mask, column].dropna().to_numpy(float))
        if clip is not None:
            v = np.minimum(v, clip)
        y = np.arange(1, len(v) + 1) / len(v)
        med = float(np.median(d.loc[mask, column].dropna()))
        ax.step(v, y, where="post", color=color, ls=ls, lw=1.2,
                label=f"{label} ({mask.sum():,}), median {fmt.format(med)}")
    p = mannwhitneyu(d.loc[~d["L2_bad"], column].dropna(), d.loc[d["L2_bad"], column].dropna()).pvalue
    ax.text(0.98 if "distance" in column else 0.03, 0.30 if "distance" in column else 0.76,
            f"pass vs bad: p = {p:.1g}", transform=ax.transAxes, fontsize=5,
            ha="right" if "distance" in column else "left", va="top", color=MUTED)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of insertions")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=4.8, loc="lower right" if "distance" in column else "upper left",
              handlelength=1.6)
    style_axes(ax)


def plot_by_set(ax, d: pd.DataFrame, column: str, ylabel: str, clip=None, legend=True):
    pos, data, colors = [], [], []
    for k, s in enumerate(SETS):
        for j, (bad, color) in enumerate(((False, BLUE), (True, ORANGE))):
            v = d.loc[d["split"].eq(s) & d["L2_bad"].eq(bad), column].dropna().to_numpy(float)
            if clip is not None:
                v = np.minimum(v, clip)
            pos.append(k + (j - 0.5) * 0.36)
            data.append(v)
            colors.append(color)
        pv = mannwhitneyu(data[-2], data[-1]).pvalue if len(data[-1]) >= 3 else np.nan
        ax.text(k, 1.02, f"n = {len(data[-2])} / {len(data[-1])}\np = {pv:.1g}", ha="center", va="bottom",
                fontsize=4.6, color=MUTED, transform=ax.get_xaxis_transform())
    bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for patch, c in zip(bp["boxes"], colors):
        patch.set(facecolor=c, alpha=0.75, edgecolor=c, lw=0.6)
    rng = np.random.default_rng(0)
    for p, v, c in zip(pos, data, colors):
        ax.scatter(p + rng.uniform(-0.08, 0.08, len(v)), v, s=1.5, color=c, alpha=0.5, lw=0, zorder=3)
    ax.set_xticks(range(len(SETS)), SETS.values(), fontsize=5.5)
    ax.set_ylabel(ylabel)
    if legend:
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75) for c in (BLUE, ORANGE)]
        ax.legend(handles, ["QC pass", "QC bad"], frameon=False, fontsize=5, loc="upper left",
                  bbox_to_anchor=(0.0, 0.88))
    style_axes(ax)


def plot_shift_agreement(ax, d: pd.DataFrame):
    g = d.dropna(subset=["auto_shift_um", "depth_best"])
    xs = np.sort(g["depth_best"].unique())
    data = [g.loc[g["depth_best"].eq(x), "auto_shift_um"].to_numpy() for x in xs]
    bp = ax.boxplot(data, positions=xs, widths=110, patch_artist=True, showfliers=False, manage_ticks=False,
                    medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for patch in bp["boxes"]:
        patch.set(facecolor=GREY, alpha=0.35, edgecolor=GREY, lw=0.6)
    bad = g[g["L2_alignment"]]
    ax.scatter(bad["depth_best"] + np.random.default_rng(1).uniform(-40, 40, len(bad)), bad["auto_shift_um"],
               s=5, color=ORANGE, lw=0, zorder=3, label=f"QC alignment bad ({len(bad)})")
    lim = 1100
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    r = spearmanr(g["depth_best"], g["auto_shift_um"])
    same = (np.sign(g["depth_best"]) == np.sign(g["auto_shift_um"]))[g["depth_best"].ne(0)].mean()
    ax.text(0.02, 0.98, f"{len(g):,} insertions\nSpearman ρ = {r.statistic:.2f}\nsame direction {same:.0%}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-1500, 1500)
    ax.set_xticks([-1000, -500, 0, 500, 1000])
    ax.set_xlabel("Model-free best depth shift (µm, deeper +)")
    ax.set_ylabel("Auto-alignment shift along the probe (µm)")
    ax.legend(frameon=False, fontsize=5, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    style_axes(ax)


def plot_typicality_gain(ax, d: pd.DataFrame):
    moved = d["auto_dist_um"] > MOVED_UM
    groups = [
        ("QC pass", moved & ~d["L2_bad"], BLUE),
        ("Alignment bad,\nother tests", moved & d["L2_alignment"] & ~d["L2_fail_relocation"], ORANGE),
        ("Alignment bad,\nrelocation test", moved & d["L2_alignment"] & d["L2_fail_relocation"], AQUA),
    ]
    data = [d.loc[m, "reloc_gain"].dropna().to_numpy() for _, m, _ in groups]
    bp = ax.boxplot(data, positions=range(len(groups)), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    rng = np.random.default_rng(2)
    for k, ((label, _, c), v, patch) in enumerate(zip(groups, data, bp["boxes"])):
        patch.set(facecolor=c, alpha=0.35, edgecolor=c, lw=0.6)
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=2, color=c, lw=0, alpha=0.7, zorder=3)
        ax.text(k, 1.0, f"n = {len(v)}\n{(v > 0).mean():.0%} > 0", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=4.8, color=MUTED)
    p = mannwhitneyu(data[0], data[1]).pvalue
    ax.text(0.5, 0.06, f"p = {p:.1g}", transform=ax.get_xaxis_transform(), ha="center", fontsize=4.8,
            color=MUTED)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=5)
    ax.set_ylabel("More typical at the auto-alignment\n(local band score, manual − auto)")
    ax.set_ylim(-1.5, 2.5)
    style_axes(ax)


def plot_realign_retrain(ax, r2: pd.DataFrame):
    r = r2[r2["subset"].eq("all 151 test probes")].set_index("level").reindex(LEVELS)
    x = np.arange(len(LEVELS))
    y, lo, hi = 100 * r["delta"], 100 * r["lo"], 100 * r["hi"]
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=3, color=INK, lw=0.9, capsize=1.5)
    for xi, L in zip(x, LEVELS):
        ax.text(xi, 1.0, f"+{REALIGN_ADDED[L]}", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=5, color=MUTED)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(x, LEVELS)
    ax.set_xlabel("QC level of the training set")
    ax.set_ylabel("Held-out R² change, with − without\nre-aligned insertions (×100)")
    style_axes(ax)


def make_figure(save_path: Path = SAVE_PATH):
    figure_style()
    d = load_table()
    r2 = pd.read_csv(REALIGN_R2)
    for name, g in [("all", d), ("held-out", d[d["split"].eq("test")])]:
        for lab, m in group_masks(g).items():
            s = g[m]
            print(f"[supp_fig_alignment_qc] {name:8s} {lab:4s} n={len(s):4d} Cosmos {s.cosmos_acc.median():.3f} "
                  f"Beryl {s.beryl_acc.median():.3f} distance {s.mean_distance_um.median():.0f} µm")

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 7.8)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.05, 1.1], hspace=0.55,
                             left=0.08, right=0.98, top=0.95, bottom=0.07)
    gs1 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.35)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs1[i]) for i in range(3))
    plot_ecdf(ax_a, d, "cosmos_acc", "Cosmos accuracy", "{:.2f}")
    plot_ecdf(ax_b, d, "beryl_acc", "Beryl accuracy", "{:.2f}")
    plot_ecdf(ax_c, d, "mean_distance_um", "Mean channel distance (µm)", "{:.0f} µm", clip=DISTANCE_MAX_UM)
    ax_c.set_xlim(0, DISTANCE_MAX_UM)
    ax_c.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1000", "1500", "≥2000"])

    gs2 = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.25)
    ax_d, ax_e = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])
    plot_by_set(ax_d, d, "beryl_acc", "Beryl accuracy", legend=False)
    ax_d.set_ylim(0, 1.05)
    plot_by_set(ax_e, d, "mean_distance_um", "Mean channel distance (µm)", clip=DISTANCE_MAX_UM)
    ax_e.set_ylim(0, DISTANCE_MAX_UM * 1.02)

    gs3 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.5, width_ratios=[1.1, 1.0, 0.9])
    ax_f, ax_g, ax_h = (fig.add_subplot(gs3[i]) for i in range(3))
    plot_shift_agreement(ax_f, d)
    plot_typicality_gain(ax_g, d)
    plot_realign_retrain(ax_h, r2)

    for ax, lab in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h), "abcdefgh"):
        panel_label(fig, ax, lab, dx=-0.07 if lab in "gh" else -0.06)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    make_figure()
