"""Supplementary Figure 7: histology-based auto-alignment of every insertion by quality control (QC),
and what re-aligning the training insertions with it changes.

a-c. Agreement between the auto-alignment along the reconstructed histology track and the recorded
     (manually aligned) channel positions, for every insertion of the release, those that pass the
     QC and those it marks bad: Cosmos accuracy, Beryl accuracy and mean channel distance.
d-e. The same by set of the automatic split. The channel-level model was trained on the training
     insertions that pass the QC, so their auto-alignments are in-sample; the validation and test
     insertions, and every insertion the QC marks bad, were never trained on.
f.   How much more typical of other insertions' recordings each recording is at its auto-aligned
     positions than at its recorded ones, for the insertions the auto-alignment moves by more than
     200 um: those that pass the QC, and those a relocation check flags (post hoc, not part of the
     QC: the auto-alignment lands far, and the recording is much more typical there).
g-h. Re-aligning every training and validation insertion with the auto-alignment (cross-fitted: each
     insertion aligned by a model trained without it; or in-sample, with the released model) and
     retraining the channel-level model at these positions: held-out R2 (g) and auto-alignment of the
     test insertions (h), against the released model and against its retraining at the recorded
     positions.

Inputs (outside the repository): the dataset-wide auto-alignment of ibleatools
``scripts/run_alignment_dataset.py`` (``RESULTS_DIR/alignment/dataset_<tag>``), the QC table
(``RESULTS_DIR/qc/<vintage>``), the release split (``scripts/make_release_split.py``) and the
re-alignment experiment (``scripts/qc_retraining/realign_experiment.py``).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy.stats import mannwhitneyu

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephys_atlas.paths import RESULTS_DIR

from _release import CHANNEL_MODEL_TAG, VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"dataset_{CHANNEL_MODEL_TAG}"
QC_TABLE = RESULTS_DIR / "qc" / VINTAGE / "qc_levels.pqt"
SPLIT_ALL = RESULTS_DIR / "qc" / VINTAGE / "v5" / "split_v5.json"  # the automatic split, before the QC
REALIGN_DIR = RESULTS_DIR / "alignment" / f"realign_training_{CHANNEL_MODEL_TAG}"
LEVEL = "L3"
MOVED_UM = 200.0  # panel f: insertions the auto-alignment moves by more than this
RELOCATION_DISTANCE_Z = 1.0  # relocation check: the auto-alignment lands farther than this (robust z)
RELOCATION_GAIN_Z = 2.5  # ... and the recording is more typical there by more than this (robust z)
DISTANCE_MAX_UM = 2000.0
TYPICALITY_CACHE = FIGURES_DIR / f"supp_fig_alignment_qc_typicality_{CHANNEL_MODEL_TAG}.csv"
SAVE_PATH = FIGURES_DIR / "supp_fig_alignment_qc.pdf"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, MUTED = "#8a8985", "#0b0b0b", "#52514e"
GROUPS = {"all": ("All insertions", GREY, (0, (3, 1.5))), "pass": ("QC pass", BLUE, "-"), "fail": ("QC bad", ORANGE, "-")}
SETS = {"test": "Test", "validation": "Validation", "train": "Training"}
REALIGN_MODELS = {
    "recorded": "Retrained, recorded positions",
    "realigned_crossfit": "Re-aligned, cross-fitted",
    "realigned_insample": "Re-aligned, in-sample",
}
REALIGN_TICKS = {
    "release": "Release",
    "recorded": "Retrained,\nrecorded\npositions",
    "realigned_crossfit": "Re-aligned,\ncross-fitted",
    "realigned_insample": "Re-aligned,\nin-sample",
}


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def panel_label(fig, ax, label, dx=-0.05, dy=0.012):
    box = ax.get_position()
    fig.text(box.x0 + dx, box.y1 + dy, label, fontweight="bold", fontsize=9, ha="left", va="bottom")


def robust_z(x: pd.Series, ref: pd.Series) -> pd.Series:
    med = ref.median()
    mad = 1.4826 * (ref - med).abs().median()
    return (x - med) / (mad if mad > 0 else ref.std())


def typicality(d: pd.DataFrame) -> pd.Series:
    """Mean local band score at the recorded minus at the auto-aligned positions (positive: more
    typical of the nearby insertions' recordings at the auto-aligned positions); cached."""
    if TYPICALITY_CACHE.exists():
        return pd.read_csv(TYPICALITY_CACHE, index_col="pid")["gain"]
    from ephysatlas.alignment.result import AlignmentResult
    from ephysatlas.qc.data import QCDataset
    from ephysatlas.qc.pipeline import QCSettings, local_reference

    s = QCSettings(vintage=VINTAGE)
    ds = QCDataset.load(VINTAGE)
    local = local_reference(ds, s)
    out = {}
    for pid in d.index:
        path = ALIGNMENT_DIR / "results" / "histology" / f"{pid}.npz"
        if not path.exists():
            continue
        i = ds.index(pid)
        auto = AlignmentResult.load(path).channel_xyz
        h = local.band_scores(ds.features[i], ds.human_xyz[i], ds.channel_labels[i], [i])
        a = local.band_scores(ds.features[i], auto, ds.channel_labels[i], [i])
        out[pid] = np.nanmean([h[b] for b in ("lf", "ap", "waveform")]) - np.nanmean([a[b] for b in ("lf", "ap", "waveform")])
    g = pd.Series(out, name="gain").rename_axis("pid")
    g.to_csv(TYPICALITY_CACHE)
    return g


def load_table() -> pd.DataFrame:
    m = pd.read_csv(ALIGNMENT_DIR / "alignment_metrics.csv")
    m = m[m["method"].eq("histology") & m["error"].isna()].set_index("pid")
    q = pd.read_parquet(QC_TABLE)
    d = m[["mean_distance_um", "cosmos_acc", "beryl_acc"]].join(q[[f"{LEVEL}_bad"]].rename(columns={f"{LEVEL}_bad": "bad"}), how="inner")
    split = json.loads(SPLIT_ALL.read_text())
    which = {p: s for s in SETS for p in split[f"{s}_pids"]}
    d["set"] = [which.get(p, "") for p in d.index]
    return d


def plot_ecdf(ax, d, column, xlabel, fmt, clip=None):
    for g, mask in {"all": np.ones(len(d), bool), "pass": ~d["bad"].to_numpy(), "fail": d["bad"].to_numpy()}.items():
        label, color, ls = GROUPS[g]
        v = np.sort(d.loc[mask, column].dropna().to_numpy(float))
        if clip is not None:
            v = np.minimum(v, clip)
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color, ls=ls, lw=1.2,
                label=f"{label} ({mask.sum():,}), median {fmt.format(float(np.median(d.loc[mask, column])))}")
    p = mannwhitneyu(d.loc[~d["bad"], column], d.loc[d["bad"], column]).pvalue
    dist = "distance" in column
    ax.text(0.98 if dist else 0.03, 0.30 if dist else 0.76, f"pass vs bad: p = {p:.1g}", transform=ax.transAxes,
            fontsize=5, ha="right" if dist else "left", va="top", color=MUTED)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of insertions")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=4.8, loc="lower right" if dist else "upper left", handlelength=1.6)
    style_axes(ax)


def plot_by_set(ax, d, column, ylabel, clip=None, legend=True):
    pos, data, colors = [], [], []
    for k, s in enumerate(SETS):
        for j, (bad, color) in enumerate(((False, BLUE), (True, ORANGE))):
            v = d.loc[d["set"].eq(s) & d["bad"].eq(bad), column].dropna().to_numpy(float)
            if clip is not None:
                v = np.minimum(v, clip)
            pos.append(k + (j - 0.5) * 0.36)
            data.append(v)
            colors.append(color)
        pv = mannwhitneyu(data[-2], data[-1]).pvalue if len(data[-1]) >= 3 else np.nan
        ax.text(k, 1.02, f"n = {len(data[-2])} / {len(data[-1])}\np = {pv:.1g}", ha="center", va="bottom", fontsize=4.6,
                color=MUTED, transform=ax.get_xaxis_transform())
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
        ax.legend(handles, ["QC pass", "QC bad"], frameon=False, fontsize=5, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    style_axes(ax)


def plot_typicality(ax, d):
    gain = typicality(d).reindex(d.index)
    dist = d["mean_distance_um"]
    # Relocation check (post hoc): distance z on the held-out insertions (training insertions on
    # their own, in-sample, reference); gain z on the insertions whose auto-alignment lands far.
    trained = d["set"].eq("train") & ~d["bad"]
    dz = robust_z(dist, dist[d["set"].eq("test")]).where(~trained, robust_z(dist, dist[trained]))
    far = dz > RELOCATION_DISTANCE_Z
    gz = robust_z(gain, gain[far])
    moved = dist > MOVED_UM
    groups = [
        (f"QC pass,\nerror > {MOVED_UM:.0f} µm", moved & ~d["bad"], BLUE),
        ("Relocation check\n(post hoc)", far & (gz > RELOCATION_GAIN_Z), AQUA),
    ]
    data = [gain[m].dropna().to_numpy() for _, m, _ in groups]
    bp = ax.boxplot(data, positions=range(len(groups)), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    rng = np.random.default_rng(2)
    for k, ((label, mask, c), v, patch) in enumerate(zip(groups, data, bp["boxes"])):
        patch.set(facecolor=c, alpha=0.35, edgecolor=c, lw=0.6)
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=2, color=c, lw=0, alpha=0.7, zorder=3)
        extra = f"\n{int((mask & d['bad']).sum())} QC bad" if k == 1 else ""
        ax.text(k, 1.0, f"n = {len(v)}{extra}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=4.8, color=MUTED)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=5)
    ax.set_ylabel("More typical at the auto-alignment\n(local band score, recorded − auto)")
    style_axes(ax)
    return groups


def plot_realign_r2(ax, r2):
    r = r2.set_index("model")
    names = list(REALIGN_MODELS)
    x = np.arange(len(names))
    y, lo, hi = (100 * r.loc[names, c] for c in ("delta", "lo", "hi"))
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=3, color=INK, lw=0.9, capsize=1.5)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(x, [REALIGN_TICKS[n] for n in names], fontsize=5)
    ax.set_ylabel("Held-out R² change vs release (×100)")
    ax.set_title("Atlas, held-out test insertions", fontsize=6, pad=2)
    style_axes(ax)


def plot_realign_alignment(ax, al, summ):
    s = summ.set_index("model")
    names = ["release"] + list(REALIGN_MODELS)
    wide = al.pivot(index="pid", columns="model", values="mean_distance_um")
    top = 1.2 * max(wide[n].dropna().quantile(0.75) for n in names)
    for k, n in enumerate(names):
        v = wide[n].dropna()
        med, q1, q3 = v.median(), v.quantile(0.25), v.quantile(0.75)
        ax.errorbar(k, med, yerr=[[med - q1], [q3 - med]], fmt="o", ms=3, color=INK if n == "release" else BLUE,
                    lw=0.9, capsize=1.5)
        if n != "release":
            ax.text(k, q3 + 0.02 * top, f"p = {s.loc[n, 'p_mean_distance_um']:.2g}", ha="center", va="bottom", fontsize=4.8,
                    color=MUTED)
    ax.set_xticks(range(len(names)), [REALIGN_TICKS[n] for n in names], fontsize=5)
    ax.set_ylabel("Test auto-alignment error (µm; median, IQR)")
    ax.set_ylim(0, top)
    ax.set_title("Alignment of the test insertions", fontsize=6, pad=2)
    style_axes(ax)


def make_figure(save_path: Path = SAVE_PATH):
    figure_style()
    d = load_table()
    for name, g in [("all", d), ("test", d[d["set"].eq("test")])]:
        for lab, m in {"all": np.ones(len(g), bool), "pass": ~g["bad"].to_numpy(), "fail": g["bad"].to_numpy()}.items():
            s = g[m]
            print(f"[supp_fig_alignment_qc] {name:5s} {lab:4s} n={len(s):4d} Cosmos {s.cosmos_acc.median():.3f} "
                  f"Beryl {s.beryl_acc.median():.3f} distance {s.mean_distance_um.median():.0f} µm")
    r2 = pd.read_csv(REALIGN_DIR / "r2_realign.csv")
    al = pd.read_csv(REALIGN_DIR / "alignment_realign.csv")
    summ = pd.read_csv(REALIGN_DIR / "alignment_realign_summary.csv")
    print(r2.round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 7.8)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.05, 1.1], hspace=0.55, left=0.08, right=0.98, top=0.95, bottom=0.07)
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
    gs3 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.55, width_ratios=[0.9, 1.0, 1.1])
    ax_f, ax_g, ax_h = (fig.add_subplot(gs3[i]) for i in range(3))
    groups = plot_typicality(ax_f, d)
    print("[supp_fig_alignment_qc] typicality groups:", {g[0].split(chr(10))[0]: int(g[1].sum()) for g in groups})
    plot_realign_r2(ax_g, r2)
    plot_realign_alignment(ax_h, al, summ)
    for ax, lab in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h), "abcdefgh"):
        panel_label(fig, ax, lab, dx=-0.07 if lab in "fgh" else -0.06)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    make_figure()
