"""The alignment QC figure: histology-based auto-alignment of every insertion by quality control (QC).

a-c. Agreement between the auto-alignment along the reconstructed histology track and the recorded
     (manually aligned) channel positions, for every insertion of the release, those that pass the
     QC and those it marks bad: Cosmos accuracy, Beryl accuracy and channel distance (median over
     the channels of each insertion).
d-f. The same for the insertions that pass and fail the QC, as box plots.
g.   How much more typical of other insertions' recordings each recording is at its auto-aligned
     positions than at its recorded ones, for the insertions the auto-alignment moves by more than
     200 um: those that pass the QC, and those a relocation check flags (post hoc, not part of the
     QC: the auto-alignment lands far, and the recording is much more typical there).

Inputs (outside the repository): the dataset-wide auto-alignment of ibleatools
``scripts/run_alignment_dataset.py`` (``RESULTS_DIR/alignment/dataset_<tag>``), the QC table
(``RESULTS_DIR/qc/<vintage>``) and the automatic split before the QC (``split_<tag>_all.json`` of make_release_split.py).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephys_atlas.paths import RESULTS_DIR

from _panel_labels import panel_label, place_panel_labels
from _release import CHANNEL_MODEL_TAG, VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"dataset_{CHANNEL_MODEL_TAG}"
QC_TABLE = RESULTS_DIR / "qc" / VINTAGE / "qc_levels.pqt"
SPLIT_ALL = RESULTS_DIR / "releases" / "splits" / f"split_{CHANNEL_MODEL_TAG}_all.json"  # the automatic split, before the QC
LEVEL = "L3"
DISTANCE = "median_distance_um"  # channel distance of an insertion: the median over its channels
MOVED_UM = 200.0  # panel g: insertions the auto-alignment moves by more than this
RELOCATION_DISTANCE_Z = 1.0  # relocation check: the auto-alignment lands farther than this (robust z)
RELOCATION_GAIN_Z = 2.5  # ... and the recording is more typical there by more than this (robust z)
DISTANCE_MAX_UM = 2000.0
TYPICALITY_CACHE = FIGURES_DIR / f"alignment_qc_typicality_{CHANNEL_MODEL_TAG}.csv"
SAVE_PATH = FIGURES_DIR / "alignment_qc.pdf"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, MUTED = "#8a8985", "#0b0b0b", "#52514e"
GROUPS = {"all": ("All insertions", GREY, (0, (3, 1.5))), "pass": ("QC pass", BLUE, "-"), "fail": ("QC bad", ORANGE, "-")}
SETS = ("test", "validation", "train")


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


def robust_z(x: pd.Series, ref: pd.Series) -> pd.Series:
    med = ref.median()
    mad = 1.4826 * (ref - med).abs().median()
    return (x - med) / (mad if mad > 0 else ref.std())


def typicality(d: pd.DataFrame) -> pd.Series:
    """The QC's fit (how well the recording follows the profile expected from the regions it crosses)
    at the auto-aligned minus at the recorded positions (positive: more typical of other insertions'
    recordings at the auto-aligned positions); cached."""
    if TYPICALITY_CACHE.exists():
        return pd.read_csv(TYPICALITY_CACHE, index_col="pid")["gain"]
    from iblatlas.atlas import AllenAtlas

    from ephysatlas.alignment.result import AlignmentResult
    from ephysatlas.qc import measures, pipeline
    from ephysatlas.qc.data import QCDataset
    from ephysatlas.qc.regions import bin_dataset, bin_probe, parcel_labels

    atlas = AllenAtlas()
    ds = QCDataset.load(VINTAGE)
    bins = bin_dataset(ds)
    reference = pipeline.build_reference(bins, atlas)
    bands = pipeline.bands_of(ds)
    out = {}
    for pid in d.index:
        path = ALIGNMENT_DIR / "results" / "histology" / f"{pid}.npz"
        if not path.exists():
            continue
        i = ds.index(pid)
        auto = bin_probe(ds.features[i], ds.channel_labels[i], AlignmentResult.load(path).channel_xyz)[1]

        def fit_at(xyz):
            expected = reference.expected(parcel_labels(xyz, atlas), [i])[0]
            return measures.fit(bins.z[i], expected, bands)[0]

        out[pid] = fit_at(auto) - fit_at(bins.xyz[i])
    g = pd.Series(out, name="gain").rename_axis("pid")
    g.to_csv(TYPICALITY_CACHE)
    return g


def load_table() -> pd.DataFrame:
    m = pd.read_csv(ALIGNMENT_DIR / "alignment_metrics.csv")
    m = m[m["method"].eq("histology") & m["error"].isna()].set_index("pid")
    q = pd.read_parquet(QC_TABLE)
    d = m[[DISTANCE, "cosmos_acc", "beryl_acc"]].join(q[[f"{LEVEL}_bad"]].rename(columns={f"{LEVEL}_bad": "bad"}), how="inner")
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
    dist = "distance" in column
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of insertions")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=4.8, loc="lower right" if dist else "upper left", handlelength=1.6)
    style_axes(ax)


def plot_by_qc(ax, d, column, ylabel, fmt, clip=None):
    """Box plots of every insertion that passes and fails the QC, with the insertions as dots."""
    groups = [("QC pass", ~d["bad"], BLUE), ("QC bad", d["bad"], ORANGE)]
    data = []
    for _, mask, _ in groups:
        v = d.loc[mask, column].dropna().to_numpy(float)
        data.append(np.minimum(v, clip) if clip is not None else v)
    bp = ax.boxplot(data, positions=range(len(groups)), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    rng = np.random.default_rng(0)
    for k, ((_, mask, c), v, patch) in enumerate(zip(groups, data, bp["boxes"])):
        patch.set(facecolor=c, alpha=0.35, edgecolor=c, lw=0.6)
        ax.scatter(k + rng.uniform(-0.17, 0.17, len(v)), v, s=1.2, color=c, alpha=0.5, lw=0, zorder=3)
        ax.text(k, 1.0, f"n = {len(v)}\nmedian {fmt.format(float(np.median(d.loc[mask, column])))}",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=4.8, color=MUTED)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=5.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(ylabel)
    style_axes(ax)


def relocation_groups(d: pd.DataFrame):
    """``(gain, {name: mask})``: the typicality gain of every insertion, the insertions that pass the
    QC and that the auto-alignment moves by more than MOVED_UM (``moved_pass``), and those the
    relocation check flags (``relocation``; post hoc, not part of the QC). The check: distance z on
    the held-out insertions (training insertions on their own, in-sample, reference) beyond
    RELOCATION_DISTANCE_Z, and gain z, on those insertions, beyond RELOCATION_GAIN_Z."""
    gain = typicality(d).reindex(d.index)
    dist = d[DISTANCE]
    trained = d["set"].eq("train") & ~d["bad"]
    dz = robust_z(dist, dist[d["set"].eq("test")]).where(~trained, robust_z(dist, dist[trained]))
    far = dz > RELOCATION_DISTANCE_Z
    gz = robust_z(gain, gain[far])
    has_gain = gain.notna()
    return gain, {"moved_pass": (dist > MOVED_UM) & ~d["bad"] & has_gain,
                  "relocation": far & (gz > RELOCATION_GAIN_Z) & has_gain}


def plot_typicality(ax, d):
    gain, masks = relocation_groups(d)
    groups = [
        (f"QC pass,\ndistance > {MOVED_UM:.0f} µm", masks["moved_pass"], BLUE),
        ("Relocation check\n(post hoc)", masks["relocation"], AQUA),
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
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("More typical at the auto-alignment\n(gain in the fit to the regions)")
    style_axes(ax)
    return groups


def make_figure(save_path: Path = SAVE_PATH):
    figure_style()
    d = load_table()
    for name, g in [("all", d), ("test", d[d["set"].eq("test")])]:
        for lab, m in {"all": np.ones(len(g), bool), "pass": ~g["bad"].to_numpy(), "fail": g["bad"].to_numpy()}.items():
            s = g[m]
            print(f"[alignment_qc] {name:5s} {lab:4s} n={len(s):4d} Cosmos {s.cosmos_acc.median():.3f} "
                  f"Beryl {s.beryl_acc.median():.3f} distance {s[DISTANCE].median():.0f} µm")

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 5.0)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.62, left=0.08, right=0.98, top=0.95, bottom=0.1)
    gs1 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.35)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs1[i]) for i in range(3))
    plot_ecdf(ax_a, d, "cosmos_acc", "Cosmos accuracy", "{:.2f}")
    plot_ecdf(ax_b, d, "beryl_acc", "Beryl accuracy", "{:.2f}")
    plot_ecdf(ax_c, d, DISTANCE, "Channel distance (µm)", "{:.0f} µm", clip=DISTANCE_MAX_UM)
    ax_c.set_xlim(0, DISTANCE_MAX_UM)
    ax_c.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1000", "1500", "≥2000"])
    gs2 = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.75, width_ratios=[1.0, 1.0, 1.0, 1.25])
    ax_d, ax_e, ax_f, ax_g = (fig.add_subplot(gs2[i]) for i in range(4))
    plot_by_qc(ax_d, d, "cosmos_acc", "Cosmos accuracy", "{:.2f}")
    ax_d.set_ylim(0, 1.02)
    plot_by_qc(ax_e, d, "beryl_acc", "Beryl accuracy", "{:.2f}")
    ax_e.set_ylim(0, 1.02)
    plot_by_qc(ax_f, d, DISTANCE, "Channel distance (µm)", "{:.0f}", clip=DISTANCE_MAX_UM)
    ax_f.set_ylim(0, DISTANCE_MAX_UM * 1.02)
    ax_f.set_yticks([0, 500, 1000, 1500, 2000], ["0", "500", "1000", "1500", "≥2000"])
    groups = plot_typicality(ax_g, d)
    print("[alignment_qc] typicality groups:",
          {g[0].split(chr(10))[0]: (int(g[1].sum()), int((g[1] & d["bad"]).sum())) for g in groups})
    for ax, lab in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g), "abcdefg"):
        panel_label(ax, lab)
    place_panel_labels(fig)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    make_figure()
