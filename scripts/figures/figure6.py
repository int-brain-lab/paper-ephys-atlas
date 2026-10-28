"""Figure 6: electrophysiology-only probe localization.

a. An example held-out insertion through the isocortex, the hippocampal formation and the thalamus:
   its recording on the manual alignment, averaged in 100 µm depth bins, and the likelihood of one
   bin in each of the three regions over the brain under the channel-level model. A single bin matches several regions; the sequence of bins along the probe,
   with the planned trajectory as a prior, does not.
b. Held-out insertions: Cosmos accuracy, Beryl accuracy and mean channel distance of the planned
   trajectory, the ephys-only localization and the histology-based alignment (channel-level cost
   along the reconstructed histological track). Boxes: median and quartiles.

The trajectory parameterisation, the score and the simulated annealing are described in the
methods. The per-insertion scores and results come from
``ibleatools/scripts/run_alignment_heldout.py``; insertions missing from its output are localized /
aligned here first.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import wilcoxon

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig
from iblatlas.atlas import AllenAtlas
from iblatlas.plots import plot_points_on_slice

from ephysatlas.alignment.data import load_probe, split_pids
from ephysatlas.alignment.ephys_only import EphysOnlyLocalizer, mirror_left
from ephysatlas.alignment.geometry import valid_xyz_mask
from ephysatlas.alignment.models import ChannelModel
from ephysatlas.alignment.runner import RunSettings, run_alignments
from ephys_atlas.paths import RESULTS_DIR

from _release import CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG, VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"heldout_{CHANNEL_MODEL_TAG}"
# The example passes through the isocortex, the hippocampal formation and the thalamus: of the
# held-out insertions with at least EXAMPLE_MIN_CHANNELS manually aligned channels in each of
# EXAMPLE_REGIONS, the one whose ephys-only Cosmos accuracy and distance are closest to the medians
# (pick_example). None picks it; a pid fixes it.
EXAMPLE_PID = None
EXAMPLE_MIN_CHANNELS = 40
EXAMPLE_REGIONS = ("Isocortex", "HPF", "TH")  # Cosmos regions of the three bins shown; None: top, middle, bottom
RUN_MISSING = True  # localize / align held-out insertions missing from ALIGNMENT_DIR first
METHODS = ("histology", "ephys_only")
ORDER = ("planned", "ephys_only", "histology")  # left to right in panel b
LABELS = {"histology": "Histology-based", "ephys_only": "Ephys-only", "planned": "Planned"}
COLORS = {"histology": "tab:blue", "ephys_only": "tab:green", "planned": "0.55"}
BIN_COLORS = ("tab:blue", "tab:orange", "tab:purple")
HUMAN_COLOR = "tab:red"
BOUNDARY_ALPHA = 0.45  # region boundaries drawn over the likelihood maps
MAP_SMOOTH_UM = 75.0  # Gaussian sigma of the display smoothing of the likelihood maps
DISTANCE_MAX_UM = 2000.0  # larger distances are drawn at this value
SAVE_PATH = FIGURES_DIR / "figure6_ephys_only_localization.pdf"


# %% Data ----------------------------------------------------------------------------------------
def load_metrics(alignment_dir: Path = ALIGNMENT_DIR, run_missing: bool = RUN_MISSING) -> pd.DataFrame:
    """Per-insertion scores of both methods, on the insertions both scored."""
    if run_missing:
        pids = split_pids(ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG), "test")
        run_alignments(
            pids,
            RunSettings(out_dir=alignment_dir, methods=METHODS, trace="picks", vintage=VINTAGE, channel_revision=CHANNEL_MODEL_TAG,
                        channel_repo_id=CHANNEL_MODEL_REPO_ID),
            split_of={p: "test" for p in pids},
        )
    df = pd.read_csv(alignment_dir / "alignment_metrics.csv")
    df = df[df["method"].isin(METHODS) & df["error"].isna()]
    paired = df.groupby("pid")["method"].nunique() == len(METHODS)
    return df[df["pid"].isin(paired.index[paired])]


def pick_example(df: pd.DataFrame, brain_atlas=None, regions=EXAMPLE_REGIONS) -> str:
    """Of the insertions with at least EXAMPLE_MIN_CHANNELS manually aligned channels in each Cosmos
    region of ``regions`` (all insertions when None), the one whose ephys-only Cosmos accuracy and
    mean channel distance are both closest to their medians over all insertions (sum of the
    distances of their percentile ranks to 0.5)."""
    e = df[df.method == "ephys_only"].set_index("pid")
    gap_all = (e["cosmos_acc"].rank(pct=True) - 0.5).abs() + (e["mean_distance_um"].rank(pct=True) - 0.5).abs()
    if regions:
        brain_atlas = brain_atlas or AllenAtlas()
        keep = []
        for pid in e.index:
            xyz = load_probe(pid, VINTAGE)["human_xyz"]
            xyz = xyz[valid_xyz_mask(xyz)]
            acr = brain_atlas.regions.id2acronym(brain_atlas.get_labels(xyz, mapping="Cosmos"), mapping="Cosmos")
            if all((acr == r).sum() >= EXAMPLE_MIN_CHANNELS for r in regions):
                keep.append(pid)
        print(f"[figure6] {len(keep)} held-out insertions through {regions}")
        return str(gap_all[keep].idxmin())
    return str(gap_all.idxmin())



def wide_scores(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per insertion, one column per method of ORDER (the planned trajectory included)."""
    wide = df.pivot(index="pid", columns="method", values=column).dropna()
    plan = df[df.method == METHODS[0]].set_index("pid").loc[wide.index, f"planned_{column}"]
    return wide.assign(planned=plan.to_numpy(dtype=float))[list(ORDER)]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Median and mean of each score and method, with the paired Wilcoxon p of ephys-only vs the
    other two (printed for the text and the caption)."""
    rows = []
    for column in ("cosmos_acc", "beryl_acc", "mean_distance_um"):
        w = wide_scores(df, column)
        for m in ORDER:
            row = dict(score=column, method=m, n=len(w), median=w[m].median(), mean=w[m].mean())
            if m != "ephys_only":
                row["p_vs_ephys_only"] = wilcoxon(w[m], w["ephys_only"]).pvalue
            rows.append(row)
    return pd.DataFrame(rows)


# %% Panels --------------------------------------------------------------------------------------
def coronal_background(ax, brain_atlas, ap_um):
    plot_points_on_slice(np.zeros((0, 3)), coord=float(ap_um), slice="coronal", ax=ax,
                         brain_atlas=brain_atlas, background="boundary", show_cbar=False)


def brain_axes(ax, xlim, ylim, *, ylabel=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("ML (µm)")
    ax.set_ylabel("DV (µm)" if ylabel else "")
    if not ylabel:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=5)


def left_limits(brain_atlas):
    """ML / DV limits (µm) of the left hemisphere's coronal slices."""
    b = brain_atlas.bc
    x = np.array([b.xlim[0], 0.0]) * 1e6
    z = np.sort(np.array(b.zlim) * 1e6)
    return (min(x), max(x)), (z[0], z[1])


def bin_means(xyz: np.ndarray, bin_index: np.ndarray, n_bins: int) -> np.ndarray:
    """Mean position of the channels of each depth bin (NaN when none is valid)."""
    out = np.full((n_bins, 3), np.nan)
    ok = valid_xyz_mask(xyz)
    for b in range(n_bins):
        rows = (bin_index == b) & ok
        if rows.any():
            out[b] = xyz[rows].mean(axis=0)
    return out


def smooth_coronal_map(brain_atlas, ap_um, grid_um, values):
    """Voxel values of the likelihood lattice, as a smooth map of one coronal atlas slice.

    The lattice layer nearest to ``ap_um`` is interpolated bilinearly onto the atlas pixels of the
    slice (left hemisphere, inside the brain; NaN elsewhere) and smoothed with a Gaussian of
    ``MAP_SMOOTH_UM``. Lattice cells outside the brain take the value of their nearest voxel first,
    so that the map reaches the brain outline.

    Returns:
        tuple: ``(image [nz, nx], labels [nz, nx], x_um [nx], z_um [nz])``, rows from top to bottom.
    """
    layers = np.unique(grid_um[:, 1])
    rows = grid_um[:, 1] == layers[np.argmin(np.abs(layers - ap_um))]
    xs, zs = np.unique(grid_um[rows, 0]), np.unique(grid_um[rows, 2])
    lattice = np.full((zs.size, xs.size), np.nan)
    lattice[np.searchsorted(zs, grid_um[rows, 2]), np.searchsorted(xs, grid_um[rows, 0])] = values[rows]
    nearest = ndimage.distance_transform_edt(np.isnan(lattice), return_distances=False, return_indices=True)
    lattice = lattice[tuple(nearest)]

    b = brain_atlas.bc
    labels = brain_atlas.label[b.y2i(ap_um * 1e-6)].T  # [dv, ml], top row first
    x_um, z_um = b.xscale * 1e6, b.zscale * 1e6
    zz, xx = np.meshgrid(z_um, x_um, indexing="ij")
    query = np.c_[np.clip(zz.ravel(), zs[0], zs[-1]), np.clip(xx.ravel(), xs[0], xs[-1])]
    image = RegularGridInterpolator((zs, xs), lattice)(query).reshape(zz.shape)
    outside = (labels == 0) | (xx > 0)
    # Light Gaussian smoothing inside the brain only (normalised convolution), for display.
    sigma = MAP_SMOOTH_UM / (x_um[1] - x_um[0])
    inside = (~outside).astype(float)
    image = ndimage.gaussian_filter(np.where(outside, 0.0, image), sigma) / np.maximum(
        ndimage.gaussian_filter(inside, sigma), 1e-6)
    image[outside] = np.nan
    return image, labels, x_um, z_um


def show_grid(ax, image, x_um, z_um, **kwargs):
    """imshow of an image on the atlas pixel centres (rows from top to bottom)."""
    dx, dz = abs(x_um[1] - x_um[0]), abs(z_um[1] - z_um[0])
    extent = (x_um.min() - dx / 2, x_um.max() + dx / 2, z_um.min() - dz / 2, z_um.max() + dz / 2)
    return ax.imshow(image, extent=extent, origin="upper", interpolation="nearest", **kwargs)


def region_boundaries(labels):
    """RGBA overlay with the borders between atlas regions (and the brain outline) in black."""
    edge = np.zeros(labels.shape, dtype=bool)
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    rgba = np.zeros(labels.shape + (4,))
    rgba[edge, 3] = BOUNDARY_ALPHA
    return rgba


def shown_bins(brain_atlas, human_bins, regions=EXAMPLE_REGIONS):
    """The depth bins shown in panel a and their names: the central bin of each Cosmos region of
    ``regions`` along the manual alignment, or the top, middle and bottom bins."""
    good = np.flatnonzero(np.isfinite(human_bins).all(axis=1))
    if not regions:
        return [good[0], good[len(good) // 2], good[-1]], ("Top", "Middle", "Bottom")
    ids = brain_atlas.get_labels(human_bins[good], mapping="Cosmos")
    acronyms = np.asarray(brain_atlas.regions.id2acronym(ids))
    chosen = []
    for region in regions:
        rows = good[acronyms == region]
        if not rows.size:
            raise ValueError(f"the example has no depth bin in {region}: set EXAMPLE_REGIONS")
        chosen.append(int(rows[len(rows) // 2]))
    return chosen, tuple(regions)


def panel_a(fig, spec, brain_atlas, human_left, human_bins, grid_xyz, nll, xlim, ylim):
    """The recording on its manual alignment, and the likelihood of three of its depth bins."""
    gs = GridSpecFromSubplotSpec(1, 5, subplot_spec=spec, width_ratios=[1, 1, 1, 1, 0.05],
                                 wspace=0.12)
    ax_probe = fig.add_subplot(gs[0])
    n_bins = len(human_bins)
    chosen, names = shown_bins(brain_atlas, human_bins)
    coronal_background(ax_probe, brain_atlas, np.nanmedian(human_left[:, 1]) * 1e6)
    ax_probe.plot(human_left[:, 0] * 1e6, human_left[:, 2] * 1e6, color=HUMAN_COLOR, lw=2,
                  solid_capstyle="round", label="Manual alignment")
    for b, color in zip(chosen, BIN_COLORS):
        p = human_bins[b] * 1e6
        ax_probe.scatter(p[0], p[2], marker="s", s=22, fc=color, ec="white", lw=0.8, zorder=5)
    brain_axes(ax_probe, xlim, ylim)
    ax_probe.set_title(f"Recording in {n_bins} depth bins", pad=3)
    ax_probe.legend(frameon=False, fontsize=5, loc="lower left")

    grid_um = grid_xyz * 1e6
    loglik = -(nll - np.nanmin(nll, axis=1, keepdims=True))  # per bin, 0 at the best voxel
    maps = [smooth_coronal_map(brain_atlas, human_bins[b, 1] * 1e6, grid_um, loglik[b]) for b in chosen]
    lo = np.nanpercentile(np.concatenate([m[0][np.isfinite(m[0])] for m in maps]), 2)
    for k, (b, (image, labels, x_um, z_um), color) in enumerate(zip(chosen, maps, BIN_COLORS)):
        ax = fig.add_subplot(gs[k + 1])
        im = show_grid(ax, image, x_um, z_um, cmap="magma", vmin=lo, vmax=0, zorder=1, rasterized=True)
        show_grid(ax, region_boundaries(labels), x_um, z_um, zorder=2, rasterized=True)
        ax.plot(human_left[:, 0] * 1e6, human_left[:, 2] * 1e6, color=HUMAN_COLOR, lw=1, alpha=0.8,
                zorder=4)
        p = human_bins[b] * 1e6
        ax.scatter(p[0], p[2], marker="s", s=18, fc=color, ec="white", lw=0.8, zorder=5)
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(1.5)
        brain_axes(ax, xlim, ylim, ylabel=False)
        ax.set_title(f"{names[k]} bin (AP {p[1]:.0f} µm)", color=color, pad=3)
    cbar = fig.colorbar(im, cax=fig.add_subplot(gs[4]))
    cbar.set_label("Bin log-likelihood\n(relative to its maximum)", fontsize=5.5)
    cbar.ax.tick_params(labelsize=5)
    return ax_probe


def panel_b(ax, df, column, ylabel, *, fmt, clip=None):
    """Planned, ephys-only and histology-based scores of the held-out insertions: points, and a
    box with the median and the quartiles (whiskers 1.5 IQR)."""
    w = wide_scores(df, column)
    rng = np.random.default_rng(0)
    for i, m in enumerate(ORDER):
        v = w[m].to_numpy(dtype=float)
        shown = np.minimum(v, clip) if clip is not None else v
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), shown, s=2, color=COLORS[m], alpha=0.35,
                   lw=0, zorder=2)
        ax.text(i, 1.0, fmt.format(np.median(v)), transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=5.5, color=COLORS[m] if m != "planned" else "0.3")
    ax.boxplot([w[m].to_numpy(dtype=float) for m in ORDER], positions=range(len(ORDER)), widths=0.5,
               showfliers=False, patch_artist=True, zorder=3,
               boxprops=dict(facecolor="none", edgecolor="0.15", lw=0.8),
               medianprops=dict(color="k", lw=1.4), whiskerprops=dict(color="0.15", lw=0.8),
               capprops=dict(color="0.15", lw=0.8))
    ax.set_xticks(range(len(ORDER)), [LABELS[m] for m in ORDER], fontsize=5.5)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="y", labelsize=5)
    ax.spines[["top", "right"]].set_visible(False)


def panel_label(fig, ax, label, dx=-0.05):
    box = ax.get_position()
    fig.text(box.x0 + dx, box.y1 + 0.02, label, fontweight="bold", fontsize=9, ha="left", va="bottom")


# %% Figure --------------------------------------------------------------------------------------
def make_figure(save_path: Path = SAVE_PATH, brain_atlas=None, df: pd.DataFrame = None):
    figure_style()
    brain_atlas = brain_atlas or AllenAtlas()
    df = load_metrics() if df is None else df
    stats = summary(df)
    print(stats.round(4).to_string())
    pid = EXAMPLE_PID or pick_example(df, brain_atlas)
    scores = df[(df.method == "ephys_only") & (df.pid == pid)].iloc[0]
    print(f"[figure6] example insertion {pid}: Cosmos {scores['cosmos_acc']:.3f}, "
          f"{scores['mean_distance_um']:.0f} um")

    # The example's depth bins, as in its held-out localization.
    res = np.load(ALIGNMENT_DIR / "results" / "ephys_only" / f"{pid}.npz", allow_pickle=True)
    probe = load_probe(pid, VINTAGE)
    localizer = EphysOnlyLocalizer(ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG), brain_atlas)
    grid_xyz, nll = localizer.bin_likelihood_maps(probe["features"], pid=pid)
    human_left = mirror_left(probe["human_xyz"])[valid_xyz_mask(probe["human_xyz"])]
    human_bins = bin_means(mirror_left(probe["human_xyz"]), np.asarray(res["diag_bin_channel_index"]),
                           len(res["diag_bin_centre_um"]))
    xlim, ylim = left_limits(brain_atlas)

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 4.6)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.1, 0.9], hspace=0.42,
                             left=0.07, right=0.97, top=0.95, bottom=0.08)
    ax_a = panel_a(fig, outer[0], brain_atlas, human_left, human_bins, grid_xyz, nll, xlim, ylim)

    gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.4)
    axes_b = [fig.add_subplot(gs_b[i]) for i in range(3)]
    panel_b(axes_b[0], df, "cosmos_acc", "Cosmos accuracy", fmt="{:.2f}")
    panel_b(axes_b[1], df, "beryl_acc", "Beryl accuracy", fmt="{:.2f}")
    panel_b(axes_b[2], df, "mean_distance_um", "Mean channel distance (µm)", fmt="{:.0f} µm",
            clip=DISTANCE_MAX_UM)
    for ax in axes_b[:2]:
        ax.set_ylim(0, 1.0)
    axes_b[2].set_ylim(0, DISTANCE_MAX_UM)
    axes_b[2].set_yticks([0, 500, 1000, 1500, 2000], ["0", "500", "1000", "1500", f"≥{DISTANCE_MAX_UM:.0f}"])

    for ax, letter in zip((ax_a, axes_b[0]), "ab"):
        panel_label(fig, ax, letter)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig, stats


if __name__ == "__main__":
    make_figure()
