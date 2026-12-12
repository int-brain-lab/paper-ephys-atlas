"""The landmarks figure -- the brain-wide ephys atlas: anatomy, feature space, edges, landmarks and volume fidelity.

a. Allen CCF / first 3 PCs as subtractive (cyan/magenta/yellow-orange) inks / local Mahalanobis gradient, three planes
b. PC1-3 of each channel vs PC1-3 of the volume at the channel location (same projection as in a)
c, d. landmarks: sagittal feature slice with probe trajectories + nearest probes sorted by AP

Single-page paper layout, styled with ibl-style; every panel is placed in mm (top-left origin) via `LAYOUT`.
The channel features and the encoding volume have their own vintage (`FEATURES_VINTAGE`, `VOLUME_VINTAGE`); both are
downloaded under DATA_DIR if missing, together with the published histology tracks.

Channel coordinates (``--coordinates``):
    released   the histology alignment of the feature release (default)
    realigned  the insertions flagged in `landmarks_data/realignment.csv` are re-aligned on the fly along their
               histology track with the channel-level model (`ephysatlas.alignment.align_histology`). The model is
               pinned to a Hub commit and the histology tracks to a checksum, so the re-alignment is reproducible.
The re-alignment moves the probe trajectories, depths and anatomy (panels c, d) and the channels of panel b; the slice
and the probe selection always use the released coordinates, so both variants show the same probes.
Writes `landmarks[_realigned].pdf` / `.png` (and a `_no-panel-b` variant) under RESULTS_DIR/figures.
"""
# %%
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import brainbox.ephys_plots
import ephysatlas.alignment
import ephysatlas.alignment.data
import ephysatlas.alignment.geometry
import ephysatlas.anatomy
import ephysatlas.data
import ephysatlas.edges
import ephysatlas.fixtures
import ibl_style.style
import ibl_style.utils
import iblatlas.atlas
import iblatlas.plots
import iblatlas.regions
import matplotlib
import matplotlib.cm
import matplotlib.colors
import matplotlib.patches
import matplotlib.path
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import one.remote.aws
import pandas as pd
import scipy.ndimage
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR

FEATURES_VINTAGE = "2026_W50"  # per-channel features and positions
VOLUME_VINTAGE = "2026_W50"  # 50 um encoding volume (slices, PCs, edges)
PROJECT = "ea_active"
FEATURES_DIR = DATA_DIR.joinpath(PROJECT, FEATURES_VINTAGE, "agg_full")
VOLUME_FILE = DATA_DIR.joinpath("encoding_volumes", PROJECT, VOLUME_VINTAGE, "brainwide_ephys_atlas_50um.npz")
# one row per landmark insertion: the outcome of the visual review and whether its re-alignment is used
REALIGNMENT_FILE = Path(__file__).parent.joinpath("landmarks_data", "realignment.csv")
# channel-level model of the re-alignment: ea-encoder-channel 1.0.0 (trained on FEATURES_VINTAGE), pinned to its commit
CHANNEL_MODEL_REPO_ID = "int-brain-lab/ea-encoder-channel"
CHANNEL_MODEL_COMMIT = "5aff3d8c168a74b018bde42129b4d3466578dcbb"
HISTOLOGY_PROJECT = "ibl_neuropixel_brainwide_01"  # published histology tracks (Alyx xyz_picks) of the re-alignment
HISTOLOGY_PICKS_SHA256 = "068de43b45dea8cc3468ed06e259e123ff15c973760f78e54ffd3a3f25d047ff"
FIGURES_DIR = RESULTS_DIR.joinpath("figures")

MM = ibl_style.utils.MM_TO_INCH
FIG_W, FIG_H = 222, 235  # mm
LAYOUT = {  # panel: (x, y, w, h) in mm from the top-left corner
    "a": (10, 6, 150, 100),
    "key": (168, 6, 50, 52),  # PC1-3 triangle key of panel a, then the channel vs volume cross-plot
    "b": (181, 72, 36, 36),  # clear of the edges colorbar label
    "c": (10, 124, 208, 48),
    "d": (10, 183, 147, 48),  # room for its "posterior -> anterior" caption below c
}
PLANES = [(1, -2000e-6, "coronal"), (0, -1000e-6, "sagittal"), (2, -3000e-6, "horizontal")]  # (axis, m, name)
LANDMARKS = {"c": (["TH", "HPF"], "psd_theta_bpr", 20), "d": (["GPe"], "spike_width_secs", 12)}  # n probes
CROSSPLOT_VARIANTS = (True, False)  # figures to write: with / without panel b (the latter gets a `_no-panel-b` suffix)
DISPLAY_SCALE = {"spike_width_secs": 1e3}  # landmark colorbar tick labels: feature stored in s, displayed in ms
INK_RGB = np.array([[0.10, 0.83, 1.00], [1.00, 0.50, 1.00], [0.90, 0.67, 0.00]])  # PC1/2/3: cyan, magenta, yellow/orange
INK_COLORS = [matplotlib.colors.to_hex(c) for c in INK_RGB]
OUTLINE_MAPPING = "Allen"  # parcellation of the outlines / colours in panel a: "Allen", "Beryl" or "Cosmos"
SLICE_W = 45  # mm, width of the landmark sagittal slices
LABELS = {  # every piece of text in the figure; `{...}` are `str.format` fields filled in by the plotting code
    "plane_title": "{name} {coordinate:.1f} mm",  # a: column titles (coordinate in mm)
    "rows": ["Allen CCF", "Ephys PC1-3", "Ephys Boundaries"],  # a: row labels, top to bottom
    "edges_colorbar": "Ephys Gradient, Median over PCs (50 um)",  # a: edges colorbar
    "pc_title": "PC{n} ({pct:.0f}%)",  # key: vertex heading, n-th PC and its explained variance
    "pc_feature": "{sign} {feature}",  # key: top loading, sign is "+" or "-"
    "feature_rename": {
        "_secs": "",
        "rms_ap": "RMS AP",
        "cor_ratio": "AP Correlation",
        "spike_count": "Spike Rate",
        "aperiodic_offset": "LFP Spectrum Intercept",
        "psd_beta": "Beta-band Power",
        "psd_delta": "Delta-band Power",
        "psd_theta": "Theta-band Power",
        "psd_residual_gamma": "Gamma-band Power",
        "alpha_std": "Localization Alpha (std)",
        "slowness_s_per_m_std": "Slowness (std)",
        "polarity": "Polarity",
        "predepolarisation_width": "Pre-depol. width",
        "psd_theta_bpr": "Theta-band BPR (dB)",
        "spike_width_secs": "Spike Width (ms)",
    },  # key: feature name shortening
    "cross_x": "Volume at Channel (PC)",  # b
    "cross_y": "Channel (PC)",
    "cross_title": "{n:,} Channels",
    "landmark_title": "{regions} - {feature}, sagittal {ml:.1f} mm",  # c, d: slice title (ml in mm)
    "landmark_depth": "Depth From {regions} {boundary}(um)",  # boundary is "boundary " for two-region anchors
    "landmark_boundary": "Boundary ",
    "landmark_ap": "posterior  →  anterior",
}


# ---------------------------------------------------------------------------------------------- data
def download_data():
    """Download the channel feature tables and the 50 um encoding volume of their vintages, if not on disk."""
    files = [FEATURES_DIR.joinpath(f) for f in ("raw_ephys_features_denoised.pqt", "channels.pqt")] + [VOLUME_FILE]
    if all(f.exists() for f in files):
        return
    ephysatlas.data.download_tables(DATA_DIR, label=FEATURES_VINTAGE, project=PROJECT)
    ephysatlas.data.download_encoding_volume(VOLUME_FILE.parent, label=VOLUME_VINTAGE, project=PROJECT, res_um=50)


def load_histology_picks():
    """Published histology tracks ``{pid: [[x, y, z], ...] (um) or None}``, warning if they changed since pinning."""
    path = ephysatlas.data.download_histology_picks(DATA_DIR, project=HISTOLOGY_PROJECT)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HISTOLOGY_PICKS_SHA256:
        warnings.warn(f"{path} differs from the pinned version: the re-alignment may not be reproduced exactly")
    return json.loads(path.read_text(encoding="utf-8"))


def realign_channels(pids):
    """Re-align insertions along their histology track with the pinned channel-level model.

    Same procedure as the ``histology`` method of ibleatools' ``scripts/run_alignment_dataset.py``: the recorded
    features are warped (DTW) onto the model's predictions along the histology track; it is deterministic.

    Parameters
    ----------
    pids : iterable of str

    Returns
    -------
    pandas.DataFrame
        Indexed by (pid, channel), with the re-aligned x, y, z (m); channels the alignment leaves unplaced are omitted.
    """
    model = ephysatlas.alignment.ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_COMMIT)
    if model.data_vintage != FEATURES_VINTAGE:
        raise ValueError(f"channel model trained on {model.data_vintage}, features are {FEATURES_VINTAGE}")
    brain_atlas = iblatlas.atlas.AllenAtlas()  # 25 um, as the alignment runner
    picks = load_histology_picks()
    out = []
    for pid in pids:
        probe = ephysatlas.alignment.data.load_probe(pid, FEATURES_VINTAGE, project=PROJECT, data_dir=DATA_DIR)
        xyz = ephysatlas.alignment.geometry.infer_metres(np.asarray(picks[pid], dtype=float))
        trace = ephysatlas.alignment.geometry.histology_track(
            xyz[ephysatlas.alignment.geometry.valid_xyz_mask(xyz)], brain_atlas)
        result = ephysatlas.alignment.align_histology(model, probe["features"], trace, pid=pid)
        ok = np.all(np.isfinite(result.channel_xyz), axis=1)
        index = pd.MultiIndex.from_arrays([[pid] * ok.sum(), probe["channel"][ok]], names=["pid", "channel"])
        out.append(pd.DataFrame(result.channel_xyz[ok], index=index, columns=["x", "y", "z"]))
    return pd.concat(out)


def apply_realignment(df_channels, pids=None):
    """Overwrite the coordinates and anatomy of re-aligned insertions.

    Parameters
    ----------
    df_channels : pandas.DataFrame
        Indexed by (pid, channel), with x, y, z (m), atlas_id and acronym columns.
    pids : iterable of str, optional
        Insertions to re-align; defaults to those flagged ``use_realigned`` in `REALIGNMENT_FILE`.

    Returns
    -------
    pandas.DataFrame
        Copy of `df_channels`, the insertions re-aligned by `realign_channels` and their channels re-labeled
        in the 50 um classifier atlas.
    """
    if pids is None:
        review = pd.read_csv(REALIGNMENT_FILE, index_col="pid")
        pids = review.index[review["use_realigned"]]
    new = realign_channels(pids)
    df = df_channels.copy()
    idx = new.index.intersection(df.index)
    xyz = new.loc[idx, ["x", "y", "z"]].to_numpy()
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    atlas_id = atlas.get_labels(xyz, mapping="Allen")
    df.loc[idx, ["x", "y", "z"]] = xyz
    df.loc[idx, "atlas_id"] = atlas_id
    df.loc[idx, "acronym"] = atlas.regions.id2acronym(atlas_id)
    return df


def load_channel_dataframe(realigned=False):
    """Per-channel denoised features and anatomy of `FEATURES_VINTAGE`, without the known misaligned insertions.

    Parameters
    ----------
    realigned : bool
        Re-align the insertions flagged in `REALIGNMENT_FILE` (see `apply_realignment`).

    Returns
    -------
    pandas.DataFrame
        Indexed by (pid, channel), with anatomy columns (x, y, z, acronym, axial_um, lateral_um, atlas_id) and features.
    """
    df_features = pd.read_parquet(FEATURES_DIR.joinpath("raw_ephys_features_denoised.pqt"))
    df_channels = pd.read_parquet(FEATURES_DIR.joinpath("channels.pqt"))
    df = df_features.join(df_channels.drop(columns=set(df_features.columns) & set(df_channels.columns)), how="inner")
    if realigned:
        df = apply_realignment(df)
    return df.loc[~df.index.get_level_values("pid").isin(ephysatlas.fixtures.misaligned_pids)]


def load_feature_volume(feature):
    """One feature of the encoding volume, in `iblatlas`'s (AP, ML, DV) axis order.

    Parameters
    ----------
    feature : str
        One of the volume's ``feature_names``.

    Returns
    -------
    numpy.ndarray
        3-D float32 array matching `ClassifierAtlas(res_um=50).image.shape`, the zero fill value replaced by NaN.
    """
    archive = np.load(VOLUME_FILE, allow_pickle=True)
    vol = archive["ephys_atlas_vol"][..., np.where(archive["feature_names"] == feature)[0][0]]
    vol = np.transpose(vol, (1, 0, 2)).astype(np.float32)  # archive is (ml, ap, dv)
    vol[vol == 0] = np.nan
    return vol


# ---------------------------------------------------------------------------------------------- regions
# `atlas.label` stores a row index into `atlas.regions` (not the Allen id): masks go through `acronym2index`.
def region_row_indices(atlas, acronym):
    """All `atlas.regions` row indices for `acronym` (str or list) and every descendant of it."""
    if not hasattr(atlas.regions, "hierarchy"):
        atlas.regions.compute_hierarchy()
    _, index_lists = atlas.regions.acronym2index(np.atleast_1d(acronym))
    parent_rows = np.concatenate(index_lists)
    return np.where(np.any(np.isin(atlas.regions.hierarchy, parent_rows), axis=0))[0]


def region_mask(atlas, acronym):
    """3-D boolean mask of every voxel labeled with `acronym` or a descendant of it."""
    return np.isin(atlas.label, region_row_indices(atlas, acronym))


def region_channel_mask(atlas, df, acronym):
    """Boolean mask of the `df` rows whose `acronym` column is `acronym` or a descendant of it."""
    return df["acronym"].isin(np.unique(atlas.regions.acronym[region_row_indices(atlas, acronym)]))


def verify_region_at_coordinate(atlas, acronym, xyz):
    """Raise if `atlas.get_labels` does not label `xyz` (ML, AP, DV; m) as `acronym` or a descendant of it."""
    region_id = np.atleast_1d(atlas.get_labels(xyz[np.newaxis, :], mapping="Allen"))[0]
    (row,) = np.where(atlas.regions.id == region_id)
    if not np.isin(row, region_row_indices(atlas, acronym)).all():
        found = atlas.regions.acronym[row][0] if len(row) else "?"
        raise ValueError(f"centroid of {acronym!r} is labeled {found!r} by atlas.get_labels -- mapping mismatch")


def region_centroid(atlas, df, acronym):
    """AP/ML/DV (m) of the region voxel closest to the region's mean, in the hemisphere that has channel data.

    The mean itself can fall outside curved regions (CA1's mean lands in CA3), hence the snap to a region voxel.

    Parameters
    ----------
    atlas : iblatlas.atlas.AllenAtlas
    df : pandas.DataFrame
        Channel dataframe with columns x (ml), acronym; only used to pick the hemisphere.
    acronym : str

    Returns
    -------
    ap, ml, dv : float
    """
    idx = np.argwhere(region_mask(atlas, acronym))
    if len(idx) == 0:
        raise ValueError(f"region {acronym!r} not found in the atlas labels")
    points = np.c_[atlas.bc.i2y(idx[:, 0]), atlas.bc.i2x(idx[:, 1]), atlas.bc.i2z(idx[:, 2])]
    dominant_sign = np.sign(df.loc[region_channel_mask(atlas, df, acronym), "x"].median())
    points = points[np.sign(points[:, 1]) == dominant_sign]
    ap, ml, dv = points[np.argmin(np.sum((points - points.mean(axis=0)) ** 2, axis=1))]
    verify_region_at_coordinate(atlas, acronym, np.array([ml, ap, dv]))
    return ap, ml, dv


def slice_coordinate_grid(atlas, mask_slice, axis):
    """Physical (x, y) meshgrids (um) of a displayed 2-D slice (rows DV, columns ML if axis=1 or AP if axis=0)."""
    n_dv, n_other = mask_slice.shape
    y_um = atlas.bc.i2z(np.arange(n_dv)) * 1e6
    x_um = (atlas.bc.i2x if axis == 1 else atlas.bc.i2y)(np.arange(n_other)) * 1e6
    return np.meshgrid(x_um, y_um)


def overlay_region_boundary(ax, atlas, acronym, coordinate, axis, color="red"):
    """Contour of a region on an already-plotted slice (axis 0 sagittal at `coordinate` ml, 1 coronal at ap; meters)."""
    mask_slice = atlas.slice(coordinate, axis=axis, volume=region_mask(atlas, acronym))
    mask_slice = np.moveaxis(mask_slice, 0, 1) if axis == 1 else np.swapaxes(mask_slice, 0, 1)
    x, y = slice_coordinate_grid(atlas, mask_slice, axis)
    ax.contour(x, y, mask_slice.astype(float), levels=[0.5], colors=color, linewidths=1.2)


# ---------------------------------------------------------------------------------------------- probes
def select_probes(atlas, df, regions, ap, ml, dv, n_probes, sort_by="ap"):
    """The `n_probes` probes with channels in *every* region of `regions`, nearest to (ap, ml, dv), sorted spatially.

    Parameters
    ----------
    atlas : iblatlas.atlas.AllenAtlas
    df : pandas.DataFrame
    regions : list of str
    ap, ml, dv : float
        Primary region's centroid (m), used to rank the qualifying probes.
    n_probes : int
    sort_by : {"ap", "ml"}
        Coordinate the returned probes are ordered by.

    Returns
    -------
    list of str
    """
    pid_level = df.index.get_level_values("pid")
    candidate_pids = None
    for acronym in regions:
        pids_with_region = set(pid_level[region_channel_mask(atlas, df, acronym)])
        candidate_pids = pids_with_region if candidate_pids is None else candidate_pids & pids_with_region
    if not candidate_pids:
        raise ValueError(f"no probe has channels in all of {regions!r}")
    df_candidates = df.loc[pid_level.isin(candidate_pids)]
    distance = np.linalg.norm(df_candidates[["x", "y", "z"]].to_numpy() - np.array([ml, ap, dv]), axis=1)
    pids = pd.Series(distance, index=df_candidates.index).groupby(level="pid").min().sort_values().index[:n_probes]
    coords = df.loc[pid_level.isin(pids), ["x", "y"]].groupby(level="pid").mean().loc[pids]
    return coords[{"ap": "y", "ml": "x"}[sort_by]].sort_values().index.tolist()


def alignment_depth(atlas, df_pid, acronym, dv):
    """Reference `axial_um` at which a probe crosses a region: mean depth of its channels labeled `acronym`."""
    in_region = df_pid[region_channel_mask(atlas, df_pid, acronym)]
    if len(in_region):
        return in_region["axial_um"].mean()
    return df_pid.loc[(df_pid["z"] - dv).abs().idxmin(), "axial_um"]  # defensive fallback: DV-nearest channel


def region_boundary_depth(atlas, df_pid, region_a, region_b):
    """`axial_um` of the transition between two regions along one probe (midpoint between their facing channels)."""
    depth_a = df_pid.loc[region_channel_mask(atlas, df_pid, region_a), "axial_um"]
    depth_b = df_pid.loc[region_channel_mask(atlas, df_pid, region_b), "axial_um"]
    if len(depth_a) == 0 or len(depth_b) == 0:
        raise ValueError(f"probe has no channels in both {region_a!r} and {region_b!r}")
    if depth_a.max() < depth_b.min():
        return (depth_a.max() + depth_b.min()) / 2
    if depth_b.max() < depth_a.min():
        return (depth_b.max() + depth_a.min()) / 2
    return (depth_a.mean() + depth_b.mean()) / 2  # regions overlap in depth: midpoint of the centers


def region_depth_span(atlas, df_pid, acronym):
    """(min, max) `axial_um` of the channels labeled `acronym` (or a descendant), None if there are none."""
    depth = df_pid.loc[region_channel_mask(atlas, df_pid, acronym), "axial_um"]
    return None if len(depth) == 0 else (depth.min(), depth.max())


def plot_probe_column(ax, xy, color, ylim=None, width=16, height=40, k=3, roi_spans=()):
    """Rasterize one probe's channels as a colored column, keeping the true (possibly negative) depth range.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    xy : numpy.ndarray
        (n_channels, 2) (lateral_um, depth_um), depth relative to the alignment reference.
    color : numpy.ndarray
        (n_channels, 4) RGBA colors.
    ylim : tuple of float, optional
        Shared (min, max) depth, already divided by `k`. Defaults to this probe's own range.
    width, height : float
        Channel rectangle size in micrometers.
    k : float
        Depth compression factor.
    roi_spans : sequence of (float, float)
        Real-um depth ranges (relative to the reference) outlined with a white rectangle.
    """
    xy = xy.copy()
    xy[:, 1] /= k
    hw, hh = width / 2, height / 2
    xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
    ymin, ymax = (ylim if ylim is not None else (xy[:, 1].min() - hh, xy[:, 1].max() + hh))
    extent = [xmin - hw, xmax + hw, ymin, ymax]
    nx = round(extent[1] - extent[0]) + 1
    ny = round(extent[3] - extent[2]) + 1
    im = np.zeros((ny, nx, 4), dtype=np.float32)
    im[..., 3] = 1
    for a_x, a_y, a_color in zip(xy[:, 0], xy[:, 1], color):
        i0 = max(0, round(a_y - hh - extent[2]))
        i1 = min(ny, round(a_y + hh - extent[2]) + 1)
        j0 = max(0, round(a_x - hw - extent[0]))
        j1 = min(nx, round(a_x + hw - extent[0]) + 1)
        im[i0:i1, j0:j1, :3] = a_color.ravel()[:3]
    ax.imshow(im, extent=extent, origin="lower", aspect="auto")
    ax.set_xlim(extent[0], extent[1])
    ax.set_xticks([])
    ax.set_ylim(extent[2], extent[3])
    for y0, y1 in roi_spans:
        ax.axhspan(y0 / k, y1 / k, fill=False, edgecolor="white", linewidth=1)
    ax.grid(False)
    yticks = np.asarray([t for t in ax.get_yticks() if extent[2] <= t <= extent[3]])  # relabel in real um
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{int(np.round(t * k))}" for t in yticks])


def plot_anatomy_column(ax, atlas_id, depth, regions, ylim, roi_spans=(), k=3):
    """Colored histology strip along a probe's depth, aligned to a `plot_probe_column`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    atlas_id : numpy.ndarray
        Per-channel Allen atlas id (histology alignment).
    depth : numpy.ndarray
        Per-channel depth, offset and compressed like the paired `plot_probe_column`, ie `(axial_um - anchor) / k`.
    regions : iblatlas.regions.BrainRegions
    ylim : tuple of float
        Shared depth range, same units as `depth`.
    roi_spans : sequence of (float, float)
        Real-um depth ranges (relative to the reference) outlined with a white rectangle.
    k : float
        Depth compression factor.
    """
    order = np.argsort(depth)
    brainbox.ephys_plots.plot_brain_regions(
        atlas_id[order], channel_depths=depth[order], brain_regions=regions, ax=ax, label=None
    )
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_ylim(*ylim)
    for y0, y1 in roi_spans:
        ax.axhspan(y0 / k, y1 / k, fill=False, edgecolor="white", linewidth=1)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------------------------------------- helpers
def axes_mm(fig, x, y, w, h):
    """Axes at (x, y, w, h) mm, measured from the figure's top-left corner."""
    return fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H])


def split(start, length, ratios, space):
    """Split `length` mm from `start` into spans proportional to `ratios`, `space` mm apart -> [(start, len)]."""
    unit = (length - space * (len(ratios) - 1)) / sum(ratios)
    starts = start + np.r_[0, np.cumsum(np.array(ratios[:-1]) * unit + space)]
    return [(s, r * unit) for s, r in zip(starts, ratios)]


def panel_label(fig, letter):
    x, y = LAYOUT[letter][:2]
    fig.text((x - 7) / FIG_W, 1 - (y - 1) / FIG_H, letter, fontsize=8, weight="bold", va="top")


def mix_inks(t):
    """Subtractive mix of the three inks on white paper: `t` (..., 3) coverage in [0, 1] -> RGB (..., 3)."""
    return np.prod(1 - t[..., None] * (1 - INK_RGB), axis=-2)


def short_feature(name):
    """Feature name from `LABELS["feature_rename"]`: an exact key wins, otherwise substrings are replaced."""
    if name in LABELS["feature_rename"]:
        return LABELS["feature_rename"][name]
    for old, new in LABELS["feature_rename"].items():
        name = name.replace(old, new)
    return name


def plane_extent(atlas, axis):
    """`imshow` extent (um) of a slice; horizontal slices are (AP rows, ML columns)."""
    return np.r_[atlas.bc.xlim, atlas.bc.ylim[::-1]] * 1e6 if axis == 2 else atlas.extent(axis=axis)


def slice_2d(atlas, volume, coordinate, axis):
    """2-D slice of an (AP, ML, DV[, c]) volume oriented for `imshow(extent=plane_extent(...))`."""
    if axis == 1:
        return np.swapaxes(volume[atlas.bc.y2i(coordinate)], 0, 1)
    if axis == 0:
        return np.swapaxes(volume[:, atlas.bc.x2i(coordinate)], 0, 1)
    return volume[:, :, atlas.bc.z2i(coordinate)]


def show_slice(ax, atlas, image, axis, **kwargs):
    extent = plane_extent(atlas, axis)
    im = ax.imshow(image, extent=extent, interpolation="bilinear", **kwargs)
    ax.set_xlim(extent[:2]), ax.set_ylim(extent[2:]), ax.set_aspect("equal"), ax.axis("off")
    return im


def load_slice_outlines(slice_name, mapping=OUTLINE_MAPPING):
    """iblatlas' vectorised 10 um region outlines of one slice orientation, as `iblatlas.plots.load_slice_files` gives them.

    iblatlas 1.3.1 asks the public bucket for atlas/{slice}_{mapping}_paths.npy (e.g. coronal_Allen_paths.npy), but the
    bucket's keys are lower case (coronal_allen_paths.npy) and it has no horizontal_allen_paths.npy: the Allen outlines
    of all three orientations are atlas/{slice}_paths.npy. This fetches the file under its bucket name, once, into the
    iblatlas cache folder that `load_slice_files` uses.
    """
    mapping = mapping.lower()
    name = f"{slice_name}_paths.npy" if mapping == "allen" else f"{slice_name}_{mapping}_paths.npy"
    path = iblatlas.atlas.AllenAtlas._get_cache_dir() / "svg" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        one.remote.aws.s3_download_file(f"atlas/{name}", path)
    return np.load(path, allow_pickle=True)


def vector_region_paths(coordinate, axis, mapping=OUTLINE_MAPPING):
    """Smooth outlines (`mapping` parcellation) from iblatlas' vectorised 10 um slices -> [(BrainRegions index, Path in um)]."""
    bc = iblatlas.atlas.get_bc(res_um=10)
    i_plane = {0: bc.x2i, 1: bc.y2i, 2: bc.z2i}[axis](coordinate)
    slice_name = {0: "sagittal", 1: "coronal", 2: "horizontal"}[axis]
    # stored vertices are (horizontal, vertical) 10 um voxel indices of the displayed slice
    (h0, dh), (v0, dv) = {0: ((bc.y0, bc.dy), (bc.z0, bc.dz)), 1: ((bc.x0, bc.dx), (bc.z0, bc.dz)),
                          2: ((bc.x0, bc.dx), (bc.y0, bc.dy))}[axis]
    paths = []
    for reg in load_slice_outlines(slice_name, mapping).item().get(str(int(i_plane))):
        coords = reg["coordsReg"]
        if len(coords) == 0 or (isinstance(coords, dict) and len(coords["x"]) < 3):  # empty / degenerate outline
            continue
        if isinstance(coords, (list, tuple)):  # polygon with holes
            xy, codes = iblatlas.plots.coords_for_poly_hole(coords)
        else:
            xy, codes = np.c_[coords["x"], coords["y"]], None
        xy = np.c_[h0 + xy[:, 0] * dh, v0 + xy[:, 1] * dv] * 1e6
        paths.append((reg["thisID"], matplotlib.path.Path(xy, codes, closed=codes is None)))
    return paths


# ---------------------------------------------------------------------------------------------- panels
def plot_atlas(fig, atlas, pca, edge_sigma=2):  # edge_sigma in voxels
    """Panel a: Allen colours / PC1-3 subtractive colours / Mahalanobis gradient (triangle key: `plot_pc_key`)."""
    pcs, valid = pca["pcs"], pca["valid"]
    # low on every PC = white paper, PC1/2/3 add cyan/magenta/yellow ink
    lo, hi = np.nanpercentile(pcs[valid][:, :3], [2, 98], axis=0)
    cmy = mix_inks(np.nan_to_num(np.clip((pcs[..., :3] - lo) / (hi - lo), 0, 1)))
    cmy[~valid] = 1
    # local Mahalanobis gradient after a light (normalized, NaN-aware) smoothing that removes the
    # volume's blocky interpolation grid; voxels touching the mask edge are artefacts and dropped
    res_um = pca["res_um"]
    edges = ephysatlas.edges.edge_strength(pcs, valid, res_um, sigma_um=edge_sigma * res_um) * res_um / 1e3
    vmax_edges = np.nanpercentile(edges, 99)
    brain_regions = iblatlas.regions.BrainRegions()

    x, y, w, h = LAYOUT["a"]
    aspects = [np.ptp(plane_extent(atlas, axis)[:2]) / np.ptp(plane_extent(atlas, axis)[2:]) for axis, *_ in PLANES]
    cols = split(x, w, aspects + [0.3], space=2)  # last column: edges colorbar
    rows = split(y, h, [1, 1, 1], space=2)
    for (axis, coordinate, name), (cx, cw) in zip(PLANES, cols):
        paths = vector_region_paths(coordinate, axis)
        ax = axes_mm(fig, cx, rows[0][0], cw, rows[0][1])
        show_slice(ax, atlas, np.ones((2, 2, 3)), axis)  # blank canvas with the right extent
        for reg_id, path in paths:  # fiber tracts / unassigned voxels are "root": Allen fiber-tract grey
            fill = "0.85" if brain_regions.acronym[reg_id] in ("root", "void") else brain_regions.rgb[reg_id] / 255
            ax.add_patch(matplotlib.patches.PathPatch(path, facecolor=fill, edgecolor="white", linewidth=0.25))
        ax.set_title(LABELS["plane_title"].format(name=name, coordinate=coordinate * 1e3))
        ax = axes_mm(fig, cx, rows[1][0], cw, rows[1][1])
        show_slice(ax, atlas, slice_2d(atlas, cmy, coordinate, axis), axis)
        for _, path in paths:
            ax.add_patch(matplotlib.patches.PathPatch(path, fc="none", ec="0.25", lw=0.2, alpha=0.6))
        ax = axes_mm(fig, cx, rows[2][0], cw, rows[2][1])
        im = show_slice(ax, atlas, slice_2d(atlas, edges, coordinate, axis), axis, cmap="bone", vmin=0, vmax=vmax_edges)
    for (ry, rh), label in zip(rows, LABELS["rows"]):
        fig.text((x - 2) / FIG_W, 1 - (ry + rh / 2) / FIG_H, label, rotation=90, ha="right", va="center")

    kx, _ = cols[-1]
    cax = axes_mm(fig, kx + 1, rows[2][0] + 3, 2, rows[2][1] - 6)
    fig.colorbar(im, cax=cax, label=LABELS["edges_colorbar"])


def plot_pc_key(fig, pca):
    """Triangle key of panel a: barycentric mix of the three PC inks, each vertex with its PC's top loadings."""
    ax = axes_mm(fig, *LAYOUT["key"])
    vertices = np.array([[0.5, np.sqrt(3) / 2], [0, 0], [1, 0]])
    gx, gy = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, np.sqrt(3) / 2, 300))
    t = np.linalg.solve(np.c_[vertices[0] - vertices[2], vertices[1] - vertices[2]],
                        np.c_[gx.ravel(), gy.ravel()].T - vertices[2][:, None])
    bary = np.c_[t[0], t[1], 1 - t[0] - t[1]]
    key = np.c_[mix_inks(np.clip(bary, 0, 1)), np.all(bary >= 0, axis=1)].reshape(300, 300, 4)
    ax.imshow(key, extent=[0, 1, 0, np.sqrt(3) / 2], origin="lower", interpolation="bilinear")
    ax.add_patch(matplotlib.patches.Polygon(vertices, fill=False, edgecolor="0.3", linewidth=0.5))
    for c, (tx, ty, ha, va) in enumerate([(0.5, 0.95, "center", "bottom"), (0, -0.07, "center", "top"),
                                          (1, -0.07, "center", "top")]):
        top = pca["loadings"].iloc[c].sort_values(key=np.abs, ascending=False).head(3)
        text = [LABELS["pc_title"].format(n=c + 1, pct=100 * pca["explained"][c])] + [
            LABELS["pc_feature"].format(sign="+" if v > 0 else "-", feature=short_feature(f)) for f, v in top.items()
        ]
        ax.text(tx, ty, "\n".join(text), ha=ha, va=va, fontsize=5.5)
    ax.set_xlim(-0.35, 1.35), ax.set_ylim(-0.55, 1.4), ax.set_aspect("equal"), ax.axis("off")


def plot_landmark(fig, letter, atlas, df, df_sel, k=3):
    """Panels c, d: sagittal feature slice with probe trajectories, and the probes sorted by AP.

    The slice and the probe selection / order come from `df_sel` (original coordinates) so they do not change with the
    re-alignment; trajectories, depths and anatomy come from `df`.
    """
    regions, feature, n_probes = LANDMARKS[letter]
    x, y, w, h = LAYOUT[letter]
    ap, ml, dv = region_centroid(atlas, df_sel, regions[0])
    vol = load_feature_volume(feature)
    # one norm for slice and probes, spanning both percentile ranges
    lo, hi = np.nanpercentile(vol, [5, 95]), np.nanpercentile(df[feature], [5, 95])
    norm = matplotlib.colors.Normalize(min(lo[0], hi[0]), max(lo[1], hi[1]))
    cmap = matplotlib.colormaps["berlin"]
    pids = select_probes(atlas, df_sel, regions, ap, ml, dv, n_probes, sort_by="ap")

    aspect = np.ptp(plane_extent(atlas, 0)[:2]) / np.ptp(plane_extent(atlas, 0)[2:])
    px, pw = x + SLICE_W + 12, w - SLICE_W - 12
    ax = axes_mm(fig, x, y, SLICE_W, SLICE_W / aspect)
    show_slice(ax, atlas, slice_2d(atlas, vol, ml, 0), 0, cmap=cmap, norm=norm)
    overlay_region_boundary(ax, atlas, regions, ml, axis=0, color="white")
    for pid in pids:  # trajectories projected on the slice
        traj = df.loc[pid][["y", "z"]].to_numpy() * 1e6
        ax.plot(traj[:, 0], traj[:, 1], color="white", lw=0.4)
    ax.set_title(LABELS["landmark_title"].format(regions=" / ".join(regions), feature=short_feature(feature), ml=ml * 1e3))

    depths, spans = {}, {}
    for pid in pids:
        df_pid = df.loc[pid].sort_values("axial_um")
        try:
            anchor = (region_boundary_depth(atlas, df_pid, *regions) if len(regions) == 2
                      else alignment_depth(atlas, df_pid, regions[0], dv))
        except ValueError:  # a re-aligned probe may no longer cross both regions: anchor on its released boundary
            print(f"{pid}: re-aligned probe does not cross {regions}, anchored on its released coordinates")
            anchor = region_boundary_depth(atlas, df_sel.loc[pid], *regions)
        depths[pid] = (df_pid, df_pid["axial_um"].to_numpy() - anchor)
        spans[pid] = [(s[0] - anchor, s[1] - anchor) for r in regions
                      if (s := region_depth_span(atlas, df_pid, r)) is not None]
    union = (min(d.min() for _, d in depths.values()) / k - 20, max(d.max() for _, d in depths.values()) / k + 20)
    for i, ((cx, cw), pid) in enumerate(zip(split(px, pw, [1] * len(pids), space=1), pids)):
        df_pid, depth = depths[pid]
        (fx, fw), (ax_, aw) = split(cx, cw, [2, 1], space=0.2)
        ax = axes_mm(fig, fx, y, fw, h)
        own = (depth.min() / k - 20, depth.max() / k + 20)  # no black padding beyond the channels
        plot_probe_column(ax, np.c_[df_pid["lateral_um"], depth], cmap(norm(df_pid[feature].to_numpy())),
                          ylim=own, k=k, roi_spans=spans[pid])
        ticks = np.arange(-4000, 4001, 1000)
        ax.set_yticks(ticks / k, [f"{t}" for t in ticks] if i == 0 else [])
        ax.set_ylim(union)
        if i == 0:
            ax.set_ylabel(LABELS["landmark_depth"].format(
                regions="/".join(regions), boundary=LABELS["landmark_boundary"] if len(regions) == 2 else ""))
        else:
            ax.tick_params(left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax = axes_mm(fig, ax_, y, aw, h)
        plot_anatomy_column(ax, df_pid["atlas_id"].to_numpy(), depth / k, atlas.regions, union, spans[pid], k=k)
        ax.set_yticks([])
    fig.text((px + pw / 2) / FIG_W, 1 - (y - 1.5) / FIG_H, LABELS["landmark_ap"], ha="center", va="bottom")
    cax = axes_mm(fig, x + SLICE_W * 0.2, y + SLICE_W / aspect + 6, SLICE_W * 0.6, 1.5)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=short_feature(feature), orientation="horizontal")
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    scale = DISPLAY_SCALE.get(feature, 1)
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * scale:g}"))


def crossplot_data(atlas, df, pca):
    """Whitened PC1-3 of each channel and of the volume at the channel location -> (pc_vol, pc_chan), (n, 3) each."""
    i_ml, i_ap, i_dv = atlas.bc.xyz2i(df[["x", "y", "z"]].to_numpy(), mode="clip").T
    pc_vol = pca["pcs"][i_ap, i_ml, i_dv, :3]  # NaN where the volume has no valid voxel
    pc_chan = pca["project"](df[pca["feature_names"]].to_numpy())[:, :3]
    ok = np.all(np.isfinite(pc_vol) & np.isfinite(pc_chan), axis=1)
    return pc_vol[ok], pc_chan[ok]


def plot_crossplot(fig, atlas, df, pca, lim=4):
    """Panel b: PC1-3 of each channel vs PC1-3 of the volume at the channel location."""
    pc_vol, pc_chan = crossplot_data(atlas, df, pca)
    ax = axes_mm(fig, *LAYOUT["b"])
    hdr_crossplot(ax, pc_vol, pc_chan, lim, title=LABELS["cross_title"].format(n=len(pc_vol)))


# ---------------------------------------------------------------------------------------------- panel b
def density_2d(x, y, lim, bins=120, sigma=1.5):
    """Smoothed 2-D histogram of (x, y) on [-lim, lim]^2, returned as (rows = y, columns = x)."""
    h, _, _ = np.histogram2d(x, y, bins=bins, range=[[-lim, lim]] * 2)
    return scipy.ndimage.gaussian_filter(h, sigma).T


def hdr_levels(density, fractions):
    """Density thresholds whose super-level sets hold each `fraction` of the total mass (highest-density regions)."""
    flat = np.sort(density.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    return [flat[np.searchsorted(cum, f)] for f in fractions][::-1]  # ascending, as `contour` wants


def crossplot_axes(ax, lim):
    """Cosmetics of the cross-plot; the identity line is the reference for a perfect fit."""
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[-lim, 0, lim], yticks=[-lim, 0, lim],
           xlabel=LABELS["cross_x"], ylabel=LABELS["cross_y"])
    ax.plot([-lim, lim], [-lim, lim], color="0.5", lw=0.5, ls="--", zorder=1)


def hdr_crossplot(ax, pc_vol, pc_chan, lim, title=""):
    """Pooled density image + 50/90% highest-density regions, with the identity line as reference.

    The pooled correlation and RMSE (all three PCs together) are printed in the bottom-right corner.
    """
    x, y = pc_vol.ravel(), pc_chan.ravel()
    d = density_2d(x, y, lim, bins=160)
    g = np.linspace(-lim, lim, d.shape[1])
    ax.imshow(np.sqrt(d), extent=[-lim, lim, -lim, lim], origin="lower", cmap="Greys", vmax=np.sqrt(d.max()) * 1.1)
    ax.contour(g, g, d, levels=hdr_levels(d, [0.5, 0.9]), colors="0.35", linewidths=[0.8, 0.5], zorder=3)
    crossplot_axes(ax, lim)
    ax.text(lim - 0.2, -lim + 0.3, f"r = {np.corrcoef(x, y)[0, 1]:.2f}\nRMSE = {np.sqrt(np.mean((y - x) ** 2)):.2f}",
            color="0.15", fontsize=5, ha="right", va="bottom", zorder=4)
    ax.set_title(title, fontsize=6)


# ---------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--coordinates", choices=("released", "realigned"), default="released",
                        help="channel coordinates of the probes (see the module docstring)")
    args = parser.parse_args()
    download_data()
    ibl_style.style.figure_style()
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    df_sel = load_channel_dataframe()
    df = load_channel_dataframe(realigned=True) if args.coordinates == "realigned" else df_sel
    pca = ephysatlas.edges.load_whitened_pcs(VOLUME_FILE, atlas)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for show_crossplot in CROSSPLOT_VARIANTS:
        fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))
        plot_atlas(fig, atlas, pca)
        plot_pc_key(fig, pca)
        for letter in LANDMARKS:
            plot_landmark(fig, letter, atlas, df, df_sel)
        if show_crossplot:
            plot_crossplot(fig, atlas, df, pca)
        for letter in ("a", "b", "c", "d") if show_crossplot else ("a", "c", "d"):  # letters of c, d are kept as is
            panel_label(fig, letter)
        suffix = ("_realigned" if args.coordinates == "realigned" else "") + ("" if show_crossplot else "_no-panel-b")
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES_DIR.joinpath(f"{Path(__file__).stem}{suffix}.{ext}"), dpi=300)
        plt.close(fig)
