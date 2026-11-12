# The channel interpolation figure: Ephys Atlas interpolation summary
# Loads the vintage-tagged channel model from the Hugging Face Hub.
#
# Key changes:
#   1. Loads the released channel model, PCA volumes, split manifest, feature
#      ordering, and preprocessing statistics from the Hugging Face release.
#   2. Evaluation uses the exact test PIDs stored with the released vintage.
#   3. Panel d compares the interpolation methods per feature group (LF green, AP purple,
#      waveform blue): each method's held-out R², and the complete model minus each method on
#      the same test channels, on all of them and on the sparsely sampled ones, with 95%
#      intervals over resamples of the test mice (scripts/interpolation_evaluation/paired.py).
#
# The rest of the layout is intentionally kept close to the
# previous implementation.

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from iblatlas.atlas import AllenAtlas
from ephysatlas.hemispheres import MIDLINE_X
from scipy.spatial import cKDTree

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephysatlas.spatial_encoder.utils import (
    AtlasPCAConfig,
    ContextAtlasManager,
    LoadInsertionData,
    build_channels_plus_emptyvoxels_with_neighbors,
    FEATURE_GROUPS,
    FEATURE_LIST,
    get_device,
)

from _panel_labels import panel_label, place_panel_labels
import _interpolation_scores as interpolation_scores

# Models are loaded from the Hugging Face Hub through the shared figure helpers (a sibling module).
from _release import (
    release_excluded_pids,
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_TAG,
    VINTAGE,
    channel_release,
    check_features,
    data_dir as DATA_DIR,
    draw_atlas_slice,
    figures_dir as FIGURES_DIR,
)


# =============================================================================
# Feature groups
# =============================================================================

# These groups are defined by feature NAME, not array slices. This avoids
# silently changing the plotted group means if FEATURE_LIST ordering changes.
# They are the channel-level model's own feature groups (ephysatlas.spatial_encoder.utils):
#
# LF = channel-level LF / PSD / CSD / residual / aperiodic features and cor_ratio.
# AP = AP-band RMS, spike-detection amplitude statistics and spike count.
# Waveform = spike waveform-shape features.
LF_FEATURES = tuple(FEATURE_GROUPS["lf"])

AP_FEATURES = tuple(FEATURE_GROUPS["ap"])

SPIKE_FEATURES = tuple(FEATURE_GROUPS["waveform"])

# Figure height (inches); the width is the double column of the journal.
FIG_HEIGHT_IN = 11.0

# Panel a titles: what each map is and where it comes from (one line per row of the title).
PANEL_A_TITLES = (
    "Sparse electrophysiological\nmeasurements\n(International Brain Laboratory)",
    "Cellular densities\n(Allen Brain Cell Atlas)",
    "Molecular densities\n(Allen Gene\nExpression Atlas)",
    "Dense\nelectrophysiological atlas",
)

# User-requested feature-group colors (panel d):
GROUP_COLORS = {
    "LF": "#1b5e20",     # green
    "AP": "#7b1fa2",     # purple
    "Waveform": "#1565c0",  # blue
}


# =============================================================================
# Release loading
# =============================================================================

def load_channel_release(
    *,
    vintage: str,
    device: torch.device,
    hf_repo_id: Optional[str],
    hf_token: Optional[str] = None,
):
    """
    Load a released Ephys Atlas channel model from the Hugging Face Hub (``hf_repo_id`` at
    revision ``vintage``, or a local release directory), verifying checksums and feature order.

    Returns a dictionary containing the model plus the frozen release artifacts
    needed to rebuild the exact evaluation data.
    """
    release = channel_release(hf_repo_id, CHANNEL_MODEL_TAG, device=device)
    check_features(release.features, FEATURE_LIST)

    print(f"[channel_interpolation] loaded release vintage={vintage}")
    print(f"[channel_interpolation] release directory: {release.dir}")

    return {
        "release_dir": release.dir,
        "context_dir": release.context_dir,
        "features": release.features,
        "config": release.config,
        "split_manifest": release.split,
        "preprocessing_stats": release.stats,
        "model": release.model,
        "encoder": release.wrapper,
    }


# =============================================================================
# Figure-specific helpers
# =============================================================================

def _context_pc_images(context_manager, slice_xyz_um, rid_mask, shape):
    pack = context_manager.sample_context_numpy_m(
        slice_xyz_um.astype(np.float32) / 1e6,
        mode="clip",
    )
    cell = np.full(shape, np.nan, dtype=float)
    gene = np.full(shape, np.nan, dtype=float)
    cell[rid_mask] = pack["cell_pc"][:, 0]
    gene[rid_mask] = pack["gene_pc"][:, 0]
    return cell, gene


def _region_mean_image(
    train_xyz_m,
    train_y,
    query_xyz_um,
    rid_mask,
    shape,
    brain_atlas,
    fidx,
):
    train_rid = brain_atlas.get_labels(train_xyz_m, mapping="Cosmos", mode="clip")
    query_rid = brain_atlas.get_labels(query_xyz_um / 1e6, mapping="Cosmos", mode="clip")

    global_mean = np.nanmean(train_y[:, fidx])
    means = {}
    for rid in np.unique(train_rid):
        m = train_rid == rid
        vals = train_y[m, fidx]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            means[int(rid)] = float(vals.mean())

    pred = np.array(
        [means.get(int(rid), global_mean) for rid in query_rid],
        dtype=float,
    )
    img = np.full(shape, np.nan)
    img[rid_mask] = pred
    return img


def _draw_symbol(ax, symbol, fontsize=12):
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        symbol,
        ha="center",
        va="center",
        color="black",
        fontsize=fontsize,
        fontweight="bold",
    )


def _draw_empty_vector(ax, xy, width, height, color, n=7, lw=1.0):
    x0, y0 = xy
    cell_w = width / n
    for i in range(n):
        ax.add_patch(
            Rectangle(
                (x0 + i * cell_w, y0),
                cell_w,
                height,
                transform=ax.transAxes,
                facecolor="none",
                edgecolor=color,
                lw=lw,
            )
        )


def _draw_empty_matrix(ax, xy, width, height, color, rows=4, cols=7, lw=0.8):
    x0, y0 = xy
    cw, ch = width / cols, height / rows
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(
                Rectangle(
                    (x0 + c * cw, y0 + r * ch),
                    cw,
                    ch,
                    transform=ax.transAxes,
                    facecolor="none",
                    edgecolor=color,
                    lw=lw,
                )
            )


# Panel d: the methods (Figure S3 and the interpolation-methods table compare more), and the x range
# of both columns of differences (one scale, so that the two compare).
PANEL_D_METHODS = (
    "Region mean baseline",
    "Smoothing: one width chosen on validation (300 µm)",
    "Smoothing: adaptive width, chosen on validation",
    "Ridge regression",
    interpolation_scores.MODEL,
)
PANEL_D_DIFF_XLIM = (-0.1, 0.3)


def _plot_panel_d(axes):
    """Panel d: one row per feature group (LF, AP, waveform) and three columns that share the
    methods: the held-out R² of every method on all test channels; the complete model minus each
    method on the same channels; the same on the sparsely sampled test channels (at most
    ``SPARSE_MAX`` training insertions within 500 µm). Lines, 95% intervals over 10,000 resamples of
    the test mice (scripts/interpolation_evaluation, paired/paired.csv). The values are not printed
    (too dense); the text quotes them, and the interpolation-methods table lists them."""
    colors = {"lf": GROUP_COLORS["LF"], "ap": GROUP_COLORS["AP"], "waveform": GROUP_COLORS["Waveform"]}
    every, sparse = interpolation_scores.draw_paired_grid(axes, colors, methods=PANEL_D_METHODS, r2_xmax=0.6,
                                                          diff_xlim=PANEL_D_DIFF_XLIM, values=False)
    for row, g in zip(axes, interpolation_scores.GROUPS):
        row[0].set_title(interpolation_scores.GROUP_TITLES[g], loc="left", pad=2)
        for ax in row[1:]:
            ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3])
            ax.set_xticklabels(["−0.1", "0", "0.1", "0.2", "0.3"])
    for row in axes[:-1]:
        for ax in row:
            ax.tick_params(labelbottom=False)
    n_all, n_sparse = int(every["test_channels"].iloc[0]), int(sparse["test_channels"].iloc[0])
    axes[0][1].set_title(f"All test channels ({n_all:,})", fontsize=7, pad=2)
    axes[0][2].set_title(f"Sparsely sampled test channels ({n_sparse:,}), with at\n"
                         f"most {interpolation_scores.SPARSE_MAX} training insertions within 500 µm",
                         fontsize=7, pad=2)
    axes[-1][0].set_xlabel(r"Held-out $R^2$ (all test channels)")
    for ax in axes[-1][1:]:
        ax.set_xlabel(rf"{interpolation_scores.MODEL_NAME}, both minus method ($R^2$)")
    return every, sparse


def plot_ephys_atlas_interpolation_summary(
    *,
    ephys,
    probe_positions,
    feature_list,
    predict_fn,
    context_manager,
    train_xyz_m,
    train_ephys,
    r2,
    train_pid=None,
    brain_atlas=None,
    coord_um=-1200,
    voxel_size_um=200,
    slice_thickness_um=200,
    observed_slice_thickness_um=200,
    features=("psd_delta", "rms_ap", "spike_width_secs"),
    feature_titles=(
        r"PSD delta [dB rel. $V^2$/Hz]",
        "RMS AP [dB rel. V]",
        "Spike width [ms]",
    ),
    feature_scales=None,
    cmap="inferno",
    neighbor_radius_um=500,
    n_neighbors=8,
    seed=0,
    save_path=None,
    dpi=600,
):
    figure_style()

    brain_atlas = AllenAtlas() if brain_atlas is None else brain_atlas
    feature_scales = feature_scales or {
        "psd_delta": 1.0,
        "rms_ap": 1.0,
        "spike_width_secs": 1e3,  # seconds -> ms
    }

    ephys = np.asarray(ephys)
    probe_positions_um = _to_um(probe_positions)

    # ------------------------------------------------------------------
    # Build coronal slice
    # ------------------------------------------------------------------
    grid = _build_coronal_slice_grid(
        brain_atlas=brain_atlas,
        coord_um=coord_um,
        voxel_size_um=voxel_size_um,
        slice_thickness_um=slice_thickness_um,
    )

    x_grid = grid["x_grid"]
    z_grid = grid["z_grid"]
    rid_mask = grid["rid_mask"]
    slice_xyz_um = grid["slice_xyz_um"]
    coord_um_actual = grid["coord_um_actual"]

    pred = np.asarray(predict_fn(slice_xyz_um))
    feat_indices = [
        feature_list.index(feature)
        for feature in features
    ]

    pred_imgs = []
    obs_imgs = []
    baseline_imgs = []

    for feature, fidx in zip(features, feat_indices):
        scale = feature_scales.get(feature, 1.0)

        pred_img = np.full(rid_mask.shape, np.nan)
        pred_img[rid_mask] = pred[:, fidx] * scale
        pred_imgs.append(pred_img)

        obs_imgs.append(
            _observed_voxel_average_image(
                ephys=ephys,
                probe_positions_um=probe_positions_um,
                feature_list=feature_list,
                feature=feature,
                x_grid=x_grid,
                z_grid=z_grid,
                coord_um_actual=coord_um_actual,
                observed_slice_thickness_um=observed_slice_thickness_um,
            )
            * scale
        )

        baseline_imgs.append(
            _region_mean_image(
                np.asarray(train_xyz_m),
                np.asarray(train_ephys),
                slice_xyz_um,
                rid_mask,
                rid_mask.shape,
                brain_atlas,
                fidx,
            )
            * scale
        )

    merfish_img, agea_img = _context_pc_images(
        context_manager,
        slice_xyz_um,
        rid_mask,
        rid_mask.shape,
    )

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], FIG_HEIGHT_IN)

    outer = fig.add_gridspec(
        4,
        1,
        height_ratios=[1.05, 1.5, 2.6, 2.15],
        hspace=0.27,
    )

    # ------------------------------------------------------------------
    # Panel a
    # ------------------------------------------------------------------
    gs = GridSpecFromSubplotSpec(
        1,
        7,
        subplot_spec=outer[0],
        width_ratios=[1, 0.08, 1, 0.08, 1, 0.12, 1],
        wspace=0.015,
    )
    a_axes = [
        fig.add_subplot(gs[0, i])
        for i in range(7)
    ]

    rms_vals = np.concatenate(
        [
            obs_imgs[1][np.isfinite(obs_imgs[1])],
            pred_imgs[1][np.isfinite(pred_imgs[1])],
        ]
    )
    rvmin, rvmax = _safe_percentile_limits(rms_vals)

    _draw_slice_heatmap(
        fig=fig,
        brain_atlas=brain_atlas,
        ax=a_axes[0],
        img=obs_imgs[1],
        x_grid=x_grid,
        z_grid=z_grid,
        coord_um_actual=coord_um_actual,
        voxel_size_um=voxel_size_um,
        title=PANEL_A_TITLES[0],
        cmap=cmap,
        vmin=rvmin,
        vmax=rvmax,
    )

    _draw_symbol(a_axes[1], "+")

    vmin, vmax = _safe_percentile_limits(merfish_img)
    _draw_slice_heatmap(
        fig=fig,
        brain_atlas=brain_atlas,
        ax=a_axes[2],
        img=merfish_img,
        x_grid=x_grid,
        z_grid=z_grid,
        coord_um_actual=coord_um_actual,
        voxel_size_um=voxel_size_um,
        title=PANEL_A_TITLES[1],
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )

    _draw_symbol(a_axes[3], "+")

    vmin, vmax = _safe_percentile_limits(agea_img)
    _draw_slice_heatmap(
        fig=fig,
        brain_atlas=brain_atlas,
        ax=a_axes[4],
        img=agea_img,
        x_grid=x_grid,
        z_grid=z_grid,
        coord_um_actual=coord_um_actual,
        voxel_size_um=voxel_size_um,
        title=PANEL_A_TITLES[2],
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )

    _draw_symbol(a_axes[5], "→", fontsize=16)

    _draw_slice_heatmap(
        fig=fig,
        brain_atlas=brain_atlas,
        ax=a_axes[6],
        img=pred_imgs[1],
        x_grid=x_grid,
        z_grid=z_grid,
        coord_um_actual=coord_um_actual,
        voxel_size_um=voxel_size_um,
        title=PANEL_A_TITLES[3],
        cmap=cmap,
        vmin=rvmin,
        vmax=rvmax,
    )

    panel_label(a_axes[0], "a")

    # ------------------------------------------------------------------
    # Panel b
    # ------------------------------------------------------------------
    gs = GridSpecFromSubplotSpec(
        1,
        5,
        subplot_spec=outer[1],
        width_ratios=[1.45, 0.86, 0.16, 0.72, 0.92],
        wspace=0.10,
    )

    ax_slice, ax_in, ax_arr, ax_model, ax_out = [
        fig.add_subplot(gs[0, i])
        for i in range(5)
    ]

    bank_xyz_um = np.asarray(train_xyz_m, dtype=float) * 1e6
    bank_pid = np.asarray(train_pid).astype(str)
    query = pick_query_voxel(bank_xyz_um, bank_pid, brain_atlas, coord_um=coord_um,
                             n_neighbors=n_neighbors, neighbor_radius_um=neighbor_radius_um, seed=seed)
    draw_query_neighborhood(
        ax=ax_slice,
        query=query,
        bank_xyz_um=bank_xyz_um,
        bank_pid=bank_pid,
        brain_atlas=brain_atlas,
        neighbor_radius_um=neighbor_radius_um,
        voxel_size_um=voxel_size_um,
    )

    ax_in.axis("off")
    ax_in.text(
        0.5,
        0.78,
        "Molecular/cellular PCs\nat the query voxel",
        ha="center",
        va="center",
        color="red",
    )
    _draw_empty_vector(
        ax_in,
        (0.17, 0.61),
        0.66,
        0.10,
        "red",
    )

    ax_in.text(
        0.5,
        0.43,
        "Recorded ephys of the\nneighboring channels",
        ha="center",
        va="center",
        color="green",
    )
    _draw_empty_matrix(
        ax_in,
        (0.16, 0.10),
        0.68,
        0.20,
        "green",
    )

    ax_arr.axis("off")

    ax_model.axis("off")
    ax_model.add_patch(
        Rectangle(
            (0.06, 0.28),
            0.88,
            0.44,
            transform=ax_model.transAxes,
            facecolor="black",
        )
    )
    ax_model.text(
        0.5,
        0.5,
        "Context-conditioned\nneural network",
        color="white",
        ha="center",
        va="center",
    )

    ax_out.axis("off")
    ax_out.text(
        0.64,
        0.72,
        "Predicted ephys\nat the query voxel",
        ha="center",
        va="center",
        color="red",
    )

    for y_src, y_dst in (
        (0.70, 0.60),
        (0.30, 0.40),
    ):
        fig.add_artist(
            ConnectionPatch(
                xyA=(0.92, y_src),
                coordsA=ax_in.transAxes,
                xyB=(0.06, y_dst),
                coordsB=ax_model.transAxes,
                arrowstyle="->",
                lw=1.25,
                color="black",
                mutation_scale=10,
            )
        )

    fig.add_artist(
        ConnectionPatch(
            xyA=(0.94, 0.50),
            coordsA=ax_model.transAxes,
            xyB=(0.30, 0.50),
            coordsB=ax_out.transAxes,
            arrowstyle="->",
            lw=1.25,
            color="black",
            mutation_scale=10,
        )
    )

    _draw_empty_vector(
        ax_out,
        (0.38, 0.42),
        0.52,
        0.10,
        "red",
    )

    panel_label(ax_slice, "b")

    # ------------------------------------------------------------------
    # Panel c
    # ------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(
        len(features),
        4,
        subplot_spec=outer[2],
        width_ratios=[1, 1, 1, 0.045],
        hspace=0.04,
        wspace=0.025,
    )

    col_titles = [
        "Observed data",
        "Region mean baseline",
        "Context-conditioned neural network",
    ]

    for i, (feat_title, imgs) in enumerate(
            zip(
                feature_titles,
                zip(
                    obs_imgs,
                    baseline_imgs,
                    pred_imgs,
                ),
            )
    ):
        finite_arrays = [
            img[np.isfinite(img)]
            for img in imgs
            if np.isfinite(img).any()
        ]

        vals = np.concatenate(finite_arrays)
        vmin, vmax = _safe_percentile_limits(vals)

        last_im = None

        for j, img in enumerate(imgs):
            ax = fig.add_subplot(
                gs_c[i, j]
            )

            last_im = _draw_slice_heatmap(
                fig=fig,
                brain_atlas=brain_atlas,
                ax=ax,
                img=img,
                x_grid=x_grid,
                z_grid=z_grid,
                coord_um_actual=coord_um_actual,
                voxel_size_um=voxel_size_um,
                title=col_titles[j] if i == 0 else "",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )

            if i == 0:
                ax.set_title(
                    col_titles[j],
                    pad=1.0,
                )

            if j == 0:
                ax.text(
                    -0.035,
                    0.5,
                    feat_title,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                )

                if i == 0:
                    panel_label(
                        ax,
                        "c",
                    )

        cax = fig.add_subplot(
            gs_c[i, 3]
        )

        cb = fig.colorbar(
            last_im,
            cax=cax,
        )

        cb.ax.tick_params(
            length=2,
            pad=1,
        )

    # ------------------------------------------------------------------
    # Panel d
    # ------------------------------------------------------------------
    # One row per feature group: the R², and the paired differences on all and on the sparsely
    # sampled test channels (paired/paired.csv of scripts/interpolation_evaluation).
    gs_d = GridSpecFromSubplotSpec(
        3,
        3,
        subplot_spec=outer[3],
        wspace=0.17,
        hspace=0.32,
    )
    d_axes = [[fig.add_subplot(gs_d[i, j]) for j in range(3)] for i in range(3)]
    every, sparse = _plot_panel_d(d_axes)
    panel_label([ax for row in d_axes for ax in row], "d")
    print("[channel_interpolation panel d] held-out R²; model minus method [95% interval over test mice], "
          "all | sparsely sampled test channels:")
    sp = sparse.set_index(["method", "group"])
    for (method, group), r in every.set_index(["method", "group"]).iterrows():
        if group == "all" or method == interpolation_scores.MODEL or method not in PANEL_D_METHODS:
            continue
        s = sp.loc[(method, group)]
        print(f"  {method}, {group}: R2 {r.r2:.3f} [{r.r2_lo:.3f}, {r.r2_hi:.3f}]; "
              f"{r.model_minus_method:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | "
              f"{s.model_minus_method:+.3f} [{s.diff_lo:+.3f}, {s.diff_hi:+.3f}]")

    fig.subplots_adjust(
        left=0.035,
        right=0.985,
        top=0.985,
        bottom=0.055,
    )
    place_panel_labels(fig)

    if save_path is not None:
        save_path = Path(save_path)

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            save_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        # A PNG copy to look at without a PDF viewer.
        fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)

        plt.close(fig)

        return save_path

    return fig

# =============================================================================
# General plotting helpers
# =============================================================================

def _to_um(x):
    x = np.asarray(x, dtype=float)
    if x.size and np.nanmax(np.abs(x)) < 50:
        x = x * 1e6
    return x


def _nearest_indices(axis, values):
    axis = np.asarray(axis)
    values = np.asarray(values)

    order = np.argsort(axis)
    axis_s = axis[order]

    idx = np.searchsorted(axis_s, values)
    idx = np.clip(
        idx,
        1,
        len(axis_s) - 1,
    )

    left = axis_s[idx - 1]
    right = axis_s[idx]

    idx_s = np.where(
        np.abs(values - left) <= np.abs(values - right),
        idx - 1,
        idx,
    )

    return order[idx_s]


def _safe_percentile_limits(vals, p=(1, 99)):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        return 0.0, 1.0

    vmin, vmax = np.nanpercentile(
        vals,
        p,
    )

    if (
        not np.isfinite(vmin)
        or not np.isfinite(vmax)
        or vmin == vmax
    ):
        vmin = float(np.nanmin(vals))
        vmax = float(np.nanmax(vals))

    if vmin == vmax:
        vmax = vmin + 1.0

    return float(vmin), float(vmax)


def _build_coronal_slice_grid(
    *,
    brain_atlas,
    coord_um,
    voxel_size_um,
    slice_thickness_um,
):
    x_atlas = _to_um(brain_atlas.bc.xscale)
    y_atlas = _to_um(brain_atlas.bc.yscale)
    z_atlas = _to_um(brain_atlas.bc.zscale)

    label_raw = brain_atlas.label

    if label_raw.shape != (
        len(y_atlas),
        len(x_atlas),
        len(z_atlas),
    ):
        raise ValueError(
            "Expected brain_atlas.label layout [Y, X, Z]. "
            f"Got {label_raw.shape}."
        )

    x_order = np.argsort(x_atlas)
    y_order = np.argsort(y_atlas)
    z_order = np.argsort(z_atlas)

    x_atlas = x_atlas[x_order]
    y_atlas = y_atlas[y_order]
    z_atlas = z_atlas[z_order]

    label = label_raw[
        np.ix_(
            y_order,
            x_order,
            z_order,
        )
    ]

    y_inds = np.where(
        np.abs(y_atlas - coord_um)
        <= slice_thickness_um / 2
    )[0]

    if len(y_inds) == 0:
        y_inds = np.array(
            [
                np.argmin(
                    np.abs(
                        y_atlas - coord_um
                    )
                )
            ]
        )

    coord_um_actual = float(
        np.mean(
            y_atlas[y_inds]
        )
    )

    x_grid = np.arange(
        np.floor(
            x_atlas.min()
            / voxel_size_um
        )
        * voxel_size_um,
        np.ceil(
            x_atlas.max()
            / voxel_size_um
        )
        * voxel_size_um
        + voxel_size_um,
        voxel_size_um,
    )

    z_grid = np.arange(
        np.floor(
            z_atlas.min()
            / voxel_size_um
        )
        * voxel_size_um,
        np.ceil(
            z_atlas.max()
            / voxel_size_um
        )
        * voxel_size_um
        + voxel_size_um,
        voxel_size_um,
    )

    Xg, Zg = np.meshgrid(
        x_grid,
        z_grid,
        indexing="ij",
    )

    xi_atlas = _nearest_indices(
        x_atlas,
        Xg.ravel(),
    )
    zi_atlas = _nearest_indices(
        z_atlas,
        Zg.ravel(),
    )

    label_slab = label[
        y_inds,
        :,
        :,
    ]

    rid_grid = np.any(
        label_slab[
            :,
            xi_atlas,
            zi_atlas,
        ]
        > 0,
        axis=0,
    )

    rid_mask = rid_grid.reshape(
        Xg.shape
    )

    slice_xyz_um = np.column_stack(
        [
            Xg[rid_mask],
            np.full(
                np.sum(rid_mask),
                coord_um_actual,
            ),
            Zg[rid_mask],
        ]
    )

    return {
        "x_grid": x_grid,
        "z_grid": z_grid,
        "rid_mask": rid_mask,
        "slice_xyz_um": slice_xyz_um,
        "coord_um_actual": coord_um_actual,
    }


def _observed_voxel_average_image(
    *,
    ephys,
    probe_positions_um,
    feature_list,
    feature,
    x_grid,
    z_grid,
    coord_um_actual,
    observed_slice_thickness_um,
):
    xyz_obs_um = probe_positions_um.reshape(
        -1,
        3,
    )
    ephys_obs = ephys.reshape(
        -1,
        ephys.shape[-1],
    )

    # Ignore zero-filled invalid channel positions.
    valid_xyz = ~np.all(
        xyz_obs_um == 0.0,
        axis=1,
    )
    finite_xyz = np.isfinite(
        xyz_obs_um
    ).all(axis=1)

    in_slice = (
        valid_xyz
        & finite_xyz
        & (
            np.abs(
                xyz_obs_um[:, 1]
                - coord_um_actual
            )
            <= observed_slice_thickness_um / 2
        )
    )

    xyz_obs_um = xyz_obs_um[
        in_slice
    ]
    ephys_obs = ephys_obs[
        in_slice
    ]

    obs_sum = np.zeros(
        (
            len(x_grid),
            len(z_grid),
        ),
        dtype=float,
    )
    obs_count = np.zeros_like(
        obs_sum
    )

    if len(xyz_obs_um) == 0:
        return np.full_like(
            obs_sum,
            np.nan,
        )

    xi = _nearest_indices(
        x_grid,
        xyz_obs_um[:, 0],
    )
    zi = _nearest_indices(
        z_grid,
        xyz_obs_um[:, 2],
    )

    fidx = feature_list.index(
        feature
    )
    vals = ephys_obs[
        :,
        fidx,
    ]
    good = np.isfinite(vals)

    np.add.at(
        obs_sum,
        (
            xi[good],
            zi[good],
        ),
        vals[good],
    )
    np.add.at(
        obs_count,
        (
            xi[good],
            zi[good],
        ),
        1,
    )

    obs_img = np.full_like(
        obs_sum,
        np.nan,
    )
    occupied = obs_count > 0
    obs_img[occupied] = (
        obs_sum[occupied]
        / obs_count[occupied]
    )

    return obs_img


def _draw_slice_heatmap(
    *,
    fig,
    ax,
    img,
    x_grid,
    z_grid,
    coord_um_actual,
    voxel_size_um,
    title,
    cmap,
    vmin,
    vmax,
    show_colorbar=False,
    colorbar_label=None,
    pad_um=0,
    brain_atlas,
):
    draw_atlas_slice(ax, brain_atlas, int(coord_um_actual))

    im = ax.imshow(
        img.T,
        origin="lower",
        extent=[
            x_grid.min()
            - voxel_size_um / 2,
            x_grid.max()
            + voxel_size_um / 2,
            z_grid.min()
            - voxel_size_um / 2,
            z_grid.max()
            + voxel_size_um / 2,
        ],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )

    ax.set_title(
        title,
        pad=2,
    )

    _clean_slice_axis(ax)
    ax.margins(0)
    ax.set_anchor("C")

    ax.set_xlim(
        x_grid.min()
        - voxel_size_um / 2
        - pad_um,
        x_grid.max()
        + voxel_size_um / 2,
    )

    ax.set_ylim(
        z_grid.min()
        - voxel_size_um / 2,
        z_grid.max()
        + voxel_size_um / 2,
    )

    if show_colorbar:
        cb = fig.colorbar(
            im,
            ax=ax,
            shrink=0.5,
            fraction=0.026,
            pad=0.004,
        )

        if colorbar_label is not None:
            cb.set_label(
                colorbar_label,
                labelpad=2,
            )

        cb.ax.tick_params(
            length=2,
            pad=1,
        )

    return im


def _clean_slice_axis(ax):
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")


def _beryl_ids(brain_atlas, xyz_um):
    """Beryl region id (Allen ontology) of positions in µm; 0 outside the brain."""
    return np.asarray(
        brain_atlas.get_labels(np.asarray(xyz_um, dtype=float) / 1e6, mapping="Beryl", mode="clip")
    )


def _in_brain(region_ids):
    """True for positions inside a brain region (not void, not the root label)."""
    region_ids = np.asarray(region_ids)
    return (region_ids != 0) & (region_ids != 997)


def find_query_voxel(
    bank_xyz_um,
    bank_pid,
    brain_atlas,
    *,
    y0_um,
    neighbor_radius_um=500,
    n_neighbors=8,
    voxel_size_um=200,
    nearest_range_um=(220, 450),
    max_off_plane_um=250,
    min_probes=2,
    max_probe_share=0.75,
    window_half_um=800,
    familiar_regions=("Isocortex", "HPF"),
    seed=0,
):
    """The clearest example query voxel on the coronal plane ``y0_um`` (None if there is none).

    A query voxel of the 200 µm grid qualifies when it holds no recording (its nearest training
    channel is ``nearest_range_um`` away, so the gap the model bridges is visible) and when the
    training channels within ``neighbor_radius_um`` -- the candidates the model draws its
    ``n_neighbors`` neighbors from -- number at least ``n_neighbors``, come from at least
    ``min_probes`` probes, none holding more than ``max_probe_share`` of them, and lie within
    ``max_off_plane_um`` of the plane (so the coronal view does not distort the distances). Among
    those, the score prefers a nearest distance near 320 µm, candidate probes on several sides of
    the query, more probes, several labelled regions around it and a query in one of the
    ``familiar_regions`` (Cosmos), which most readers know. The ``n_neighbors`` channels the
    model reads are drawn at random among the candidates, as during training.
    """
    tree = cKDTree(bank_xyz_um)
    bc = brain_atlas.bc
    xs = np.arange(MIDLINE_X * 1e6 - voxel_size_um, bc.xlim.min() * 1e6, -voxel_size_um)  # left hemisphere
    zs = np.arange(bc.zlim.max() * 1e6, bc.zlim.min() * 1e6, -voxel_size_um)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    grid = np.column_stack([X.ravel(), np.full(X.size, float(y0_um)), Z.ravel()])
    grid = grid[_in_brain(_beryl_ids(brain_atlas, grid))]
    cosmos = brain_atlas.regions.id2acronym(
        brain_atlas.get_labels(grid / 1e6, mapping="Cosmos", mode="clip")
    )
    familiar = np.isin(cosmos, familiar_regions)
    best = None
    for q, is_familiar in zip(grid, familiar):
        idx = np.asarray(tree.query_ball_point(q, r=neighbor_radius_um), dtype=int)
        if len(idx) < n_neighbors:
            continue
        pts = bank_xyz_um[idx]
        dist = np.linalg.norm(pts - q, axis=1)
        if not (nearest_range_um[0] <= dist.min() <= nearest_range_um[1]):
            continue
        if np.any(np.abs(pts[:, 1] - y0_um) > max_off_plane_um):
            continue
        probes, per_probe = np.unique(bank_pid[idx], return_counts=True)
        if len(probes) < min_probes or per_probe.max() > max_probe_share * len(idx):
            continue
        centres = np.array([pts[bank_pid[idx] == p].mean(axis=0) for p in probes])
        angles = np.sort(np.degrees(np.arctan2(centres[:, 2] - q[2], centres[:, 0] - q[0])) % 360)
        spread = 360.0 - np.diff(np.r_[angles, angles[0] + 360]).max()
        step = 50.0
        gx, gz = np.meshgrid(
            np.arange(q[0] - window_half_um, q[0] + window_half_um + 1, step),
            np.arange(q[2] - window_half_um, q[2] + window_half_um + 1, step),
            indexing="ij",
        )
        labels = _beryl_ids(
            brain_atlas, np.column_stack([gx.ravel(), np.full(gx.size, float(y0_um)), gz.ravel()])
        )
        labels = labels[_in_brain(labels)]
        _, counts = np.unique(labels, return_counts=True)
        n_regions = int(np.sum(counts > 0.04 * gx.size))
        score = (
            -abs(dist.min() - 320.0) / 100.0
            + min(len(probes), 4)
            + spread / 180.0
            + min(n_regions, 5) / 2.0
            + 1.5 * float(is_familiar)
        )
        if best is None or score > best["score"]:
            rng = np.random.default_rng(seed)
            best = {
                "score": float(score),
                "y0_um": float(y0_um),
                "xyz": q,
                "nearest_um": float(dist.min()),
                "n_candidates": len(idx),
                "n_probes": len(probes),
                "spread_deg": float(spread),
                "n_regions": n_regions,
                "candidate_idx": idx,
                "nn_idx": rng.choice(idx, size=n_neighbors, replace=False),
            }
    return best


def pick_query_voxel(bank_xyz_um, bank_pid, brain_atlas, *, coord_um, plane_step_um=200, n_planes=5, **kwargs):
    """The clearest query voxel on the coronal planes around ``coord_um`` (the section of panels a
    and c), with a small preference for the section itself."""
    best = None
    for k in range(-n_planes, n_planes + 1):
        y0 = coord_um + k * plane_step_um
        q = find_query_voxel(bank_xyz_um, bank_pid, brain_atlas, y0_um=y0, **kwargs)
        if q is None:
            continue
        q["score"] -= 0.25 * abs(k)
        if best is None or q["score"] > best["score"]:
            best = q
    if best is None:
        raise RuntimeError("No query voxel satisfies the panel b criteria around this section.")
    return best


def draw_query_neighborhood(
    *,
    ax,
    query,
    bank_xyz_um,
    bank_pid,
    brain_atlas,
    neighbor_radius_um=500,
    voxel_size_um=200,
    window_half_um=800,
    probe_off_plane_um=250,
):
    """Panel b: a query voxel, the training channels the model reads for it, and the anatomy.

    The coronal section through the query shows the Beryl region boundaries and labels; training
    probes near the section are grey lines, the training channels within ``neighbor_radius_um`` are
    light green, the ones the model reads are dark green and linked to the query, and the query
    voxel is the red square. No probe passes through the query: the model predicts it from these neighbors and from
    the molecular and cellular context at the query.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    q = np.asarray(query["xyz"], dtype=float)
    y0 = query["y0_um"]
    x_lo, x_hi = q[0] - window_half_um, q[0] + window_half_um
    z_lo, z_hi = q[2] - window_half_um, q[2] + window_half_um

    # Anatomy: Beryl regions of the section, light fill, boundaries and labels.
    step = 10.0
    gx = np.arange(x_lo, x_hi + step / 2, step)
    gz = np.arange(z_lo, z_hi + step / 2, step)
    X, Z = np.meshgrid(gx, gz)  # rows: DV, columns: ML
    ids = _beryl_ids(brain_atlas, np.column_stack([X.ravel(), np.full(X.size, y0), Z.ravel()]))
    ids = ids.reshape(X.shape)
    inside = _in_brain(ids)
    rgb = np.ones(ids.shape + (3,))
    regions = brain_atlas.regions
    for rid in np.unique(ids[inside]):
        color = regions.get(rid).rgb[0] / 255.0
        rgb[ids == rid] = 0.80 + 0.20 * color  # pale version of the Allen color
    rgb[~inside] = 0.93
    extent = [x_lo - step / 2, x_hi + step / 2, z_lo - step / 2, z_hi + step / 2]
    ax.imshow(rgb, extent=extent, origin="lower", interpolation="nearest", zorder=0)
    for rid in np.unique(ids):  # boundaries, smoothed over the atlas's 25 µm steps
        mask = gaussian_filter((ids == rid).astype(float), sigma=2.0)
        ax.contour(gx, gz, mask, levels=[0.5], colors="0.45", linewidths=0.45, zorder=1)
    outside_circle = (np.hypot(X - q[0], Z - q[2]) > neighbor_radius_um + 60) & ~(
        (X < x_lo + 750) & (Z < z_lo + 300)  # the scale bar's corner
    )
    for rid in np.unique(ids[inside]):
        mask = ids == rid
        if mask.sum() < 0.03 * mask.size:
            continue
        free = mask & outside_circle  # keep the labels clear of the neighbors where possible
        depth = distance_transform_edt(
            np.pad(free if free.sum() > 0.02 * mask.size else mask, 1)
        )[1:-1, 1:-1]
        r, c = np.unravel_index(np.argmax(depth), depth.shape)
        if depth[r, c] * step < 70:
            continue
        ax.text(gx[c], gz[r], regions.id2acronym(rid)[0], ha="center",
                va="center", fontsize=5.5, color="0.25", zorder=2)

    # Training probes passing near the section (only the part inside the window).
    near = (
        (np.abs(bank_xyz_um[:, 1] - y0) <= probe_off_plane_um)
        & (bank_xyz_um[:, 0] >= x_lo) & (bank_xyz_um[:, 0] <= x_hi)
        & (bank_xyz_um[:, 2] >= z_lo) & (bank_xyz_um[:, 2] <= z_hi)
    )
    for p in np.unique(bank_pid[near]):
        pts = bank_xyz_um[near & (bank_pid == p)]
        pts = pts[np.argsort(pts[:, 2])]
        ax.plot(pts[:, 0], pts[:, 2], color="0.35", lw=1.1, alpha=0.9, solid_capstyle="round", zorder=3)

    # The query's neighborhood, its neighbors and the query voxel.
    ax.add_patch(plt.Circle((q[0], q[2]), neighbor_radius_um, fill=False, ls=(0, (3, 2)), lw=0.8,
                            color="0.2", zorder=4))
    cand = bank_xyz_um[query["candidate_idx"]]
    ax.scatter(cand[:, 0], cand[:, 2], s=3, color="#81c784", edgecolor="none", zorder=5)
    nn = bank_xyz_um[query["nn_idx"]]
    for p in nn:
        ax.plot([q[0], p[0]], [q[2], p[2]], color="#2e7d32", lw=0.6, alpha=0.8, zorder=5)
    ax.scatter(nn[:, 0], nn[:, 2], s=14, color="#2e7d32", edgecolor="white", linewidth=0.5, zorder=6)
    ax.add_patch(Rectangle((q[0] - voxel_size_um / 2, q[2] - voxel_size_um / 2), voxel_size_um,
                           voxel_size_um, facecolor="#d32f2f", edgecolor="#7f0000", lw=0.6, zorder=7))

    # Scale bar instead of axes.
    bar_x0, bar_z = x_lo + 80, z_lo + 90
    ax.plot([bar_x0, bar_x0 + 500], [bar_z, bar_z], color="black", lw=1.5, solid_capstyle="butt", zorder=8)
    ax.text(bar_x0 + 250, bar_z + 40, "500 µm", ha="center", va="bottom", fontsize=5.5, zorder=8)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(z_lo, z_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("0.5")
    ax.set_title("Query voxel and its neighbors", pad=3)
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#d32f2f", markeredgecolor="#7f0000",
               markersize=5, label="query voxel (no recording)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#81c784", markeredgecolor="none",
               markersize=3, label=f"training channels within {neighbor_radius_um} µm"),
        Line2D([0], [0], marker="o", color="#2e7d32", markerfacecolor="#2e7d32", markeredgecolor="white",
               markersize=4.5, lw=0.6, label=f"the {len(nn)} the model reads"),
        Line2D([0], [0], color="0.35", lw=1.1, label="training probes"),
        Line2D([0], [0], color="0.2", lw=0.8, ls=(0, (3, 2)), label=f"{neighbor_radius_um} µm radius"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False,
              fontsize=5.5, handlelength=1.4, handletextpad=0.5, borderaxespad=0.0, columnspacing=1.0,
              labelspacing=0.4)


# =============================================================================
# Model inference
# =============================================================================

@torch.no_grad()
def released_r2_per_feature(encoder, test_loader, e_mean, e_std) -> np.ndarray:
    """Held-out R2 of each feature of what the release predicts (``SpatialEncoder.predict_xyz``)."""
    e_mean, e_std = e_mean.cpu().numpy(), e_std.cpu().numpy()
    xyz, y = [], []
    for ctx_q, p_q, _, _, _, has, y_std, *_ in test_loader:
        keep = has.bool()
        xyz.append(p_q[keep].cpu().numpy())
        y.append(y_std[keep].cpu().numpy() * e_std[None] + e_mean[None])
    xyz, y = np.concatenate(xyz), np.concatenate(y)
    pred = encoder.predict_xyz(xyz)
    ss_res = np.nansum((y - pred) ** 2, axis=0)
    ss_tot = np.nansum((y - np.nanmean(y, axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def make_ephys_atlas_predict_fn(
    *,
    model,
    context_manager,
    ephys_mean,
    ephys_std,
    device,
    batch_size=4096,
):
    """
    Predict from anatomical context only (no neighboring observations), matching
    the dense-map visualization of the previous version of this figure.
    """
    model.eval()

    ephys_mean = torch.as_tensor(
        ephys_mean,
        dtype=torch.float32,
        device=device,
    )
    ephys_std = torch.as_tensor(
        ephys_std,
        dtype=torch.float32,
        device=device,
    )

    use_amp = device.type == "cuda"

    def predict_fn(xyz_um):
        xyz_um = np.asarray(
            xyz_um,
            dtype=np.float32,
        )

        out = []

        for i0 in range(
            0,
            len(xyz_um),
            batch_size,
        ):
            xyz_m = (
                xyz_um[
                    i0 : i0 + batch_size
                ]
                / 1e6
            )

            pack = context_manager.sample_context_trilinear_m(
                xyz_m,
                mode="clip",
            )
            ctx = np.concatenate(
                [
                    pack["cell_pc"],
                    pack["gene_pc"],
                ],
                axis=-1,
            )

            # ContextAtlasManager returns raw PCA context. The released model
            # expects standardized context.
            ctx_mean = (
                model.ctx_mean
                .detach()
                .cpu()
                .numpy()
            )
            ctx_std = (
                model.ctx_std
                .detach()
                .cpu()
                .numpy()
            )

            has_ctx = (
                np.sum(
                    np.abs(ctx),
                    axis=1,
                )
                != 0
            )

            ctx_std_np = np.zeros_like(
                ctx,
                dtype=np.float32,
            )
            ctx_std_np[has_ctx] = (
                ctx[has_ctx]
                - ctx_mean
            ) / (
                ctx_std
                + 1e-8
            )

            ctx_q = torch.as_tensor(
                ctx_std_np,
                dtype=torch.float32,
                device=device,
            )
            p_q = torch.as_tensor(
                xyz_m,
                dtype=torch.float32,
                device=device,
            )

            B = len(xyz_m)
            e_n = torch.zeros(
                (
                    B,
                    1,
                    ephys_mean.numel(),
                ),
                dtype=torch.float32,
                device=device,
            )
            p_n = p_q[
                :,
                None,
                :,
            ].clone()
            mask = torch.zeros(
                (
                    B,
                    1,
                ),
                dtype=torch.bool,
                device=device,
            )

            with torch.amp.autocast(
                device_type=device.type,
                enabled=use_amp,
            ):
                _, mu_std = model(
                    ctx_q,
                    p_q,
                    e_n,
                    p_n,
                    mask,
                )

            out.append(
                (
                    mu_std.float()
                    * ephys_std
                    + ephys_mean
                )
                .detach()
                .cpu()
                .numpy()
            )

        return np.concatenate(
            out,
            axis=0,
        )

    return predict_fn


def _raw_train_bank(
    train_loader,
    e_mean,
    e_std,
):
    """
    Recover raw-scale training-bank features for the Region mean baseline.
    """
    collate = train_loader.collate_fn

    xyz = np.asarray(
        collate.bank_xyz,
        dtype=np.float32,
    )
    y_std = np.asarray(
        collate.bank_feat,
        dtype=np.float32,
    )

    mean = (
        torch.as_tensor(
            e_mean
        )
        .detach()
        .cpu()
        .numpy()[None]
    )
    std = (
        torch.as_tensor(
            e_std
        )
        .detach()
        .cpu()
        .numpy()[None]
    )

    return (
        xyz,
        y_std * std + mean,
    )


# =============================================================================
# Config / main
# =============================================================================

@dataclass
class RunConfig:
    # Feature tables are downloaded under data_dir, outside the repository.
    data_dir: Path = DATA_DIR

    # Vintage = Hugging Face revision/tag.
    vintage: str = VINTAGE

    # Released channel-level model on the Hugging Face Hub (or a local release directory).
    hf_repo_id: Optional[str] = CHANNEL_MODEL_REPO_ID

    # Leave None after running `hf auth login`.
    hf_token: Optional[str] = None

    batch_size_train: int = 1024
    batch_size_eval: int = 1024

    device: torch.device = get_device()
    seed: int = 0

    coord_um: int = -1200

    save_path: Path = FIGURES_DIR / "channel_interpolation.pdf"


def main():
    cfg = RunConfig()

    torch.manual_seed(
        cfg.seed
    )
    np.random.seed(
        cfg.seed
    )

    print(
        f"Using device: {cfg.device}"
    )

    # ------------------------------------------------------------------
    # Resolve the released model and all model-defining artifacts.
    # ------------------------------------------------------------------
    release = load_channel_release(
        vintage=cfg.vintage,
        device=cfg.device,
        hf_repo_id=cfg.hf_repo_id,
        hf_token=cfg.hf_token,
    )

    release_config = release[
        "config"
    ]
    split_manifest = release[
        "split_manifest"
    ]
    preprocessing_stats = release[
        "preprocessing_stats"
    ]
    feature_list = release[
        "features"
    ]
    model = release[
        "model"
    ]

    # ------------------------------------------------------------------
    # Take data/preprocessing identifiers from the release itself.
    # ------------------------------------------------------------------
    data_cfg = release_config.get(
        "data",
        {},
    )
    context_cfg = release_config.get(
        "context",
        {},
    )
    neighbors_cfg = release_config.get(
        "channel_level",
        {},
    ).get(
        "neighbors",
        {},
    )

    project = str(
        data_cfg.get(
            "project",
            "ea_active",
        )
    )
    agg = str(
        data_cfg.get(
            "agg",
            "agg_full",
        )
    )
    saved_vintage = str(
        data_cfg.get(
            "vintage",
            cfg.vintage,
        )
    )

    if saved_vintage != cfg.vintage:
        raise RuntimeError(
            f"Requested vintage={cfg.vintage}, but release config "
            f"records data vintage={saved_vintage}."
        )

    n_cell_pcs = int(
        context_cfg.get(
            "n_cell_pcs",
            50,
        )
    )
    n_gene_pcs = int(
        context_cfg.get(
            "n_gene_pcs",
            50,
        )
    )

    radius_um = int(
        neighbors_cfg.get(
            "radius_um",
            500,
        )
    )
    m_max = int(
        neighbors_cfg.get(
            "m_max",
            8,
        )
    )

    # ------------------------------------------------------------------
    # PCA volumes come directly from the released vintage.
    # ------------------------------------------------------------------
    ctx_manager = ContextAtlasManager(
        AtlasPCAConfig(
            n_cell_pcs=n_cell_pcs,
            n_gene_pcs=n_gene_pcs,
        ),
        regenerate_context=False,
        output_dir=release["context_dir"],
    )

    # ------------------------------------------------------------------
    # Load the source ephys data for the same vintage.
    # ------------------------------------------------------------------
    (
        pid_names,
        ephys,
        probe_positions,
        _,
    ) = LoadInsertionData(
        project=project,
        agg=agg,
        VINTAGE=saved_vintage,
        path_data=cfg.data_dir,
        exclude_pids=release_excluded_pids(),
    )

    pid_names = [
        str(x)
        for x in pid_names
    ]

    # ------------------------------------------------------------------
    # Rebuild loaders using the EXACT saved PID split and train-time
    # preprocessing statistics.
    # ------------------------------------------------------------------
    loaders = (
        build_channels_plus_emptyvoxels_with_neighbors(
            ctx_manager,
            ephys,
            probe_positions,
            RADIUS_UM=radius_um,
            M_MAX=m_max,
            pid_names=pid_names,
            batch_size_train=cfg.batch_size_train,
            batch_size_eval=cfg.batch_size_eval,
            seed=cfg.seed,
            split_manifest=split_manifest,
            preprocessing_stats=preprocessing_stats,
        )
    )

    (
        train_loader,
        _,
        _,
        test_loader,
        e_mean,
        e_std,
        ctx_mean,
        ctx_std,
        split_info,
    ) = loaders

    print(
        "[channel_interpolation] evaluation split:",
        f"train={len(split_info['p_tr_names'])},",
        f"val={len(split_info['p_va_names'])},",
        f"test={len(split_info['p_te_names'])}",
    )

    # Sanity checks against the released model.
    if int(e_mean.numel()) != len(feature_list):
        raise RuntimeError(
            f"Release has {len(feature_list)} features but rebuilt "
            f"evaluation preprocessing has {int(e_mean.numel())}."
        )

    if int(model.e_mean.numel()) != len(feature_list):
        raise RuntimeError(
            "Loaded model output dimensionality does not match the released feature list."
        )

    # ------------------------------------------------------------------
    # Evaluate the exact released model on its exact saved test PIDs.
    # ------------------------------------------------------------------
    r2_np = released_r2_per_feature(
        release["encoder"],
        test_loader,
        e_mean,
        e_std,
    )

    print(
        "[channel_interpolation] released model mean test R²:",
        float(
            np.nanmean(
                r2_np
            )
        ),
    )

    # ------------------------------------------------------------------
    # Region-mean baseline in panel c uses ONLY the released training bank.
    # ------------------------------------------------------------------
    train_xyz_m, train_ephys = _raw_train_bank(
        train_loader,
        e_mean,
        e_std,
    )
    train_pid = np.array(
        [pid_names[int(i)] for i in np.asarray(train_loader.collate_fn.bank_pid)], dtype=str
    )

    predict_fn = make_ephys_atlas_predict_fn(
        model=model,
        context_manager=ctx_manager,
        ephys_mean=e_mean,
        ephys_std=e_std,
        device=cfg.device,
    )

    plot_ephys_atlas_interpolation_summary(
        ephys=ephys,
        probe_positions=probe_positions,
        feature_list=feature_list,
        predict_fn=predict_fn,
        context_manager=ctx_manager,
        train_xyz_m=train_xyz_m,
        train_ephys=train_ephys,
        train_pid=train_pid,
        r2=r2_np,
        brain_atlas=AllenAtlas(),
        coord_um=cfg.coord_um,
        save_path=cfg.save_path,
        seed=9,
    )

    print(
        f"saved {cfg.save_path}"
    )


if __name__ == "__main__":
    main()
