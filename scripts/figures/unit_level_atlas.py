"""The unit-level atlas figure.

(a, b) Waveform features of the recorded units across the brain and in two regions; (c) the
unit-level model: modality encoders, latent, hierarchical GMM of types and sub-types with
context-conditioned weights, and the members readout; (d) observed and predicted feature
distributions in five brain divisions, predicted at the positions of the held-out units.

Usage: python scripts/figures/unit_level_atlas.py
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Ellipse, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from skimage.measure import marching_cubes

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig
from iblatlas.atlas import AllenAtlas
from iblatlas.regions import BrainRegions

# The model comes from the Hugging Face Hub and data/outputs live outside the repository, through
# the shared figure helpers (sibling modules of this script).
from _panel_labels import panel_label, place_panel_labels
from _release import UNIT_MODEL, UNIT_MODEL_REVISION, data_dir, figures_dir, unit_release
from unit_level_vis import get_model_space_waveform_features

# One prepared-data directory per release, as in _release.unit_release.
DEFAULT_PREPARED_DATA_DIR = data_dir / "unit_level_model_data" / f"prepared_data_{UNIT_MODEL_REVISION}"
DEFAULT_CACHE_DIR = figures_dir / "figure_cache"


@dataclass
class FigureConfig:
    repo_id: str = UNIT_MODEL
    revision: str = UNIT_MODEL_REVISION
    prepared_data_dir: Path = DEFAULT_PREPARED_DATA_DIR
    cache_dir: Path = DEFAULT_CACHE_DIR
    recompute_cache: bool = False
    save_path: Path = figures_dir / "unit_level_atlas.pdf"
    dpi: int = 600
    seed: int = 0

    panel_a_max_units: int = 30_000
    panel_a_mesh_stride: int = 4
    panel_a_clip_quantiles: tuple[float, float] = (0.01, 0.99)
    panel_a_elev: float = 16.0
    panel_a_azim: float = 135.0
    panel_a_zoom: float = 1.95
    panel_a_brain_alpha: float = 0.25

    panel_b_regions: tuple[str, ...] = ("Isocortex", "HB")
    panel_b_max_units_per_region: int = 6_000
    panel_b_axis_quantiles: tuple[float, float] = (0.005, 0.995)
    panel_b_marginal_bins: int = 40

    panel_d_regions: tuple[str, ...] = ("Isocortex", "TH", "MB", "HB", "CB")
    panel_d_samples_per_unit: int = 4


def _clean_3d(ax):

    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    ax.grid(False)
    try:
        ax.xaxis.pane.set_visible(False); ax.yaxis.pane.set_visible(False); ax.zaxis.pane.set_visible(False)
    except Exception:
        pass

def _brain_surface_mesh(
    ba: AllenAtlas,
    *,
    stride: int = 4,
):
    """
    Build a coherent outer-brain triangular mesh from the IBL Allen annotation.

    IBL's ``ba.label`` is a 3-D annotation volume in AP x ML x DV order.
    Rather than plotting thousands of independent ``ba.surface`` points, this
    function downsamples the brain mask and runs marching cubes to obtain an
    actual surface.  The result is much easier to read as a brain volume.

    Returns
    -------
    vertices_xyz_m : (N, 3)
        Mesh vertices in IBL xyz coordinates (metres).
    faces : (M, 3)
        Triangle indices.
    """
    label = np.asarray(ba.label)

    # In the IBL atlas, non-zero label indices correspond to annotated brain.
    brain = label != 0

    stride = max(int(stride), 1)
    brain_ds = brain[::stride, ::stride, ::stride]

    # marching_cubes returns continuous coordinates in array order:
    # AP, ML, DV.
    verts_ap_ml_dv, faces, _, _ = marching_cubes(
        brain_ds.astype(np.float32),
        level=0.5,
    )

    # Undo the downsampling to recover coordinates in original voxel-index units.
    verts_ap_ml_dv *= float(stride)

    # BrainCoordinates.i2xyz expects ML, AP, DV index order.
    idx_ml_ap_dv = np.c_[
        verts_ap_ml_dv[:, 1],
        verts_ap_ml_dv[:, 0],
        verts_ap_ml_dv[:, 2],
    ]

    vertices_xyz_m = ba.bc.i2xyz(idx_ml_ap_dv)

    return (
        np.asarray(vertices_xyz_m, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )

def _set_equal_3d_limits(ax, xyz_m, *, zoom: float = 1.0):
    """
    Give all three axes an equal physical scale so the brain is not distorted.

    `zoom` changes only the rendered camera framing, not the physical xyz limits.
    """
    xyz_um = np.asarray(xyz_m, dtype=float) * 1e6
    mins = np.nanmin(xyz_um, axis=0)
    maxs = np.nanmax(xyz_um, axis=0)

    center = 0.5 * (mins + maxs)
    radius = 0.5 * np.max(maxs - mins)

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)

    try:
        # Matplotlib >= 3.6 supports the zoom keyword directly.
        ax.set_box_aspect((1, 1, 1), zoom=float(zoom))
    except TypeError:
        # Older Matplotlib fallback.
        try:
            ax.set_box_aspect((1, 1, 1))
            ax.dist = 10.0 / max(float(zoom), 1e-6)
        except Exception:
            pass
    except Exception:
        pass

def negative_dominant_mask(waveforms: np.ndarray) -> np.ndarray:
    """
    Keep units whose max-absolute-amplitude channel is negative-dominant.

    The representative channel definition is identical to the waveform-feature
    extractor used throughout this figure.
    """
    waveforms = np.asarray(waveforms, dtype=np.float32)
    keep = np.zeros(len(waveforms), dtype=bool)

    for i, waveform in enumerate(waveforms):
        channel = int(
            np.unravel_index(
                np.argmax(np.abs(waveform)),
                waveform.shape,
            )[0]
        )
        trace = waveform[channel]
        keep[i] = abs(float(np.min(trace))) >= abs(float(np.max(trace)))

    return keep

def _parabolic_extremum_offset(trace: np.ndarray, index: int) -> float:
    """
    Sub-sample extremum position using a 3-point quadratic interpolation.

    Returns an offset in samples relative to `index`, clipped to ±0.5 samples.
    At waveform boundaries the discrete position is retained.
    """
    if index <= 0 or index >= len(trace) - 1:
        return 0.0

    ym1 = float(trace[index - 1])
    y0 = float(trace[index])
    yp1 = float(trace[index + 1])

    denom = ym1 - 2.0 * y0 + yp1
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        return 0.0

    offset = 0.5 * (ym1 - yp1) / denom
    return float(np.clip(offset, -0.5, 0.5))

def extract_panel_ab_features(
    waveforms: np.ndarray,
    sampling_rate_hz: float,
):
    """
    Spike width (ms) and log peak-to-trough ratio of each unit's normalized waveform.

    The unit model's ``spike_width_secs`` and ``peak_to_trough_ratio_log``, on ibldsp's landmarks
    of the max-amplitude channel: the peak is the largest (negative) deflection, the trough the
    largest deflection after it. The width is made continuous by quadratic interpolation around
    both landmarks, so the scatter in panel b does not collapse onto the 33 us sample grid.
    Meant for negative-dominant units (see :func:`negative_dominant_mask`).
    """
    waveforms = np.asarray(waveforms, dtype=np.float32)
    out = np.full((len(waveforms), 2), np.nan, dtype=np.float32)
    dt_ms = 1000.0 / float(sampling_rate_hz)

    for i, waveform in enumerate(waveforms):
        channel = int(
            np.unravel_index(
                np.argmax(np.abs(waveform)),
                waveform.shape,
            )[0]
        )
        trace = waveform[channel]

        peak = int(np.argmin(trace))
        trough = peak + int(np.argmax(trace[peak:]))

        peak_sub = peak + _parabolic_extremum_offset(trace, peak)
        trough_sub = trough + _parabolic_extremum_offset(trace, trough)

        width_ms = max((trough_sub - peak_sub) * dt_ms, 0.0)
        # A unit without a rebound gives inf, which the panels drop as non-finite.
        with np.errstate(divide="ignore"):
            ratio_log = np.log(np.abs(np.float64(trace[peak])) / np.abs(np.float64(trace[trough])))

        out[i] = (float(width_ms), float(ratio_log))

    return out, (
        "Spike width (ms)",
        "Peak/trough ratio (log)",
    )

def _robust_limits(values, quantiles=(0.01, 0.99)):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0, 1.0
    lo, hi = np.quantile(values, quantiles)
    if hi <= lo:
        hi = lo + 1e-8
    return float(lo), float(hi)


def draw_panel_a(fig, spec, data, cfg, fig_cfg, ba, negative_mask):
    """
    Panel a: spike width and log peak/trough ratio for individual negative-dominant units.

    The two 3-D axes are positioned manually so the pair can be shifted left,
    whitespace can be reduced, and the inter-plot spacing can be increased.
    """
    features, names = extract_panel_ab_features(
        data.waveforms,
        cfg.waveform_sampling_rate_hz,
    )

    feature_order = (0, 1)  # spike width, peak/trough ratio

    valid = (
        np.asarray(negative_mask, dtype=bool)
        & np.isfinite(features).all(axis=1)
        & np.isfinite(data.xyz_m).all(axis=1)
    )
    ids = np.flatnonzero(valid)

    if len(ids) > fig_cfg.panel_a_max_units:
        rng = np.random.default_rng(fig_cfg.seed + 11)
        ids = rng.choice(
            ids,
            size=fig_cfg.panel_a_max_units,
            replace=False,
        )

    mesh_xyz, mesh_faces = _brain_surface_mesh(
        ba,
        stride=fig_cfg.panel_a_mesh_stride,
    )
    vertices_um = mesh_xyz * 1e6
    triangles = vertices_um[mesh_faces]

    panel_bbox = spec.get_position(fig)
    panel_x0 = panel_bbox.x0
    panel_y0 = panel_bbox.y0
    panel_w = panel_bbox.width
    panel_h = panel_bbox.height

    # Move the full pair left and enlarge the gap between the two 3-D plots.
    panel_a_shift = -0.055 * panel_w
    panel_x0 += panel_a_shift

    axis_w = 0.405 * panel_w
    axis_h = 0.82 * panel_h
    axis_y = panel_y0 + 0.08 * panel_h

    cbar_w = 0.010 * panel_w
    cbar_h = 0.44 * panel_h
    cbar_gap = 0.004 * panel_w

    left_margin = 0.004 * panel_w
    gap = 0.050 * panel_w
    axis_x_positions = [
        panel_x0 + left_margin,
        panel_x0 + left_margin + axis_w + cbar_gap + cbar_w + gap,
    ]

    for axis_x, feature_index in zip(axis_x_positions, feature_order):
        name = names[feature_index]

        ax = fig.add_axes(
            [axis_x, axis_y, axis_w, axis_h],
            projection="3d",
        )

        mesh = Poly3DCollection(
            triangles,
            facecolor="0.82",
            edgecolor="none",
            alpha=fig_cfg.panel_a_brain_alpha,
            rasterized=True,
        )
        ax.add_collection3d(mesh)

        values_all = features[valid, feature_index]
        vmin, vmax = _robust_limits(
            values_all,
            fig_cfg.panel_a_clip_quantiles,
        )

        xyz = np.asarray(
            data.xyz_m[ids],
            dtype=float,
        )
        values = features[ids, feature_index]

        sc = ax.scatter(
            xyz[:, 0] * 1e6,
            xyz[:, 1] * 1e6,
            xyz[:, 2] * 1e6,
            c=values,
            cmap="turbo",
            vmin=vmin,
            vmax=vmax,
            s=0.1,
            alpha=0.58,
            depthshade=False,
            rasterized=True,
        )

        ax.view_init(
            elev=fig_cfg.panel_a_elev,
            azim=fig_cfg.panel_a_azim,
        )
        _set_equal_3d_limits(
            ax,
            mesh_xyz,
            zoom=fig_cfg.panel_a_zoom,
        )

        ax.set_axis_off()
        ax.set_title(
            name,
            pad=1,
        )
        _clean_3d(ax)

        cbar_x = axis_x + axis_w + cbar_gap
        cbar_y = panel_y0 + 0.28 * panel_h
        cax = fig.add_axes(
            [
                cbar_x,
                cbar_y,
                cbar_w,
                cbar_h,
            ]
        )
        cb = fig.colorbar(
            sc,
            cax=cax,
        )
        cb.ax.tick_params(
            labelsize=5,
            length=2,
            pad=1,
        )


def _panel_b_raw_data(
    data,
    cfg,
    fig_cfg,
    ba,
    negative_mask,
):
    """
    Return spike width and peak/trough ratio for the selected brain regions,
    using only negative-dominant units.
    """
    features, names = extract_panel_ab_features(
        data.waveforms,
        cfg.waveform_sampling_rate_hz,
    )
    region_ids = ba.get_labels(np.asarray(data.xyz_m), mapping="Cosmos")

    rng = np.random.default_rng(fig_cfg.seed + 17)
    out = {}

    for acronym in fig_cfg.panel_b_regions:
        rid = ba.regions.acronym2id(acronym)[0]
        ids = np.flatnonzero(
            negative_mask
            & np.isfinite(features).all(axis=1)
            & (region_ids == rid)
        )

        if len(ids) > fig_cfg.panel_b_max_units_per_region:
            ids = rng.choice(
                ids,
                fig_cfg.panel_b_max_units_per_region,
                replace=False,
            )

        points = np.column_stack(
            [
                features[ids, 0],  # spike width
                features[ids, 1],  # peak/trough ratio
            ]
        ).astype(np.float32)

        out[acronym] = {
            "ids": ids,
            "points": points,
            "color": tuple(ba.regions.get(rid).rgb[0] / 255.0),
        }

    return out, names


def draw_panel_b(fig, spec, data, cfg, fig_cfg, ba, negative_mask):
    """
    Panel b: Isocortex vs hindbrain in the two structured waveform features
    shown in panel a.

    The axes are positioned manually inside the GridSpec slot so panel b has
    the same visible height as panel a, and the panel letter is aligned in
    height with panel a.
    """
    panel_bbox = spec.get_position(fig)
    # Scatter with the marginal density of each feature per region: spike width on top, peak/trough
    # ratio on the right.
    x0, y0, w, h = panel_bbox.x0, panel_bbox.y0 + 0.08 * panel_bbox.height, panel_bbox.width, 0.82 * panel_bbox.height
    main_w, main_h, gap = 0.78 * w, 0.76 * h, 0.015 * h
    ax = fig.add_axes([x0, y0, main_w, main_h])
    ax_top = fig.add_axes([x0, y0 + main_h + gap, main_w, h - main_h - gap], sharex=ax)
    ax_right = fig.add_axes([x0 + main_w + gap, y0, w - main_w - gap, main_h], sharey=ax)

    region_data, names = _panel_b_raw_data(
        data,
        cfg,
        fig_cfg,
        ba,
        negative_mask,
    )

    pooled = []
    display_region_names = {
        "Isocortex": "Isocortex",
        "HB": "Hindbrain",
    }

    for acronym in fig_cfg.panel_b_regions:
        pts = region_data[acronym]["points"]
        pooled.append(pts)
        color = region_data[acronym]["color"]

        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=2.0,
            alpha=0.22,
            color=color,
            label=display_region_names.get(acronym, acronym),
            rasterized=True,
        )

    pooled = np.concatenate(pooled, axis=0)

    ax.set_xlabel(names[0])
    ax.set_ylabel(
        names[1],
        labelpad=1,
    )

    qlo, qhi = fig_cfg.panel_b_axis_quantiles
    xlo, xhi = np.quantile(
        pooled[:, 0][np.isfinite(pooled[:, 0])],
        [qlo, qhi],
    )
    ylo, yhi = np.quantile(
        pooled[:, 1][np.isfinite(pooled[:, 1])],
        [qlo, qhi],
    )
    ax.set_xlim(float(xlo), float(xhi))
    ax.set_ylim(float(ylo), float(yhi))

    # Marginal densities of each region (all its negative-dominant units shown in the scatter).
    x_bins = np.linspace(float(xlo), float(xhi), fig_cfg.panel_b_marginal_bins + 1)
    y_bins = np.linspace(float(ylo), float(yhi), fig_cfg.panel_b_marginal_bins + 1)
    for acronym in fig_cfg.panel_b_regions:
        pts, color = region_data[acronym]["points"], region_data[acronym]["color"]
        dx, _ = np.histogram(pts[:, 0], bins=x_bins, density=True)
        dy, _ = np.histogram(pts[:, 1], bins=y_bins, density=True)
        ax_top.stairs(dx, x_bins, color=color, lw=1.0, fill=True, alpha=0.25)
        ax_top.stairs(dx, x_bins, color=color, lw=1.0)
        ax_right.stairs(dy, y_bins, color=color, lw=1.0, fill=True, alpha=0.25, orientation="horizontal")
        ax_right.stairs(dy, y_bins, color=color, lw=1.0, orientation="horizontal")
    for marginal in (ax_top, ax_right):
        marginal.spines[["top", "right"]].set_visible(False)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_right.tick_params(axis="y", labelleft=False)
    ax_top.set_yticks([])
    ax_right.set_xticks([])
    ax_top.spines["left"].set_visible(False)
    ax_right.spines["bottom"].set_visible(False)
    ax_top.set_ylim(0, 1.08 * ax_top.get_ylim()[1])
    ax_right.set_xlim(0, 1.08 * ax_right.get_xlim()[1])

    legend = ax_top.legend(
        handles=[
            plt.Line2D([0], [0], color=region_data[a]["color"], lw=2.0,
                       label=display_region_names.get(a, a))
            for a in fig_cfg.panel_b_regions
        ],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.08),
        handlelength=1.0,
        borderaxespad=0.0,
    )

    for legend_text, acronym in zip(
        legend.get_texts(),
        fig_cfg.panel_b_regions,
    ):
        legend_text.set_color(
            region_data[acronym]["color"]
        )

    ax.spines[["top", "right"]].set_visible(False)


def _box(ax, xy, width, height, text, *, facecolor="white", edgecolor="black", textcolor="black", fontsize=7):
    ax.add_patch(
        FancyBboxPatch(
            xy,
            width,
            height,
            transform=ax.transAxes,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            facecolor=facecolor,
            edgecolor=edgecolor,
            lw=1.0,
        )
    )
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=textcolor,
        fontsize=fontsize,
    )


def _arrow(ax, start, end, color="black", lw=0.72):
    """Draw a narrow connector that does not visually merge with box borders."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            lw=float(lw),
            color=color,
            mutation_scale=8,
            shrinkA=1.5,
            shrinkB=1.5,
        ),
    )





def example_unit(bundle, region: str = "Isocortex") -> dict:
    """The panel-c example: a typical neuron of the most common putative type of ``region``.

    Among the TRAIN units recorded in ``region``, the type most of them belong to (top-down
    assignment) is taken, and the example is its member there whose standardized latent is closest
    to the type's mean (Mahalanobis distance under the type's covariance).
    """
    data, mixture = bundle.data, bundle.mixture
    region_id = BrainRegions().acronym2id(region)[0]
    units = np.flatnonzero((data.split == 0) & (np.asarray(data.cosmos_ids) == region_id)
                           & negative_dominant_mask(data.waveforms))
    types, _ = mixture.assign(bundle.z_scaled[units])
    k = int(np.bincount(types, minlength=mixture.n_types).argmax())
    members = units[types == k]
    diff = bundle.z_scaled[members].astype(np.float64) - mixture.types.means_[k]
    d2 = np.einsum("nd,de,ne->n", diff, np.linalg.inv(mixture.types.covariances_[k]), diff)
    unit = int(members[np.argmin(d2)])
    times_path = Path(bundle.cfg.prepared_data_dir) / "stpc_times_ms.npy"
    stpc_ms = np.load(times_path) if times_path.exists() else np.linspace(-80.0, 80.0, data.stpc.shape[1])
    print(f"[unit_level_atlas] panel c example: unit {unit} (pid {data.pids[unit]}), type T{k}, "
          f"{len(members)} of the {len(units)} TRAIN units of {region} in that type")
    return {
        "index": unit, "type": k, "pid": str(data.pids[unit]),
        "waveform": np.asarray(data.waveforms[unit], np.float32),
        "acg": np.asarray(data.acgs[unit], np.float32),
        "stpc": np.asarray(data.stpc[unit], np.float32),
        "stpc_ms": np.asarray(stpc_ms, np.float32),
    }


def draw_panel_c(fig, ax, bundle, seed=0):
    """The unit-level model: encoders (inputs of a real TRAIN unit), latent, hierarchical GMM,
    members readout."""
    ax.axis("off")
    rng = np.random.default_rng(int(seed) + 100)
    mixture = bundle.mixture
    unit = example_unit(bundle)

    modality_colors = ["tab:blue", "tab:orange", "tab:green"]
    names = ["waveform", "ACG", "pop. coupling"]
    ys = [0.78, 0.52, 0.26]

    # ------------------------------------------------------------------
    # Modality inputs + encoders
    # ------------------------------------------------------------------
    encoder_x = 0.190
    encoder_w = 0.112
    encoder_h = 0.090

    for name, y, color in zip(names, ys, modality_colors):
        x0, w, h = 0.015, 0.125, 0.16
        inset = ax.inset_axes([x0, y - h / 2, w, h])

        if name == "waveform":
            # The unit's mean waveform on the 20 channels the encoder reads (rows, by depth), within
            # 1 ms of the trough of the channel of largest peak-to-peak amplitude, as a heatmap in the
            # colormap of the ACG, from the trough (dark) to the largest rebound (yellow).
            wf = unit["waveform"]
            main = int(np.argmax(np.ptp(wf, axis=1)))
            trough = int(np.argmin(wf[main]))
            half = int(round(1e-3 * bundle.cfg.waveform_sampling_rate_hz))
            wf = wf[:, max(trough - half, 0): trough + half + 1]
            inset.imshow(
                wf,
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap="viridis",
                vmin=float(wf.min()),
                vmax=float(wf.max()),
            )

        elif name == "ACG":
            # The 3D ACG: one autocorrelogram per firing-rate decile (rows), on log-spaced lags.
            inset.imshow(
                unit["acg"],
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap="viridis",
            )

        else:
            inset.axhline(0.0, color="0.75", lw=0.5)
            inset.plot(unit["stpc_ms"], unit["stpc"], color=color, lw=1.0)
            inset.set_xlim(float(unit["stpc_ms"][0]), float(unit["stpc_ms"][-1]))

        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_color(color)
            spine.set_linewidth(0.7)
        inset.set_title(name, fontsize=6, color=color, pad=1)

        _box(
            ax,
            (encoder_x, y - encoder_h / 2),
            encoder_w,
            encoder_h,
            f"{name}\nencoder",
            facecolor="white",
            edgecolor=color,
            textcolor=color,
            fontsize=6.1,
        )

        _arrow(ax, (0.143, y), (encoder_x - 0.010, y), color=color, lw=0.64)
        _arrow(
            ax,
            (encoder_x + encoder_w + 0.008, y),
            (0.388, 0.52),
            color=color,
            lw=0.68,
        )

    # ------------------------------------------------------------------
    # Joint latent -> hierarchical GMM with context-conditioned weights
    # ------------------------------------------------------------------
    latent_x = 0.398
    latent_w = 0.112
    _box(
        ax,
        (latent_x, 0.455),
        latent_w,
        0.13,
        "z\nlatent\nrepresentation",
        fontsize=6.8,
    )

    _arrow(ax, (latent_x + latent_w + 0.010, 0.52), (0.572, 0.52), lw=0.72)

    gmm_x = 0.578
    gmm_w = 0.118
    _box(ax, (gmm_x, 0.43), gmm_w, 0.18, "hierarchical\nGMM", fontsize=7.4)

    ax.text(
        0.637,
        0.37,
        f"{mixture.n_types} phenotypes, {mixture.n_subtypes} variants\n"
        + r"global $\mu_{kj},\Sigma_{kj}$" + "\n"
        + r"context-conditioned $\gamma_k(x)\,\gamma_{j|k}(x)$",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.0,
    )

    _arrow(ax, (gmm_x + gmm_w + 0.014, 0.52), (0.795, 0.52), lw=0.72)
    _hierarchy_cartoon(ax.inset_axes([0.795, 0.10, 0.20, 0.62]), rng)


# Types of the panel-c cartoon: (centre, width, height, angle), colour, and their sub-types' offsets.
CARTOON_TYPES = (
    ((0.27, 0.70), 0.44, 0.28, 20),
    ((0.73, 0.73), 0.40, 0.26, -15),
    ((0.52, 0.36), 0.48, 0.27, 10),
)
CARTOON_COLORS = ("gold", "mediumseagreen", "purple")
CARTOON_SUBTYPES = (
    ((-0.11, 0.03), (0.04, 0.06), (0.10, -0.05)),
    ((-0.08, 0.02), (0.07, -0.02)),
    ((-0.14, 0.03), (-0.01, 0.07), (0.12, 0.04), (0.02, -0.07)),
)


def _hierarchy_cartoon(ax, rng):
    """Types with nested sub-types in the latent space; a draw picks a sub-type, then a member."""
    from matplotlib.lines import Line2D

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    for k, ((cx, cy), w, h, angle) in enumerate(CARTOON_TYPES):
        color = CARTOON_COLORS[k]
        ax.add_patch(Ellipse((cx, cy), w, h, angle=angle, facecolor=color, alpha=0.13, edgecolor=color, lw=1.1, zorder=1))
        for dx, dy in CARTOON_SUBTYPES[k]:
            sx, sy = cx + dx, cy + dy
            ax.add_patch(Ellipse((sx, sy), 0.11, 0.075, angle=rng.uniform(-40, 40), facecolor=color, alpha=0.30,
                                 edgecolor=color, lw=0.6, zorder=2))
            pts = np.c_[sx + 0.02 * rng.normal(size=5), sy + 0.014 * rng.normal(size=5)]
            ax.scatter(pts[:, 0], pts[:, 1], s=4, color=color, edgecolors="white", linewidths=0.25, zorder=3)
        ax.text(cx - w / 2 + 0.01, cy + h / 2 - 0.02, f"phenotype {k + 1}", fontsize=4.8, color=color,
                fontweight="bold", ha="left", va="bottom", zorder=5)
    (cx, cy), _, _, _ = CARTOON_TYPES[2]
    sx, sy = cx + CARTOON_SUBTYPES[2][1][0], cy + CARTOON_SUBTYPES[2][1][1]
    ax.add_patch(Ellipse((sx, sy), 0.12, 0.085, angle=0, fill=False, lw=1.0, edgecolor="red", zorder=6))
    ax.scatter([sx], [sy], s=16, c="red", edgecolors="black", linewidths=0.6, zorder=8)
    ax.text(0.5, 0.0, r"$p(z\mid x)=\sum_{k,j}\gamma_k(x)\,\gamma_{j|k}(x)\,\mathcal{N}(z;\mu_{kj},\Sigma_{kj})$",
            fontsize=5.0, ha="center", va="bottom")
    ax.text(0.5, 1.0, "Global phenotypes and variants", fontsize=6.4, ha="center", va="bottom", transform=ax.transAxes)
    handles = [
        Line2D([0], [0], marker="o", ls="None", markerfacecolor="0.85", markeredgecolor="0.4", markersize=6.5,
               label="phenotype k"),
        Line2D([0], [0], marker="o", ls="None", markerfacecolor="0.6", markeredgecolor="0.3", markersize=4,
               label="variant k.j"),
        Line2D([0], [0], marker="o", ls="None", markerfacecolor="red", markeredgecolor="black", markersize=4.5,
               label=r"draw from $\gamma_k(x)\,\gamma_{j|k}(x)$"),
        Line2D([0], [0], marker="o", ls="None", markerfacecolor="none", markeredgecolor="red", markersize=6,
               label="sample: one of the\nvariant's training units"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=4.6,
              handletextpad=0.3, columnspacing=0.8)


def _feature_index(feature_names, name):
    """Return the index of a waveform feature, with optional alias support.

    Parameters
    ----------
    feature_names : sequence of str
    name : str | sequence[str]
        If a sequence is provided, the first matching alias is used.
    """
    names = list(feature_names)

    if isinstance(name, (tuple, list)):
        for alias in name:
            if alias in names:
                return names.index(alias)
        raise KeyError(
            f"None of the aliases {tuple(name)!r} are present. "
            f"Available={names}"
        )

    if name not in names:
        raise KeyError(f"Required feature {name!r} is absent. Available={names}")
    return names.index(name)


def _panel_d_distributions(bundle, fig_cfg):
    """Compute observed vs final-model feature distributions for panel d."""
    data = bundle.data
    rng = np.random.default_rng(int(fig_cfg.seed) + 303)

    features = get_model_space_waveform_features(data, bundle.cfg)

    # (feature, title, display scale, quantum): a landmark-time difference is a whole number of
    # samples, so its histogram bins are laid on the sample grid.
    sample_s = 1.0 / float(bundle.cfg.waveform_sampling_rate_hz)
    requested_features = [
        ("peak_to_trough_ratio_log", "Peak/trough ratio (log)", 1.0, 0.0),
        ("spike_width_secs", "Spike width (ms)", 1e3, sample_s),
        # Model-space waveforms are max-abs normalised: amplitude per ms, as in the unit-model validation figure.
        ("repolarisation_slope", "Repolarization slope (norm. amp./ms)", 1e-3, 0.0),
    ]
    selected = [
        _feature_index(data.waveform_feature_names, key) for key, _, _, _ in requested_features
    ]

    test = np.flatnonzero(data.split == 2)

    # The prepared Cosmos labels are canonical positive IDs, as acronym2id returns them; compare
    # absolute IDs so anatomical identity is preserved independently of hemisphere sign.
    br = BrainRegions()

    out = {
        "_feature_titles": [title for _, title, _, _ in requested_features],
        "_feature_scales": [scale for _, _, scale, _ in requested_features],
        "_feature_quanta": [quantum for _, _, _, quantum in requested_features],
    }
    print("[unit_level_atlas panel d] held-out units by requested Cosmos region:")

    cosmos_test = np.abs(np.asarray(data.cosmos_ids[test], dtype=np.int64))

    for region in fig_cfg.panel_d_regions:
        rid = br.acronym2id(region)
        if not len(rid):
            raise KeyError(f"Unknown BrainRegions acronym {region!r}.")
        rid = int(rid[0])
        ids = test[cosmos_test == rid]

        print(f"  {region}: n_test_units={len(ids):,}, canonical_region_id={rid}")

        if len(ids) == 0:
            out[region] = None
            continue

        # Training units drawn by the model at each held-out unit's position: a sub-type from the
        # sub-type weights of its context, then one of the sub-type's members.
        _, rows = bundle.readout.draw(
            bundle.context_model.weights(ids), int(fig_cfg.panel_d_samples_per_unit), rng
        )
        pred_feat = bundle.readout.features[rows.ravel()]

        obs = np.asarray(features[ids][:, selected], dtype=np.float32)
        pred = np.asarray(pred_feat[:, selected], dtype=np.float32)

        if obs.size == 0 or pred.size == 0:
            out[region] = None
            continue

        out[region] = {
            "observed": obs,
            "predicted": pred,
        }

    n_present = sum(
        (region in out) and (out[region] is not None)
        for region in fig_cfg.panel_d_regions
    )
    if n_present == 0:
        unique_ids, counts = np.unique(
            np.abs(np.asarray(data.cosmos_ids[test], dtype=np.int64)),
            return_counts=True,
        )
        top = sorted(
            zip(unique_ids.tolist(), counts.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )[:15]
        raise RuntimeError(
            "Panel d found zero held-out units in all requested Cosmos regions. "
            "This indicates a region-ID mismatch rather than a plotting problem. "
            f"Most common held-out Cosmos IDs are: {top}"
        )

    return out


PANEL_D_CACHE_VERSION = 11  # 11: repolarization instead of depolarization slope


def _model_tag(bundle) -> str:
    """Short content hash of the loaded release (its checksums.json), for cache keys."""
    checksums = Path(bundle.model_root) / "checksums.json"
    if checksums.exists():
        return hashlib.sha1(checksums.read_bytes()).hexdigest()[:12]
    return Path(bundle.model_root).name


def _cached_panel_d_distributions(bundle, fig_cfg):
    """Load or compute panel-d distributions with cache validation.

    Version 1 of the cache could preserve an all-None payload indefinitely,
    which made panel d appear completely blank.  Version 2 rejects those stale
    caches and recomputes automatically.
    """
    cache_dir = Path(fig_cfg.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_path = (
        cache_dir
        / f"unit_level_atlas_panel_d_v{PANEL_D_CACHE_VERSION}_{fig_cfg.revision}_{_model_tag(bundle)}.npz"
    )

    if cache_path.exists() and not bool(fig_cfg.recompute_cache):
        print(f"[unit_level_atlas] loading cached panel-d data: {cache_path}")
        payload = np.load(cache_path, allow_pickle=False)

        cache_version = int(
            np.asarray(
                payload["cache_version"]
                if "cache_version" in payload.files
                else -1
            ).item()
        )

        valid_cache = cache_version == PANEL_D_CACHE_VERSION
        out = {}

        if valid_cache:
            for region in fig_cfg.panel_d_regions:
                present_key = f"{region}__present"
                obs_key = f"{region}__observed"
                pred_key = f"{region}__predicted"

                if present_key not in payload.files:
                    valid_cache = False
                    break

                present = bool(np.asarray(payload[present_key]).item())

                if not present:
                    out[region] = None
                    continue

                if obs_key not in payload.files or pred_key not in payload.files:
                    valid_cache = False
                    break

                observed = np.asarray(payload[obs_key], dtype=np.float32)
                predicted = np.asarray(payload[pred_key], dtype=np.float32)

                if observed.size == 0 or predicted.size == 0:
                    valid_cache = False
                    break

                out[region] = {
                    "observed": observed,
                    "predicted": predicted,
                }

        # A cache with no drawable region is invalid even if structurally valid.
        if valid_cache and any(block is not None for block in out.values()):
            if "feature_titles" in payload.files:
                out["_feature_titles"] = list(np.asarray(payload["feature_titles"]).astype(str))
            if "feature_scales" in payload.files:
                out["_feature_scales"] = list(np.asarray(payload["feature_scales"], dtype=float))
            if "feature_quanta" in payload.files:
                out["_feature_quanta"] = list(np.asarray(payload["feature_quanta"], dtype=float))
            return out

        print(
            "[unit_level_atlas] panel-d cache is stale/empty/incompatible; "
            "recomputing it."
        )

    print("[unit_level_atlas] computing panel-d distributions")
    out = _panel_d_distributions(bundle, fig_cfg)

    save_payload = {
        "cache_version": np.asarray(PANEL_D_CACHE_VERSION, dtype=np.int64),
        "revision": np.asarray(str(fig_cfg.revision)),
        "samples_per_unit": np.asarray(
            int(fig_cfg.panel_d_samples_per_unit),
            dtype=np.int64,
        ),
    }

    if "_feature_titles" in out:
        save_payload["feature_titles"] = np.asarray(
            out["_feature_titles"],
            dtype="U",
        )
    if "_feature_scales" in out:
        save_payload["feature_scales"] = np.asarray(
            out["_feature_scales"],
            dtype=np.float32,
        )
    if "_feature_quanta" in out:
        save_payload["feature_quanta"] = np.asarray(out["_feature_quanta"], dtype=np.float64)

    for region in fig_cfg.panel_d_regions:
        block = out.get(region)

        save_payload[f"{region}__present"] = np.asarray(
            block is not None,
            dtype=np.bool_,
        )

        if block is not None:
            save_payload[f"{region}__observed"] = np.asarray(
                block["observed"],
                dtype=np.float32,
            )
            save_payload[f"{region}__predicted"] = np.asarray(
                block["predicted"],
                dtype=np.float32,
            )

    np.savez_compressed(cache_path, **save_payload)
    print(f"[unit_level_atlas] saved panel-d cache: {cache_path}")

    return out


def draw_panel_d(fig, spec, bundle, fig_cfg):
    """Observed vs model (hierarchical GMM, members readout) feature distributions.

    Each feature row shares one y-axis range across brain regions so density
    magnitudes are directly comparable between columns.
    """
    distributions = _cached_panel_d_distributions(bundle, fig_cfg)
    regions = list(fig_cfg.panel_d_regions)
    panel_bbox = spec.get_position(fig)

    feature_titles = list(
        distributions.get(
            "_feature_titles",
            ["Peak/trough ratio (log)", "Spike width (ms)", "Repolarization slope (norm. amp./ms)"],
        )
    )
    feature_scales = list(
        distributions.get("_feature_scales", [1.0, 1e3, 1e-3])
    )
    feature_quanta = list(distributions.get("_feature_quanta", [0.0] * len(feature_scales)))
    n_rows = len(feature_titles)

    # Precompute the line data. This lets us obtain a single y-limit per
    # feature row before creating any subplot.
    plot_data = {}
    row_ymax = np.zeros(n_rows, dtype=float)

    for col, region in enumerate(regions):
        block = distributions.get(region)
        if block is None:
            continue

        for row, scale in enumerate(feature_scales):
            obs = np.asarray(block["observed"][:, row], dtype=float) * float(scale)
            pred = np.asarray(block["predicted"][:, row], dtype=float) * float(scale)

            obs = obs[np.isfinite(obs)]
            pred = pred[np.isfinite(pred)]
            if len(obs) == 0 or len(pred) == 0:
                continue

            vals = np.concatenate([obs, pred])
            lo, hi = np.quantile(vals, [0.005, 0.995])
            if hi <= lo:
                hi = lo + 1e-8

            quantum = float(feature_quanta[row]) * float(scale)
            if quantum > 0:
                # Whole samples per bin, edges half-way between grid values: no aliasing comb.
                step = quantum * max(1, int(np.ceil((hi - lo) / quantum / 40)))
                first = (np.floor(lo / quantum) - 0.5) * quantum
                bins = np.arange(first, hi + step, step)
            else:
                bins = np.linspace(lo, hi, 40)
            centers = 0.5 * (bins[:-1] + bins[1:])
            obs_density, _ = np.histogram(obs, bins=bins, density=True)
            pred_density, _ = np.histogram(pred, bins=bins, density=True)

            plot_data[(row, col)] = {
                "centers": centers,
                "observed": obs_density,
                "predicted": pred_density,
            }

            local_max = max(
                float(np.nanmax(obs_density)) if len(obs_density) else 0.0,
                float(np.nanmax(pred_density)) if len(pred_density) else 0.0,
            )
            row_ymax[row] = max(row_ymax[row], local_max)

    # A small headroom prevents the tallest curve from touching the top.
    row_ymax = np.where(row_ymax > 0, row_ymax * 1.08, 1.0)

    gs = GridSpecFromSubplotSpec(
        n_rows,
        len(regions),
        subplot_spec=spec,
        hspace=0.30,
        wspace=0.28,
    )

    first_drawable = None

    for col, region in enumerate(regions):
        block = distributions.get(region)

        for row, feature_title in enumerate(feature_titles):
            ax = fig.add_subplot(gs[row, col])

            if block is None or (row, col) not in plot_data:
                ax.axis("off")
                if row == 0 and block is None:
                    ax.text(
                        0.5,
                        0.5,
                        f"{region}\nno held-out units",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=6,
                    )
                continue

            if first_drawable is None:
                first_drawable = ax

            payload = plot_data[(row, col)]
            ax.plot(
                payload["centers"],
                payload["observed"],
                lw=1.2,
                label="Observed",
            )
            ax.plot(
                payload["centers"],
                payload["predicted"],
                lw=1.2,
                ls="--",
                label="Model (hierarchical GMM)",
            )

            # Same density scale across all regions in this feature row.
            ax.set_ylim(0.0, float(row_ymax[row]))

            if row == 0:
                ax.set_title(region)

            if col == 0:
                ax.set_ylabel("Density", fontsize=6)

            ax.set_xlabel(feature_title, fontsize=6, labelpad=1)
            ax.tick_params(axis="x", labelsize=5, pad=1)
            ax.tick_params(axis="y", labelsize=5, pad=1)
            ax.spines[["top", "right"]].set_visible(False)

    if first_drawable is None:
        raise RuntimeError(
            "Panel d has no drawable region after distribution computation."
        )

    handles, labels = first_drawable.get_legend_handles_labels()
    if handles:
        # Centred above panel d, held by one of its axes so that the panel letter goes above it.
        first_drawable.legend(
            handles,
            labels,
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, float(panel_bbox.y1) + 0.022),
            bbox_transform=fig.transFigure,
        )



def make_figure(fig_cfg=FigureConfig()):
    figure_style()
    bundle = unit_release(
        fig_cfg.repo_id,
        fig_cfg.revision,
        prepared_data_dir=fig_cfg.prepared_data_dir,
    )
    cfg = bundle.cfg
    data = bundle.data
    ba = AllenAtlas()
    negative_mask = negative_dominant_mask(data.waveforms)

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0] * 1.08, 10.2)
    outer = fig.add_gridspec(3, 1, height_ratios=[2.20, 2.15, 3.75], hspace=0.16)

    first = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.38, 0.62], wspace=0.07)
    panels = {}

    def drawn(label, draw, *args, **kwargs):  # the axes a panel's function adds
        n = len(fig.axes)
        draw(*args, **kwargs)
        panels[label] = fig.axes[n:]

    drawn("a", draw_panel_a, fig, first[0], data, cfg, fig_cfg, ba, negative_mask)
    drawn("b", draw_panel_b, fig, first[1], data, cfg, fig_cfg, ba, negative_mask)

    ax_c = fig.add_subplot(outer[1])
    drawn("c", draw_panel_c, fig, ax_c, bundle, seed=fig_cfg.seed)
    panels["c"] = [ax_c] + panels["c"]
    drawn("d", draw_panel_d, fig, outer[2], bundle, fig_cfg)

    fig.subplots_adjust(left=0.062, right=0.988, top=0.989, bottom=0.055)
    for label, axes in panels.items():
        panel_label(axes, label)
    place_panel_labels(fig)
    fig_cfg.save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_cfg.save_path, dpi=fig_cfg.dpi, bbox_inches="tight", pad_inches=0.004)
    fig.savefig(fig_cfg.save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.004)
    plt.close(fig)
    print(f"saved: {fig_cfg.save_path}")


if __name__ == "__main__":
    make_figure()