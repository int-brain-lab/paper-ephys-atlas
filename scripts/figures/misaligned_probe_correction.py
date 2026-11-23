"""The misaligned-probe correction figure: the histology-based auto-alignment of one insertion whose
human alignment is wrong.

a. The registered red-channel histology along the insertion's histology trace.
b. The histology trace (the IBL histology track through the insertion's picks).
c. The channels of the human alignment and of the planned trajectory.
d. The channels as the auto-alignment places them.
e. Three features per group along the probe: recorded, and predicted by the atlas at the ElectRA
   (automated) and at the manual channel positions, with the Cosmos regions of both.

The alignment is the one the ibleatools runner saved for this insertion in its dataset-wide run
(``scripts/run_alignment_dataset.py``: ``ephysatlas.alignment.align_histology``, as in the
auto-alignment figure and the alignment GUI), with the channel-level release of ``_release.py``.
"""
from pathlib import Path
from typing import Optional

import warnings

import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator
from one.api import ONE

from iblatlas.atlas import AllenAtlas
from ibl_alignment_gui.loaders.histology_loader import (
    download_histology_data,
    NrrdSliceLoader,
)
from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephys_atlas.paths import RESULTS_DIR
from ephysatlas.alignment.data import HistologyTraces, load_probe
from ephysatlas.alignment.geometry import region_ids, valid_xyz_mask
from ephysatlas.alignment.models import ChannelModel
from ephysatlas.spatial_encoder.utils import FEATURE_LIST

from _release import (
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_TAG,
    VINTAGE,
    check_features,
    draw_atlas_slice,
    figures_dir as FIGURES_DIR,
)
from _panel_labels import panel_label, place_panel_labels
from auto_alignment import (
    _label_region_runs,
    _plot_region_id_stripe,
    debug_from_result,
    histology_result,
)

# The example: an insertion the quality control marks bad at level L3 for its channel positions
# (the depth and track tests), so the release never trained on it. ElectRA places it about 1 mm
# deeper along its histology track than the manual alignment, at the planned insertion depth, and
# the recording follows the prediction there: closer for 41 of the 43 features (main() prints it).
TARGET_PID = "c3ef78d5-7c75-48a4-96b7-f8ecc91c2eca"
# Panel a: arrows point at the track, at these fractions of the traced length from its top.
PANEL_A_ARROWS_AT = (0.25, 0.75)
# The runner's dataset-wide alignments (ibleatools scripts/run_alignment_dataset.py)
DATASET_ALIGNMENTS = RESULTS_DIR / "alignment" / f"dataset_{CHANNEL_MODEL_TAG}"

# Panel e: three features of each group.
PANEL_E_FEATURE_GROUPS = {
    "LFP": [
        "rms_lf",
        "psd_alpha",
        "psd_gamma",
    ],
    "AP": [
        "rms_ap",
        "alpha_mean",
        "alpha_std",
    ],
    "Waveform": [
        "repolarisation_slope",
        "peak_to_trough_ratio_log",
        "spike_width_secs",
    ],
}

PANEL_E_DISPLAY_NAMES = {
    "rms_lf": "RMS LF (dB)",
    "psd_alpha": "PSD alpha (dB)",
    "psd_gamma": "PSD gamma (dB)",
    "rms_ap": "RMS AP (dB)",
    "alpha_mean": "Alpha mean",
    "alpha_std": "Alpha std",
    "repolarisation_slope": "Repolarization",
    "peak_to_trough_ratio_log": "Log P/T ratio",
    "spike_width_secs": "Spike width (ms)",
}
# Display scale of panel e (feature units -> axis units).
PANEL_E_SCALE = {"spike_width_secs": 1e3}

# One meaning per color: the manual alignment is blue in panel c and panel e, the ElectRA alignment
# green in panel d and panel e, the recording black.
COLOR_MANUAL = "tab:blue"
COLOR_ELECTRA = "tab:green"
COLOR_RECORDED = "black"


def _resolve_lab_name(session: dict) -> str:
    lab = session.get("lab")
    if isinstance(lab, dict):
        name = lab.get("name") or lab.get("nickname")
        if name:
            return str(name)
    if isinstance(lab, str):
        return lab.rstrip("/").split("/")[-1]
    raise RuntimeError(f"Could not determine laboratory from session: {lab}")


def _robust_normalize_gray(
    image: np.ndarray,
    *,
    low_percentile: float = 1.0,
    high_percentile: float = 99.8,
) -> np.ndarray:
    x = np.asarray(image, dtype=np.float32)
    good = np.isfinite(x)
    if not good.any():
        return np.zeros_like(x, dtype=np.float32)

    vals = x[good]
    lo = float(np.percentile(vals, low_percentile))
    hi = float(np.percentile(vals, high_percentile))
    if not np.isfinite(lo):
        lo = float(np.nanmin(vals))
    if not np.isfinite(hi):
        hi = float(np.nanmax(vals))
    if hi <= lo:
        hi = lo + 1.0

    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    x[~good] = 0.0
    return x


def registered_red_histology(*, pid: str, trace: np.ndarray, one: ONE, brain_atlas: AllenAtlas) -> np.ndarray:
    """
    Resolve the PID to subject/lab, download the registered IBL histology
    volumes when not already cached, and extract the red-channel plane passing
    through the histology trace (as the alignment GUI does), normalised to [0, 1].
    """
    insertion = one.alyx.rest("insertions", "read", id=str(pid))
    if insertion is None:
        raise RuntimeError(f"Could not retrieve insertion PID={pid}")

    session = one.alyx.rest("sessions", "read", id=insertion["session"])
    subject = str(session["subject"])
    laboratory = _resolve_lab_name(session)
    print(
        f"[misaligned_probe_correction] histology: subject={subject}, lab={laboratory}, "
        f"probe={insertion.get('name', '')}; trace of {len(trace)} samples"
    )

    paths, histology_dir = download_histology_data(
        subject=subject,
        laboratory=laboratory,
    )
    if paths is None:
        raise RuntimeError(
            f"No registered histology found for subject={subject}, lab={laboratory}"
        )

    slices = NrrdSliceLoader(Path(histology_dir), brain_atlas).get_slices(trace)
    red_info = slices.get("Histology red")
    if red_info is None:
        raise RuntimeError(
            f"No red histology channel was returned. Available slices: {list(slices)}"
        )

    # The slice is ML x trace sample; turned so that the trace runs down the panel (drawn with
    # origin="lower": its top at the top).
    return np.rot90(_robust_normalize_gray(np.asarray(red_info["slice"], dtype=np.float32)))


def _valid_xyz(xyz) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float32)
    return xyz[valid_xyz_mask(xyz)]


def _slice_coord_um(*xyz_arrays) -> int:
    vals = []
    for xyz in xyz_arrays:
        xyz = _valid_xyz(xyz)
        if len(xyz):
            vals.append(xyz[:, 1])
    if not vals:
        return 0
    return int(np.nanmedian(np.concatenate(vals)) * 1e6)


def _draw_empty_coronal_slice(
    ax,
    *,
    brain_atlas,
    coord_um: int,
):
    """
    Draw the region boundaries of the Allen coronal slice, as in the auto-alignment figure.
    Trajectory xyz coordinates are then drawn on top with ordinary matplotlib
    scatter calls.
    """
    draw_atlas_slice(ax, brain_atlas, coord_um)

    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)


def _scatter_xyz_on_coronal(
    ax,
    xyz_m,
    *,
    color,
    label: Optional[str] = None,
    s: float = 7.0,
    alpha: float = 0.95,
):
    """Scatter x/z coordinates on the already-created coronal slice."""
    xyz = _valid_xyz(xyz_m)
    if len(xyz) == 0:
        return

    xyz_um = np.asarray(xyz, dtype=float) * 1e6

    ax.scatter(
        xyz_um[:, 0],
        xyz_um[:, 2],
        s=s,
        color=color,
        edgecolors="none",
        alpha=alpha,
        label=label,
        zorder=10,
    )


def _plot_points_trajectory(
    ax,
    xyz_m,
    *,
    brain_atlas,
    coord_um: int,
    title: str,
    color,
    label: Optional[str] = None,
):
    """
    Empty Allen coronal slice + scatter plot of trajectory xyz coordinates.
    """
    xyz = _valid_xyz(xyz_m)
    if len(xyz) == 0:
        ax.text(0.5, 0.5, "No valid trajectory", ha="center", va="center")
        ax.set_title(title)
        return

    _draw_empty_coronal_slice(
        ax,
        brain_atlas=brain_atlas,
        coord_um=coord_um,
    )

    _scatter_xyz_on_coronal(
        ax,
        xyz,
        color=color,
        label=label,
        s=7.0,
    )

    ax.set_title(title, pad=3)
    ax.set_aspect("equal", adjustable="box")

    if label:
        ax.legend(frameon=False, loc="lower left", fontsize=5.5)


def _plot_two_trajectories(
    ax,
    xyz_a,
    xyz_b,
    *,
    brain_atlas,
    coord_um: int,
    title: str,
):
    """
    Empty Allen coronal slice + two trajectory scatter plots.
    """
    _draw_empty_coronal_slice(
        ax,
        brain_atlas=brain_atlas,
        coord_um=coord_um,
    )

    _scatter_xyz_on_coronal(
        ax,
        xyz_a,
        color=COLOR_MANUAL,
        label="Manual alignment",
        s=7.0,
    )
    _scatter_xyz_on_coronal(
        ax,
        xyz_b,
        color="tab:orange",
        label="Planned trajectory",
        s=7.0,
    )

    ax.set_title(title, pad=3)
    ax.set_aspect("equal", adjustable="box")
    # A white box keeps the legend readable over the slice outline.
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, loc="upper left",
              bbox_to_anchor=(0.0, 1.0), fontsize=5.5)


def depth_rows(axial_um, *arrays):
    """Average the channels at each depth of the probe (Neuropixels 1.0 has two per row).

    Returns:
        (depths_um, rows): the depths, top of the probe first, and each array averaged per depth
        (NaN where no channel of the row has a value).
    """
    axial = np.asarray(axial_um, dtype=float)
    depths = np.unique(axial[np.isfinite(axial)])[::-1]
    rows = []
    for a in arrays:
        a = np.asarray(a, dtype=float)
        out = np.full((len(depths),) + a.shape[1:], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # rows without any value stay NaN
            for r, d in enumerate(depths):
                out[r] = np.nanmean(a[axial == d], axis=0)
        rows.append(out)
    return depths, rows


def _plot_feature_profile(ax, *, recorded, pred_aligned, pred_manual, xlabel):
    """One feature along the probe (rows top first): the recording and the atlas predictions at the
    two sets of channel positions."""
    rows = np.arange(len(recorded))
    ax.plot(pred_manual, rows, color=COLOR_MANUAL, lw=0.9, label="Predicted at the manual alignment")
    ax.plot(pred_aligned, rows, color=COLOR_ELECTRA, lw=0.9, label="Predicted at the ElectRA alignment")
    ax.plot(recorded, rows, color=COLOR_RECORDED, lw=0.7, label="Recorded")
    # The axis spans both predictions and the recording's 5th-95th percentiles, so that a few
    # extreme rows (e.g. at the tip) do not flatten the profiles; such rows run off the axis.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanmin([np.nanmin(pred_manual), np.nanmin(pred_aligned), np.nanpercentile(recorded, 5)])
        hi = np.nanmax([np.nanmax(pred_manual), np.nanmax(pred_aligned), np.nanpercentile(recorded, 95)])
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(xlabel, fontsize=5.5, labelpad=1)
    ax.tick_params(labelsize=5, length=2, pad=1)
    ax.tick_params(axis="y", labelleft=False, left=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(3))


def fit_summary(recorded, pred_aligned, pred_manual, scale) -> dict:
    """Per feature, the correlation over depth rows of the recording with each prediction, and the
    median absolute error in units of the model's feature scale (rows where all three are finite)."""
    out = {}
    for k in range(recorded.shape[1]):
        r, a, m = recorded[:, k], pred_aligned[:, k], pred_manual[:, k]
        g = np.isfinite(r) & np.isfinite(a) & np.isfinite(m)
        if g.sum() < 3:
            continue
        out[k] = dict(
            r_aligned=float(np.corrcoef(r[g], a[g])[0, 1]),
            r_manual=float(np.corrcoef(r[g], m[g])[0, 1]),
            mae_aligned=float(np.median(np.abs(r[g] - a[g])) / scale[k]),
            mae_manual=float(np.median(np.abs(r[g] - m[g])) / scale[k]),
        )
    return out


def plot_misaligned_probe_correction(
    *,
    red_histology,
    traced_xyz,
    debug,
    planned_xyz,
    model,
    feature_list,
    brain_atlas,
    profiles: dict,
    save_path: Path,
    dpi: int = 600,
):
    """
    The misaligned-probe correction figure: example correction of a misaligned probe.

      a. Registered red-channel histology image (grayscale; 2:1 display ratio).
      b. The histology trace (IBL histology track through the picks) as xyz scatter on CCF.
      c. Manually aligned channels and planned trajectory as xyz scatters.
      d. ElectRA (automated) alignment as xyz scatter.
      e. Three features of each group along the probe: recorded, and predicted at the ElectRA and
         at the manual channel positions; Cosmos regions of both alignments alongside.

    ``profiles`` (from :func:`panel_e_profiles`): ``axial_um`` [C], ``recorded``, ``pred_aligned``,
    ``pred_manual`` [C, F] in feature units (model feature order), ``aligned_xyz``, ``manual_xyz``
    [C, 3] (m).
    """
    figure_style()

    out = debug["alignment_out"]

    # Per-channel xyz arrays for panels c/d, and the histology trace (top to bottom) of panel b.
    true_xyz = np.asarray(debug["xyz_histology"], dtype=float)
    model_xyz = np.asarray(out["est_xyz"], dtype=float)
    planned_xyz = np.asarray(planned_xyz, dtype=float)
    trace_xyz = np.asarray(out["xyz_samples_ext"], dtype=float)

    # Panel e: per depth row of the probe (top first), the recording and the predictions at the two
    # sets of channel positions, and the Cosmos regions of both (at the mean position of each row).
    depths_um, (rec_rows, aligned_rows, manual_rows, aligned_xyz_rows, manual_xyz_rows) = depth_rows(
        profiles["axial_um"],
        profiles["recorded"],
        profiles["pred_aligned"],
        profiles["pred_manual"],
        profiles["aligned_xyz"],
        profiles["manual_xyz"],
    )

    def _cosmos_rows(xyz_rows):
        rids = np.full(len(xyz_rows), np.nan)
        ok = np.isfinite(xyz_rows).all(axis=1)
        rids[ok] = region_ids(brain_atlas, xyz_rows[ok], "Cosmos")
        return rids

    manual_rids = _cosmos_rows(manual_xyz_rows)
    aligned_rids = _cosmos_rows(aligned_xyz_rows)

    # Validate the nine requested features against the released feature order.
    selected = [
        feat
        for group in PANEL_E_FEATURE_GROUPS.values()
        for feat in group
    ]
    feature_list = list(map(str, feature_list))
    missing = [f for f in selected if f not in feature_list]
    if missing:
        raise RuntimeError(
            "The released model does not contain all requested panel-e features: "
            f"{missing}. Available features: {feature_list}"
        )

    feature_to_idx = {name: i for i, name in enumerate(feature_list)}

    print("[misaligned_probe_correction] panel-e feature indices:")
    for group_name, feats in PANEL_E_FEATURE_GROUPS.items():
        print(f"  {group_name}:")
        for feat in feats:
            print(f"    {feature_to_idx[feat]:02d} -> {feat}")

    coord_um = _slice_coord_um(
        trace_xyz,
        true_xyz,
        planned_xyz,
        model_xyz,
    )

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 7.7)
    # Set the margins first: panel e places its titles in figure coordinates read from the
    # grid, which a later subplots_adjust would move away from the columns they label.
    fig.subplots_adjust(
        left=0.055,
        right=0.985,
        top=0.965,
        bottom=0.055,
    )

    outer = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.0, 1.0, 1.25],
        width_ratios=[1, 1],
        hspace=0.32,
        wspace=0.20,
    )

    # ------------------------------------------------------------------
    # a. Red histology channel in grayscale; requested 2:1 W:H panel.
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    ax_a.imshow(
        red_histology,
        cmap="gray",
        origin="lower",
        interpolation="nearest",
        aspect="auto",
    )
    ax_a.set_box_aspect(0.5)
    ax_a.set_title("Registered red-channel histology", pad=3)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for s in ax_a.spines.values():
        s.set_visible(False)
    panel_label(ax_a, "a")

    # Red arrows point at the track, at PANEL_A_ARROWS_AT of the traced length. The image rows are
    # the trace samples (top of the trace at the top) and its columns the atlas ML voxels, so the
    # trace sits at column x2i(x) of each row.
    n_rows, n_cols = red_histology.shape
    track_cols = brain_atlas.bc.x2i(np.asarray(traced_xyz, dtype=float)[:, 0])
    for frac in PANEL_A_ARROWS_AT:
        k = int(round(frac * (n_rows - 1)))
        x_track, y_track = (track_cols[k] + 0.5) / n_cols, 1.0 - (k + 0.5) / n_rows
        ax_a.annotate(
            "",
            xy=(x_track + 0.025, y_track),
            xytext=(x_track + 0.12, y_track),
            xycoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>",
                color="red",
                lw=2.0,
                mutation_scale=14,
            ),
            zorder=20,
        )

    # ------------------------------------------------------------------
    # b. The histology trace the alignment searches along.
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    _plot_points_trajectory(
        ax_b,
        trace_xyz,
        brain_atlas=brain_atlas,
        coord_um=coord_um,
        title="Inferred histological trace",
        color="tab:red",
    )
    panel_label(ax_b, "b")

    # ------------------------------------------------------------------
    # c. Manually aligned vs planned trajectories.
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    _plot_two_trajectories(
        ax_c,
        true_xyz,
        planned_xyz,
        brain_atlas=brain_atlas,
        coord_um=coord_um,
        title="Manually aligned and planned trajectories",
    )
    panel_label(ax_c, "c")

    # ------------------------------------------------------------------
    # d. ElectRA-inferred trajectory.
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    _plot_points_trajectory(
        ax_d,
        model_xyz,
        brain_atlas=brain_atlas,
        coord_um=coord_um,
        title="ElectRA-inferred trajectory",
        color=COLOR_ELECTRA,
    )
    panel_label(ax_d, "d")

    # ------------------------------------------------------------------
    # e. Cosmos regions of both alignments, then three features of each group along the probe.
    # ------------------------------------------------------------------
    gap = 0.28
    widths = [0.5, 0.5, 0.3] + [1, 1, 1, gap, 1, 1, 1, gap, 1, 1, 1]
    gs_e = GridSpecFromSubplotSpec(1, len(widths), subplot_spec=outer[2, :], width_ratios=widths,
                                   wspace=0.18)
    ax_man_reg = fig.add_subplot(gs_e[0, 0])
    ax_ele_reg = fig.add_subplot(gs_e[0, 1], sharey=ax_man_reg)
    # Stripes named below, like the features; one "Cosmos" header above, like the feature groups.
    for ax, rids, name in ((ax_man_reg, manual_rids, "Manual"), (ax_ele_reg, aligned_rids, "ElectRA")):
        _plot_region_id_stripe(ax, rids, brain_atlas, "")
        _label_region_runs(ax, rids, brain_atlas, min_rows=15)
        ax.set_xlabel(name, fontsize=5.5, labelpad=3)
    # Depth along the probe on the first stripe: rows are 20 um apart, top first.
    tick_mm = np.arange(0, depths_um.max() / 1000 + 1e-9, 1.0)
    ax_man_reg.set_yticks([int(np.argmin(np.abs(depths_um - t * 1000))) for t in tick_mm])
    ax_man_reg.set_yticklabels([f"{t:.0f}" for t in tick_mm])
    ax_man_reg.tick_params(axis="y", left=True, labelleft=True, labelsize=5, length=2, pad=1)
    ax_man_reg.set_ylabel("Distance from the probe tip (mm)", fontsize=5.5, labelpad=2)
    ax_ele_reg.tick_params(axis="y", left=False, labelleft=False)

    slots = [3, 4, 5, 7, 8, 9, 11, 12, 13]
    col_axes = []
    for slot, feat in zip(slots, selected):
        k = feature_to_idx[feat]
        scale = PANEL_E_SCALE.get(feat, 1.0)
        ax = fig.add_subplot(gs_e[0, slot], sharey=ax_man_reg)
        _plot_feature_profile(
            ax,
            recorded=rec_rows[:, k] * scale,
            pred_aligned=aligned_rows[:, k] * scale,
            pred_manual=manual_rows[:, k] * scale,
            xlabel=PANEL_E_DISPLAY_NAMES.get(feat, feat),
        )
        col_axes.append(ax)
    ax_man_reg.set_ylim(len(depths_um) - 0.5, -0.5)

    # Above each feature: the correlation over the depth rows of the recording with the prediction
    # at the ElectRA (green) and at the manual (blue) positions (fit_summary, as main() prints it).
    fits = fit_summary(rec_rows, aligned_rows, manual_rows, np.asarray(model.e_std, dtype=float))
    for slot, feat in zip(slots, selected):
        m = fits.get(feature_to_idx[feat])
        if m is None:
            continue
        bb = gs_e[0, slot].get_position(fig)
        xc = (bb.x0 + bb.x1) / 2
        for dy, key, color in ((0.017, "r_aligned", COLOR_ELECTRA), (0.004, "r_manual", COLOR_MANUAL)):
            fig.text(xc, bb.y1 + dy, f"r = {m[key]:.2f}", ha="center", va="bottom", fontsize=5, color=color)

    # Group labels above the region stripes and each set of three features.
    headers = [("Cosmos", 0, 1, ax_man_reg)] + [
        (name, slots[3 * i], slots[3 * i + 2], col_axes[3 * i])
        for i, name in enumerate(PANEL_E_FEATURE_GROUPS)
    ]
    for group_name, first_slot, last_slot, owner in headers:
        bb_first = gs_e[0, first_slot].get_position(fig)
        bb_last = gs_e[0, last_slot].get_position(fig)
        owner.text(
            (bb_first.x0 + bb_last.x1) / 2,
            bb_first.y1 + 0.034,  # above the correlations of each feature
            group_name,
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            transform=fig.transFigure,
        )
    # One legend for the three lines, below the panel.
    handles, labels = col_axes[0].get_legend_handles_labels()
    bb_e = outer[2, :].get_position(fig)
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, frameon=False, fontsize=5.5,
               bbox_to_anchor=(0.5, bb_e.y0 - 0.028), handlelength=1.6, columnspacing=1.4)

    panel_label(ax_man_reg, "e")
    place_panel_labels(fig)

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    print(f"[misaligned_probe_correction] saved {save_path.resolve()}")
    return fig


def panel_e_profiles(result, probe: dict, model) -> dict:
    """Panel e inputs: the recording of each channel and the atlas predictions at its ElectRA
    (automated) and at its manual position, in feature units and the model's feature order.

    The predictions at both positions come from the same call (the released model's prediction,
    with the insertion's own channels excluded from the neighbours), so they differ only by where
    the channels are placed.
    """
    if list(map(str, result.feature_names)) != list(map(str, model.features)):
        raise RuntimeError("the saved alignment's features are not in the model's order")
    recorded = np.asarray(result.recorded, dtype=float).copy()
    valid = np.asarray(result.valid, dtype=bool)
    # The probe's rows must be the alignment's rows (both top of the probe first).
    probe_features = np.asarray(probe["features"], dtype=float)
    idx = [FEATURE_LIST.index(f) for f in model.features]
    same = np.isfinite(recorded) & valid[:, None]
    if not np.allclose(recorded[same], probe_features[:, idx][same], rtol=1e-4, atol=1e-6):
        raise RuntimeError("the feature release and the saved alignment order the channels differently")
    recorded[~valid] = np.nan

    aligned_xyz = np.asarray(result.channel_xyz, dtype=float)
    manual_xyz = np.asarray(probe["human_xyz"], dtype=float)
    pred_aligned = np.full_like(recorded, np.nan)
    pred_manual = np.full_like(recorded, np.nan)
    ok_a, ok_m = valid_xyz_mask(aligned_xyz), valid_xyz_mask(manual_xyz)
    pred_aligned[ok_a] = model.predict(aligned_xyz[ok_a], TARGET_PID)
    pred_manual[ok_m] = model.predict(manual_xyz[ok_m], TARGET_PID)
    aligned_xyz[~ok_a] = np.nan
    manual_xyz[~ok_m] = np.nan

    # The fit is measured on the depth rows that panel e draws.
    _, (rec_rows, aligned_rows, manual_rows) = depth_rows(probe["axial_um"], recorded, pred_aligned, pred_manual)
    summary = fit_summary(rec_rows, aligned_rows, manual_rows, np.asarray(model.e_std, dtype=float))
    print("[misaligned_probe_correction] recording vs prediction, per feature (r; median |error| / feature SD):")
    for feats in PANEL_E_FEATURE_GROUPS.values():
        for f in feats:
            m = summary[model.features.index(f)]
            print(f"  {f:28s} ElectRA r={m['r_aligned']:+.2f} err={m['mae_aligned']:.2f} | "
                  f"manual r={m['r_manual']:+.2f} err={m['mae_manual']:.2f}")
    all_k = list(summary)
    for key in ("r_aligned", "r_manual", "mae_aligned", "mae_manual"):
        print(f"  all {len(all_k)} features, median {key}: {np.median([summary[k][key] for k in all_k]):.2f}")
    n_better = sum(summary[k]["mae_aligned"] < summary[k]["mae_manual"] for k in all_k)
    print(f"  features closer to the ElectRA prediction: {n_better} of {len(all_k)}")
    return dict(
        axial_um=np.asarray(probe["axial_um"], dtype=float),
        recorded=recorded,
        pred_aligned=pred_aligned,
        pred_manual=pred_manual,
        aligned_xyz=aligned_xyz,
        manual_xyz=manual_xyz,
    )


def main():
    brain_atlas = AllenAtlas()
    model = ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG)
    # The recorded features are in FEATURE_LIST order, the model's in its release's.
    check_features(model.features, FEATURE_LIST)
    # The release left the example out (the quality control marks it bad), so it is not in the
    # model's neighbour bank and never predicts itself.
    if TARGET_PID in set(map(str, model.split()["train_pids"])):
        raise RuntimeError(f"{TARGET_PID} is a training insertion of the release; pick another example.")
    probe = load_probe(TARGET_PID, VINTAGE)
    if probe is None:
        raise RuntimeError(f"{TARGET_PID} is not in the {VINTAGE} feature release")

    # The runner's histology-based alignment of the insertion (as the auto-alignment figure and the
    # GUI), along its histology trace.
    result = histology_result(DATASET_ALIGNMENTS, TARGET_PID)
    trace = np.asarray(result.trace_xyz, dtype=np.float32)
    # Panel a shows the histology where the track was traced: the trace between its picks.
    picks = HistologyTraces().picks(TARGET_PID)
    traced = trace[(trace[:, 2] >= picks[:, 2].min()) & (trace[:, 2] <= picks[:, 2].max())]

    profiles = panel_e_profiles(result, probe, model)

    plot_misaligned_probe_correction(
        red_histology=registered_red_histology(
            pid=TARGET_PID,
            trace=traced,
            one=ONE(base_url="https://alyx.internationalbrainlab.org"),
            brain_atlas=brain_atlas,
        ),
        traced_xyz=traced,
        debug=debug_from_result(result, probe["human_xyz"]),
        planned_xyz=probe["planned_xyz"],
        model=model,
        feature_list=model.features,
        brain_atlas=brain_atlas,
        profiles=profiles,
        save_path=FIGURES_DIR / "misaligned_probe_correction.pdf",
    )
    print("all done")


if __name__ == "__main__":
    main()

