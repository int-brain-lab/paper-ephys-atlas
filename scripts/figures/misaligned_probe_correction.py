"""The misaligned-probe correction figure: the histology-based auto-alignment of one insertion whose
human alignment is wrong.

a. The registered red-channel histology along the insertion's histology trace.
b. The histology trace (the IBL histology track through the insertion's picks).
c. The channels of the human alignment and of the planned trajectory.
d. The channels as the auto-alignment places them.
e. Recorded and predicted features along the whole trace, three per feature group.

The alignment is the one the ibleatools runner saved for this insertion in its dataset-wide run
(``scripts/run_alignment_dataset.py``: ``ephysatlas.alignment.align_histology``, as in the
auto-alignment figure and the alignment GUI), with the channel-level release of ``_release.py``.
"""
from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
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
from ephysatlas.alignment.geometry import valid_xyz_mask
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
    debug_from_result,
    histology_result,
    nearest_fill_internal_nans_2d,
    plot_scalar_stripe,
    safe_limits,
)

TARGET_PID = "5a4740a3-8e93-495d-b6cf-83dccba01d7a"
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
    "rms_lf": "RMS LF",
    "psd_alpha": "PSD alpha",
    "psd_gamma": "PSD gamma",
    "rms_ap": "RMS AP",
    "alpha_mean": "Alpha mean",
    "alpha_std": "Alpha std",
    "repolarisation_slope": "Repolarization",
    "peak_to_trough_ratio_log": "Log P/T ratio",
    "spike_width_secs": "Spike width",
}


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
        color="tab:blue",
        label="Human-inferred trajectory",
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
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=5.5)


def _plot_feature_pair(
    fig,
    sub_spec,
    *,
    recorded_on_trace: np.ndarray,
    predicted_on_trace: np.ndarray,
    title: str,
):
    """
    Compare one feature over the FULL histological trace.

    Both stripes have the same number of rows and therefore the same vertical
    coordinate system. The atlas prediction spans the complete histological
    trace. The recorded feature is NaN outside its inferred probe position,
    so it is visibly shorter and shifted to the model-inferred location along
    the histological trace.
    """
    rec = np.asarray(recorded_on_trace, dtype=float).reshape(-1)
    pred = np.asarray(predicted_on_trace, dtype=float).reshape(-1)
    vals = np.r_[rec[np.isfinite(rec)], pred[np.isfinite(pred)]]
    vmin, vmax = safe_limits(vals)

    gs = GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=sub_spec,
        width_ratios=[1, 1],
        wspace=0.12,
    )
    ax_rec = fig.add_subplot(gs[0, 0])
    ax_pred = fig.add_subplot(gs[0, 1])

    plot_scalar_stripe(
        ax_rec,
        rec,
        "rec.",
        vmin=vmin,
        vmax=vmax,
        cmap="viridis",
        nan_color="white",
    )
    plot_scalar_stripe(
        ax_pred,
        pred,
        "pred.",
        vmin=vmin,
        vmax=vmax,
        cmap="viridis",
        nan_color="white",
    )

    # Same explicit y-range guarantees positional agreement along the trace.
    n_trace = len(pred)
    for ax in (ax_rec, ax_pred):
        ax.set_ylim(n_trace - 0.5, -0.5)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("black")
            s.set_linewidth(0.35)

    bb1 = ax_rec.get_position()
    bb2 = ax_pred.get_position()
    fig.text(
        (bb1.x0 + bb2.x1) / 2,
        max(bb1.y1, bb2.y1) + 0.012,
        title,
        ha="center",
        va="bottom",
        fontsize=5.5,
    )

    return ax_rec, ax_pred


def plot_misaligned_probe_correction(
    *,
    red_histology,
    debug,
    planned_xyz,
    model,
    feature_list,
    brain_atlas,
    save_path: Path,
    dpi: int = 600,
):
    """
    The misaligned-probe correction figure: example correction of a misaligned probe.

      a. Registered red-channel histology image (grayscale; 2:1 display ratio).
      b. The histology trace (IBL histology track through the picks) as xyz scatter on CCF.
      c. Human-inferred channel trajectory and planned trajectory as xyz scatters.
      d. Ephys-Atlas model-inferred trajectory as xyz scatter.
      e. Recorded vs atlas-predicted electrophysiological signatures along
         the full histological trace for three features from each group.
    """
    figure_style()

    out = debug["alignment_out"]

    # Per-channel xyz arrays for panels c/d, and the histology trace (top to bottom) of panel b.
    true_xyz = np.asarray(debug["xyz_histology"], dtype=float)
    model_xyz = np.asarray(out["est_xyz"], dtype=float)
    planned_xyz = np.asarray(planned_xyz, dtype=float)
    trace_xyz = np.asarray(out["xyz_samples_ext"], dtype=float)

    # ------------------------------------------------------------------
    # Panel e uses the FULL histological trace.
    #
    # mu_std_trace:
    #   model prediction at every point of the histology trace.
    #
    # recorded_on_trace_raw:
    #   recorded channel features scattered onto their model-inferred trace
    #   locations through j_map_all_i; outside the inferred probe position the
    #   array is NaN.
    #
    # Therefore the recorded stripe is naturally shorter and shifted to the
    # inferred putative position, while the predicted stripe spans the complete
    # histological trace.
    # ------------------------------------------------------------------
    pred_trace = model.unstandardize(out["mu_std_trace"])
    # Fill only gaps INSIDE the recorded probe's inferred interval.
    # Leading/trailing NaNs stay NaN and therefore remain white.
    rec_trace_filled = nearest_fill_internal_nans_2d(out["recorded_on_trace_raw"])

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

    # Yellow left-pointing arrow near the top of panel a.
    # Arrowhead ends around 2/3 of the panel width.
    ax_a.annotate(
        "",
        xy=(0.6, 0.88),
        xytext=(0.7, 0.88),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            color="red",
            lw=2.0,
            mutation_scale=14,
        ),
        zorder=20,
    )

    ax_a.annotate(
        "",
        xy=(0.6, 0.5),
        xytext=(0.5, 0.4),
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
    # c. Human-inferred vs planned trajectories.
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    _plot_two_trajectories(
        ax_c,
        true_xyz,
        planned_xyz,
        brain_atlas=brain_atlas,
        coord_um=coord_um,
        title="Human-inferred and planned trajectories",
    )
    panel_label(ax_c, "c")

    # ------------------------------------------------------------------
    # d. ELECTRA-inferred trajectory.
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    _plot_points_trajectory(
        ax_d,
        model_xyz,
        brain_atlas=brain_atlas,
        coord_um=coord_um,
        title="ELECTRA-inferred trajectory",
        color="tab:green",
    )
    panel_label(ax_d, "d")

    # ------------------------------------------------------------------
    # e. Nine feature pairs: 3 LFP + 3 AP + 3 spike-detection.
    # ------------------------------------------------------------------
    gs_e = GridSpecFromSubplotSpec(
        1,
        9,
        subplot_spec=outer[2, :],
        wspace=0.45,
    )

    first_e_ax = None
    col_axes = []
    for col, feat in enumerate(selected):
        idx = feature_to_idx[feat]

        rec = np.asarray(rec_trace_filled[:, idx], dtype=float)
        pred = np.asarray(pred_trace[:, idx], dtype=float)

        rec[~np.isfinite(rec)] = np.nan
        pred[~np.isfinite(pred)] = np.nan

        ax_rec, ax_pred = _plot_feature_pair(
            fig,
            gs_e[0, col],
            recorded_on_trace=rec,
            predicted_on_trace=pred,
            title=PANEL_E_DISPLAY_NAMES.get(feat, feat),
        )
        col_axes.append(ax_rec)
        if first_e_ax is None:
            first_e_ax = ax_rec

    # Group labels above groups of three pairs.
    for group_i, (group_name, feats) in enumerate(PANEL_E_FEATURE_GROUPS.items()):
        first_col = group_i * 3
        last_col = first_col + 2

        # Derive group center from the subplots belonging to first/last feature.
        # Each feature has two tiny axes; find all axes from the figure that overlap
        # the corresponding GridSpec slot by using slot bounding boxes.
        bb_first = gs_e[0, first_col].get_position(fig)
        bb_last = gs_e[0, last_col].get_position(fig)
        # Drawn by the group's first axes (in figure coordinates), so that the label of panel e
        # goes above it.
        col_axes[first_col].text(
            (bb_first.x0 + bb_last.x1) / 2,
            bb_first.y1 + 0.055,
            group_name,
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            transform=fig.transFigure,
        )

    if first_e_ax is not None:
        panel_label(first_e_ax, "e")
    place_panel_labels(fig)

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    print(f"[misaligned_probe_correction] saved {save_path.resolve()}")
    return fig


def main():
    brain_atlas = AllenAtlas()
    model = ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG)
    # The recorded features are in FEATURE_LIST order, the model's in its release's.
    check_features(model.features, FEATURE_LIST)
    # The release left the example out (it is on the misaligned list), so it is not in the model's
    # neighbour bank and never predicts itself.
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

    plot_misaligned_probe_correction(
        red_histology=registered_red_histology(
            pid=TARGET_PID,
            trace=traced,
            one=ONE(base_url="https://alyx.internationalbrainlab.org"),
            brain_atlas=brain_atlas,
        ),
        debug=debug_from_result(result, probe["human_xyz"]),
        planned_xyz=probe["planned_xyz"],
        model=model,
        feature_list=model.features,
        brain_atlas=brain_atlas,
        save_path=FIGURES_DIR / "misaligned_probe_correction.pdf",
    )
    print("all done")


if __name__ == "__main__":
    main()

