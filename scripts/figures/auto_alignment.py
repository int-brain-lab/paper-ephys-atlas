"""The auto-alignment figure: histology-based alignment of a probe's channels along its histology trace.

a. One held-out insertion: its histology trace, the RMS LF the channel-level model predicts along the
   trace and the recorded RMS LF, which the alignment shifts along the prediction.
b. Its alignment: the cost matrix and warping path; along the trace the true and predicted Cosmos
   regions, the channels' confidence, and the recorded and predicted RMS LF and RMS AP.
c. Every held-out insertion: the Cosmos accuracy of the high- and low-confidence channels, and the
   channel distance.

misaligned_probe_correction.py and dtw_cost_matrix.py reuse the helpers of this script.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator
import numpy.ma as ma
import pandas as pd

from iblatlas.atlas import AllenAtlas
from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephysatlas.alignment.data import load_probe
from ephysatlas.alignment.geometry import valid_xyz_mask
from ephysatlas.alignment.models import ChannelModel
from ephysatlas.alignment.result import AlignmentResult
from ephysatlas.spatial_encoder.utils import FEATURE_LIST
from ephys_atlas.paths import RESULTS_DIR

from _release import (
    release_excluded_pids,
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_TAG,
    VINTAGE,
    draw_atlas_slice,
    figures_dir as FIGURES_DIR,
)

from _panel_labels import panel_label, place_panel_labels

# Drawn from the held-out alignments of the ibleatools runner (scripts/run_alignment_heldout.py,
# method "histology"), the same results as the ephys-only localization, unit alignment and alignment
# QC figures, so that every alignment number of the paper comes from one implementation and one metric.
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"heldout_{CHANNEL_MODEL_TAG}"
# Example of panels a-b: None picks it with choose_example (a held-out insertion that passes the QC,
# with Cosmos accuracy and channel distance near the held-out medians, and among those the one
# whose recorded RMS LF and AP correlate best with the predictions at the aligned positions).
TARGET_PID = None
EXAMPLE_COSMOS_TOL = 0.08  # |Cosmos accuracy - median| below this
EXAMPLE_DISTANCE_TOL = 0.3  # |distance - median| / median below this
# Panel c: every probe is drawn, on log-spaced bins of the channel distance from 5 µm to 5 mm.
PANEL_C_DISTANCE_BINS_UM = np.geomspace(5.0, 5000.0, 19)  # 6 per decade: coarser bins leave gaps (20 µm channel steps)
# The channel distance of an insertion: the median distance of its channels (ephysatlas.alignment.metrics).
DISTANCE = "median_distance_um"

def safe_limits(vals, q=(1, 99)):
    """Colour limits: the ``q`` percentiles of the finite values (their range if those coincide)."""
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0, 1
    vmin, vmax = np.nanpercentile(vals, q)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    if vmin == vmax:
        vmax = vmin + 1
    return float(vmin), float(vmax)


def _stripe(vals, width=14):
    vals = np.asarray(vals, float).reshape(-1)
    img = np.repeat(vals[:, None], width, axis=1)
    return ma.masked_invalid(img)


def plot_scalar_stripe(
    ax,
    vals,
    title,
    *,
    vmin=None,
    vmax=None,
    cmap="viridis",
    nan_color="black",
):
    img = _stripe(vals)

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(nan_color)

    im = ax.imshow(
        img,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(title, pad=2, fontsize=5.5)
    ax.set_xticks([])
    ax.set_yticks([])

    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(0.4)

    return im


def nearest_fill_internal_nans(x):
    """
    Fill only NaNs between the first and last valid sample.
    Leave leading/trailing NaNs untouched.
    """
    x = np.asarray(x, dtype=float).copy()
    good = np.isfinite(x)

    if good.sum() == 0:
        return x

    idx = np.arange(len(x))
    first = idx[good][0]
    last = idx[good][-1]

    internal = (idx >= first) & (idx <= last)
    fill_mask = internal & ~good

    if not fill_mask.any():
        return x

    good_idx = idx[good]
    insert = np.searchsorted(good_idx, idx)

    left = np.clip(insert - 1, 0, len(good_idx) - 1)
    right = np.clip(insert, 0, len(good_idx) - 1)

    left_idx = good_idx[left]
    right_idx = good_idx[right]

    nearest_idx = np.where(
        np.abs(idx - left_idx) <= np.abs(idx - right_idx),
        left_idx,
        right_idx,
    )

    x[fill_mask] = x[nearest_idx[fill_mask]]
    return x


def nearest_fill_internal_nans_2d(X):
    X = np.asarray(X, dtype=float).copy()
    for j in range(X.shape[1]):
        X[:, j] = nearest_fill_internal_nans(X[:, j])
    return X


def _true_region_ids_on_trace(
    *,
    out,
    xyz_manual,
    brain_atlas,
    mapping="Cosmos",
):
    """
    Ground-truth (manually aligned) Cosmos anatomy on the histological-trace axis.

    Each manually aligned channel is placed at its nearest trace sample and keeps
    the region of its own manual position (which need not lie on the
    reconstructed trace). As for the prediction, positions outside the manually
    aligned probe extent remain NaN.
    """
    from scipy.spatial import cKDTree

    trace = np.asarray(out["xyz_samples_ext"], dtype=np.float64)
    xyz = np.asarray(xyz_manual, dtype=np.float64)
    ok = valid_xyz_mask(xyz)
    rids = brain_atlas.get_labels(np.asarray(xyz[ok], dtype=np.float32), mapping=mapping, mode="clip")
    true_on_trace = np.full(len(trace), np.nan, dtype=float)
    true_on_trace[cKDTree(trace).query(xyz[ok])[1]] = rids
    return nearest_fill_internal_nans(true_on_trace)


def _predicted_region_ids_on_probe_only(
    *,
    out,
    brain_atlas,
    mapping="Cosmos",
):
    """
    Predicted Cosmos regions only over the aligned Neuropixels probe length.

    ``est_xyz`` contains one predicted anatomical location per recording
    channel. Those region identities are scattered back onto the full
    histological-trace coordinate axis using ``j_map_all_i``. Positions outside
    the predicted probe extent remain NaN, so the stripe is blank there.
    """
    trace_len = len(out["xyz_samples_ext"])
    j_map = np.asarray(out["j_map_all_i"], dtype=int)
    est_xyz = np.asarray(out["est_xyz"], dtype=np.float32)

    pred_per_channel = brain_atlas.get_labels(est_xyz, mapping=mapping, mode="clip")

    pred_on_trace = np.full(trace_len, np.nan, dtype=float)

    # If local DTW stretching maps multiple recording channels to the same
    # histology position, all such channels necessarily share the same xyz
    # sample. Assigning repeatedly is therefore safe.
    for ch, j in enumerate(j_map):
        if 0 <= j < trace_len and np.isfinite(pred_per_channel[ch]):
            pred_on_trace[j] = pred_per_channel[ch]

    # Fill gaps only BETWEEN the first and last predicted probe positions.
    # Leading/trailing histological-trace positions intentionally stay NaN.
    pred_on_trace = nearest_fill_internal_nans(pred_on_trace)
    return pred_on_trace


def plot_auto_alignment_figure(
    *,
    debug,
    model,
    feature_list,
    brain_atlas,
    save_path,
    dpi=600,
    cosmos_accuracy=None,
    alignment_distance_um=None,
    acc_good=None,
    acc_suspicious=None,
    example_summary=None,
    overlap=None,
):
    """
    The auto-alignment figure.

    ``example_summary`` (optional) is printed under the title of the panel-b cost matrix: the
    example insertion's alignment scores.

    Panel a is a compact overview cartoon:
      histological trace -> predicted RMS LF -> recorded RMS LF
    with vertical arrows indicating that the recorded trace is shifted to
    find the optimal alignment.
    """
    figure_style()

    out = debug["alignment_out"]
    xyz_trace = np.asarray(out["xyz_samples_ext"])
    recorded_full = np.asarray(debug["recorded_full"])
    recorded_on_trace = np.asarray(out["recorded_on_trace_raw"])

    pred_raw = model.unstandardize(out["mu_std_trace"])

    rms_lf_idx = feature_list.index("rms_lf")
    rms_ap_idx = feature_list.index("rms_ap")

    pred_rms_lf = pred_raw[:, rms_lf_idx]
    rec_rms_lf = recorded_full[:, rms_lf_idx]

    pred_rms_ap = pred_raw[:, rms_ap_idx]
    recorded_on_trace_internal_filled = nearest_fill_internal_nans_2d(
        recorded_on_trace
    )
    rec_rms_ap_trace = recorded_on_trace_internal_filled[:, rms_ap_idx]
    rec_rms_lf_trace = recorded_on_trace_internal_filled[:, rms_lf_idx]

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 8.4 if overlap is None else 10.3)

    outer = fig.add_gridspec(
        nrows=3 if overlap is None else 4,
        ncols=1,
        height_ratios=[1.15, 1.35, 1.0] if overlap is None else [1.15, 1.35, 1.0, 1.0],
        hspace=0.32,
    )

    # ==============================================================
    # Panel a: overview cartoon
    # ==============================================================
    gs_a = GridSpecFromSubplotSpec(
        1,
        6,
        subplot_spec=outer[0],
        width_ratios=[1.35, 0.18, 0.55, 0.16, 0.55, 0.15],
        wspace=0.12,
    )

    ax_trace = fig.add_subplot(gs_a[0, 0])
    ax_arrow1 = fig.add_subplot(gs_a[0, 1])
    ax_pred = fig.add_subplot(gs_a[0, 2])
    ax_arrow2 = fig.add_subplot(gs_a[0, 3])
    ax_rec = fig.add_subplot(gs_a[0, 4])
    ax_shift = fig.add_subplot(gs_a[0, 5])

    _plot_histology_trace(ax_trace, xyz_trace, brain_atlas)

    lf_vmin, lf_vmax = safe_limits(np.r_[pred_rms_lf, rec_rms_lf])

    rec_rms_lf_top_aligned = np.full(len(pred_rms_lf), np.nan, dtype=float)
    rec_rms_lf_top_aligned[: len(rec_rms_lf)] = rec_rms_lf

    plot_scalar_stripe(
        ax_pred,
        pred_rms_lf,
        "Predicted RMS LF",
        vmin=lf_vmin,
        vmax=lf_vmax,
    )
    im_lf = plot_scalar_stripe(
        ax_rec,
        rec_rms_lf_top_aligned,
        "Recorded RMS LF",
        vmin=lf_vmin,
        vmax=lf_vmax,
        nan_color="white",
    )

    for ax in (ax_pred, ax_rec):
        ax.set_anchor("C")
    cax_lf = ax_pred.inset_axes([0.0, -0.09, 1.0, 0.035])
    cbar_lf = fig.colorbar(im_lf, cax=cax_lf, orientation="horizontal")
    cbar_lf.set_label("RMS LF (dB)", fontsize=5.5, labelpad=1)
    cbar_lf.ax.tick_params(labelsize=5, length=2, pad=1)

    for ax in (ax_arrow1, ax_arrow2):
        ax.axis("off")
        ax.annotate(
            "",
            xy=(0.96, 0.5),
            xytext=(0.04, 0.5),
            xycoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>",
                lw=1.6,
                mutation_scale=13,
                color="black",
            ),
        )

    ax_shift.axis("off")
    ax_shift.annotate(
        "",
        xy=(0.5, 0.92),
        xytext=(0.5, 0.58),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            lw=1.25,
            mutation_scale=11,
            color="black",
        ),
    )
    ax_shift.annotate(
        "",
        xy=(0.5, 0.08),
        xytext=(0.5, 0.42),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            lw=1.25,
            mutation_scale=11,
            color="black",
        ),
    )
    ax_shift.text(
        0.5,
        0.5,
        "shift",
        ha="center",
        va="center",
        rotation=90,
        fontsize=6,
    )

    panel_label(ax_trace, "a")

    # ==============================================================
    # Panel b: alignment result / feature stripes
    # ==============================================================
    gs_b = GridSpecFromSubplotSpec(
        1,
        3,
        subplot_spec=outer[1],
        width_ratios=[1.0, 0.045, 1.6],
        wspace=0.3,
    )

    ax_cost = fig.add_subplot(gs_b[0, 0])
    im_cost = _plot_cost_matrix(ax_cost, out["cost_matrix"], out["path"])
    if example_summary:
        ax_cost.set_title("Alignment cost matrix", pad=9)
        ax_cost.text(0.5, 1.012, example_summary, transform=ax_cost.transAxes, ha="center", va="bottom",
                     fontsize=5.5)
    cbar_cost = fig.colorbar(im_cost, cax=fig.add_subplot(gs_b[0, 1]))
    cbar_cost.set_label("Cost (squared distance of the\nstandardized features)", fontsize=5.5)
    cbar_cost.ax.tick_params(labelsize=5, length=2, pad=1)
    panel_label(ax_cost, "b")

    gs_stripes = GridSpecFromSubplotSpec(
        1,
        7,
        subplot_spec=gs_b[0, 2],
        width_ratios=[0.5, 0.5, 0.5, 0.1, 0.32, 1.45, 1.45],
        wspace=0.3,
    )

    # Ground truth (manual alignment) and prediction are each displayed over
    # their probe extent on the histological-trace axis.
    true_rids_trace = _true_region_ids_on_trace(
        out=out,
        xyz_manual=debug["xyz_histology"],
        brain_atlas=brain_atlas,
        mapping="Cosmos",
    )
    pred_rids_trace = _predicted_region_ids_on_probe_only(
        out=out,
        brain_atlas=brain_atlas,
        mapping="Cosmos",
    )

    ax_true_reg = fig.add_subplot(gs_stripes[0, 0])
    _plot_region_id_stripe(
        ax_true_reg,
        true_rids_trace,
        brain_atlas,
        "True\nCosmos",
    )

    ax_pred_reg = fig.add_subplot(gs_stripes[0, 1])
    _plot_region_id_stripe(
        ax_pred_reg,
        pred_rids_trace,
        brain_atlas,
        "Predicted\nCosmos",
    )

    for ax, rids in ((ax_true_reg, true_rids_trace), (ax_pred_reg, pred_rids_trace)):
        _label_region_runs(ax, rids, brain_atlas)

    # Confidence: the probability that each channel is well aligned (the confidence model's
    # "good" class); channels with p >= 0.5 are the high-confidence channels of panel c.
    ax_conf = fig.add_subplot(gs_stripes[0, 2])
    p_good = nearest_fill_internal_nans(out["p_good_on_trace"])

    im_conf = plot_scalar_stripe(
        ax_conf,
        p_good,
        "Confidence",
        vmin=0,
        vmax=1,
        cmap="RdYlGn",
    )
    cbar_conf = fig.colorbar(im_conf, cax=fig.add_subplot(gs_stripes[0, 3]), ticks=[0, 0.5, 1])
    cbar_conf.set_label("P(well aligned)", fontsize=5.5, labelpad=1)
    cbar_conf.ax.tick_params(labelsize=5, length=2, pad=1)

    # Recorded features where the channels were aligned, beside the model's prediction along the
    # whole trace (same rows as the stripes: trace positions, top to bottom).
    rows = np.arange(len(xyz_trace))
    for k, (rec, pred, name) in enumerate(
        (
            (rec_rms_lf_trace, pred_rms_lf, "RMS LF (dB)"),
            (rec_rms_ap_trace, pred_rms_ap, "RMS AP (dB)"),
        )
    ):
        ax = fig.add_subplot(gs_stripes[0, 5 + k], sharey=ax_true_reg)
        ax.plot(pred, rows, color="tab:blue", lw=0.9, label="Predicted along the trace")
        ax.plot(rec, rows, color="black", lw=0.7, label="Recorded, aligned")
        ax.set_xlabel(name, fontsize=5.5, labelpad=1)
        ax.tick_params(labelsize=5, length=2, pad=1)
        ax.tick_params(axis="y", labelleft=False, left=False)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        if k == 0:
            ax.legend(frameon=False, fontsize=5, loc="upper center", bbox_to_anchor=(1.05, 1.13),
                      ncol=2, handlelength=1.4, columnspacing=1.0)
    ax_true_reg.set_ylim(len(xyz_trace) - 0.5, -0.5)

    # ==============================================================
    # Panel c: held-out test-set alignment evaluation
    # ==============================================================
    gs_c = GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[2],
        width_ratios=[1, 1],
        wspace=0.28,
    )
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    _plot_heldout_histograms(
        ax_c1,
        ax_c2,
        cosmos_accuracy=cosmos_accuracy,
        alignment_distance_um=alignment_distance_um,
        acc_good=acc_good,
        acc_suspicious=acc_suspicious,
    )
    panel_label(ax_c1, "c")

    # ==============================================================
    # Panel d: quality control and automated alignment over the dataset
    # ==============================================================
    if overlap is not None:
        gs_d = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[3], width_ratios=[1, 1, 1.1], wspace=0.15)
        ax_d = [fig.add_subplot(gs_d[0, k]) for k in range(2)]
        for ax, (name, counts) in zip(ax_d, overlap.items()):
            _plot_overlap_donut(ax, counts, name)
        ax_key = fig.add_subplot(gs_d[0, 2])
        _overlap_legend(ax_key)
        panel_label(ax_d[0], "d")

    fig.subplots_adjust(left=0.05, right=0.985, top=0.965, bottom=0.06)
    place_panel_labels(fig)

    fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(Path(save_path).with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# Panel d: the insertions the quality control marks bad (L3) and those the automated alignment of the
# whole dataset (scripts/run_alignment_dataset.py) places FAR_UM or more from their recorded
# positions, for every insertion of the release and for the Brain-Wide Map ones (Alyx tag).
FAR_UM = 500.0
QC_TABLE = RESULTS_DIR / "qc" / VINTAGE / "qc_levels.pqt"
DATASET_ALIGNMENTS = RESULTS_DIR / "alignment" / f"dataset_{CHANNEL_MODEL_TAG}"
PUBLIC_RELEASES = RESULTS_DIR / "paper_numbers" / "public_release_insertions_2026_11_12.json"
OVERLAP_STYLE = {  # wedge: (label, face color, hatch color or None)
    "bad": ("Marked bad by the quality control only", "#eb6834", None),
    "both": ("Both", "#eb6834", "#2e8b57"),
    "far": (f"Automated alignment ≥ {FAR_UM:.0f} µm away only", "#2e8b57", None),
    "neither": ("Neither", "#e4e2dc", None),
}


def misplacement_overlap() -> dict:
    """``{dataset: {group: count}}``: the insertions marked bad at L3, aligned FAR_UM or more from
    their recorded positions, both, or neither; for the whole release and for the Brain-Wide Map."""
    import json

    bad = pd.read_parquet(QC_TABLE)["L3_bad"].astype(bool)
    m = pd.read_csv(DATASET_ALIGNMENTS / "alignment_metrics.csv")
    m = m[m["method"].eq("histology") & m["error"].isna()].set_index("pid")[DISTANCE]
    if not bad.index.isin(m.index).all():
        raise RuntimeError("an insertion of the QC table has no dataset-wide alignment")
    far = m.reindex(bad.index) >= FAR_UM
    bwm = set(json.loads(PUBLIC_RELEASES.read_text())["Brainwidemap"])
    out = {}
    for name, keep in (("ElectRA dataset", np.ones(len(bad), bool)), ("Brain-Wide Map", bad.index.isin(bwm))):
        b, f = bad[keep], far[keep]
        out[name] = {"bad": int((b & ~f).sum()), "both": int((b & f).sum()), "far": int((~b & f).sum()),
                     "neither": int((~b & ~f).sum())}
    return out


def _plot_overlap_donut(ax, counts, title):
    keys = ["far", "both", "bad", "neither"]  # "both" between the two groups it belongs to
    vals = np.array([counts[k] for k in keys], float)
    total = vals.sum()
    # The three small groups centered on the right, where their labels have room.
    start = 180.0 * vals[:3].sum() / total
    wedges, _ = ax.pie(vals, colors=[OVERLAP_STYLE[k][1] for k in keys], startangle=start, counterclock=False,
                       wedgeprops=dict(width=0.36, edgecolor="white", lw=0.8))
    for w, k in zip(wedges, keys):
        hatch = OVERLAP_STYLE[k][2]
        if hatch:
            w.set_hatch("//////")
            w.set_edgecolor(hatch)
            w.set_linewidth(0.0)
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        label = f"{counts[k]} ({100 * counts[k] / total:.0f}%)"
        if k == "neither":
            ax.text(-1.12, 0, label, ha="right", va="center", fontsize=5.6, color="#222222")
        else:
            ax.text(1.1 * np.cos(ang), 1.1 * np.sin(ang), label, ha="left", va="center", fontsize=5.6,
                    color="#222222")
    ax.text(0, 0, f"{int(total):,}\ninsertions", ha="center", va="center", fontsize=6.0)
    ax.set_title(title, fontsize=7, pad=2)
    ax.set_aspect("equal")
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.2, 1.2)


def _overlap_legend(ax):
    from matplotlib.patches import Patch

    handles = []
    for k in ("bad", "both", "far", "neither"):
        label, face, hatch = OVERLAP_STYLE[k]
        handles.append(Patch(facecolor=face, edgecolor=hatch or "white", hatch="//////" if hatch else None,
                             lw=0.0, label=label))
    ax.legend(handles=handles, loc="center left", frameon=False, fontsize=6.0, handlelength=1.6,
              handleheight=1.2, labelspacing=0.9)
    ax.set_axis_off()


def _plot_histology_trace(ax, xyz_trace_m, brain_atlas):
    xyz_um = np.asarray(xyz_trace_m, dtype=float) * 1e6
    coord_um = int(np.nanmean(xyz_um[:, 1]))

    draw_atlas_slice(ax, brain_atlas, coord_um)

    ax.plot(
        xyz_um[:, 0],
        xyz_um[:, 2],
        color="red",
        lw=1.4,
        label="histological trace",
    )

    ax.set_title("Histological trace", pad=2)
    ax.set_xlabel("ML")
    ax.set_ylabel("DV")
    ax.set_xticks([])
    ax.set_yticks([])

    for s in ax.spines.values():
        s.set_visible(False)

    ax.legend(frameon=False, loc="lower left", fontsize=5.5)
    ax.set_aspect("equal", adjustable="box")


def _plot_cost_matrix(ax, cost_matrix, path=None):
    C = np.asarray(cost_matrix, float)
    vals = C[np.isfinite(C)]
    vmin, vmax = safe_limits(vals)

    im = ax.imshow(
        C,
        aspect="auto",
        interpolation="nearest",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
    )

    if path is not None:
        p = np.asarray(path, int)
        if p.ndim == 2 and p.shape[1] == 2:
            ax.plot(p[:, 1], p[:, 0], color="white", lw=1.0)

    ax.set_title("Alignment cost matrix", pad=2)
    ax.set_xlabel("Histology trace position")
    ax.set_ylabel("Recorded channel")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return im


def _plot_region_id_stripe(ax, rids, brain_atlas, title, width=16):
    rids = np.asarray(rids, dtype=float).reshape(-1)

    valid = np.isfinite(rids) & (rids != 0)
    rgb = np.zeros((len(rids), 3))  # black outside the brain and where there is no region
    rgb[valid] = brain_atlas.regions.get(rids[valid].astype(int)).rgb / 255.0

    img = np.repeat(rgb[:, None, :], width, axis=1)

    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_title(title, pad=2, fontsize=5.5)
    ax.set_xticks([])
    ax.set_yticks([])

    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(0.4)


def _label_region_runs(ax, rids, brain_atlas, min_rows=40):
    """Write the acronym of each run of one region (at least ``min_rows`` trace samples) on a region
    stripe of :func:`_plot_region_id_stripe` (not ``root``, fiber tracts and ventricles)."""
    rids = np.nan_to_num(np.asarray(rids, dtype=float).reshape(-1), nan=0).astype(int)
    edges = np.flatnonzero(np.diff(rids)) + 1
    for start, stop in zip(np.r_[0, edges], np.r_[edges, len(rids)]):
        rid = rids[start]
        if rid == 0 or stop - start < min_rows:
            continue
        acronym = brain_atlas.regions.id2acronym(rid)[0]
        if acronym == "root":
            continue
        ax.text(0.5, (start + stop - 1) / 2, acronym, rotation=90, ha="center", va="center", fontsize=4.5,
                color="black", transform=ax.get_yaxis_transform())


def _plot_heldout_histograms(
    ax_acc,
    ax_dist,
    *,
    cosmos_accuracy=None,
    alignment_distance_um=None,
    acc_good=None,
    acc_suspicious=None,
):
    cosmos_accuracy = np.asarray([] if cosmos_accuracy is None else cosmos_accuracy, dtype=float).ravel()
    cosmos_accuracy = cosmos_accuracy[np.isfinite(cosmos_accuracy)]

    alignment_distance_um = np.asarray([] if alignment_distance_um is None else alignment_distance_um, dtype=float).ravel()
    alignment_distance_um = alignment_distance_um[np.isfinite(alignment_distance_um)]

    acc_good = np.asarray([] if acc_good is None else acc_good, dtype=float).ravel()
    acc_good = acc_good[np.isfinite(acc_good)]

    acc_suspicious = np.asarray([] if acc_suspicious is None else acc_suspicious, dtype=float).ravel()
    acc_suspicious = acc_suspicious[np.isfinite(acc_suspicious)]

    if acc_good.size or acc_suspicious.size:
        bins = np.linspace(0, 1, 26)

        if acc_good.size:
            m_good = float(np.nanmedian(acc_good))
            ax_acc.hist(acc_good, bins=bins, alpha=0.65, label="High-confidence channels")
            ax_acc.axvline(m_good, color="black", lw=1.0, ls="-", label=f"Median, high confidence ({m_good:.2f})")

        if acc_suspicious.size:
            m_susp = float(np.nanmedian(acc_suspicious))
            ax_acc.hist(acc_suspicious, bins=bins, alpha=0.65, label="Low-confidence channels")
            ax_acc.axvline(m_susp, color="black", lw=1.0, ls="--", label=f"Median, low confidence ({m_susp:.2f})")

        ax_acc.set_xlabel("Cosmos region classification accuracy")
        ax_acc.set_ylabel("Number of probes")
        ax_acc.set_xlim(0, 1)
        handles, labels = ax_acc.get_legend_handles_labels()
        order = [labels.index(t) for t in labels if not t.startswith("Median")] + [
            labels.index(t) for t in labels if t.startswith("Median")]
        ax_acc.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=5.5,
                      loc="upper left", handlelength=1.8)

    elif cosmos_accuracy.size:
        m = float(np.nanmedian(cosmos_accuracy))
        ax_acc.hist(cosmos_accuracy, bins=np.linspace(0, 1, 26))
        ax_acc.axvline(m, color="black", lw=1.0)
        ax_acc.text(0.04, 0.92, f"median={m:.2f}", transform=ax_acc.transAxes, ha="left", va="top")
        ax_acc.set_xlabel("Cosmos region classification accuracy")
        ax_acc.set_ylabel("Number of probes")
        ax_acc.set_xlim(0, 1)

    else:
        ax_acc.text(0.5, 0.5, "Cosmos accuracy\nnot provided", ha="center", va="center")
        ax_acc.set_xticks([])
        ax_acc.set_yticks([])

    if alignment_distance_um.size:
        # Every probe, on a log axis: the tail of large distances is drawn with the rest.
        m_dist = float(np.nanmedian(alignment_distance_um))
        bins = PANEL_C_DISTANCE_BINS_UM
        assert alignment_distance_um.min() >= bins[0] and alignment_distance_um.max() <= bins[-1]
        ax_dist.hist(alignment_distance_um, bins=bins)
        ax_dist.axvline(m_dist, color="black", lw=1.0, label=f"Median ({m_dist:.0f} µm)")
        ax_dist.legend(frameon=False, fontsize=5.5, loc="upper right", handlelength=1.8)
        ax_dist.set_xscale("log")
        ax_dist.set_xlim(bins[0], bins[-1])
        ax_dist.set_xticks([10, 100, 1000])
        ax_dist.set_xticklabels(["10", "100", "1,000"])
        ax_dist.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax_dist.set_xlabel("Channel distance (µm, log scale)")
        ax_dist.set_ylabel("Number of probes")
    else:
        ax_dist.text(0.5, 0.5, "Alignment distance\nnot provided", ha="center", va="center")
        ax_dist.set_xticks([])
        ax_dist.set_yticks([])

    for ax in [ax_acc, ax_dist]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def histology_result(alignment_dir: Path, pid: str) -> AlignmentResult:
    """The runner's histology-based alignment of one insertion."""
    return AlignmentResult.load(Path(alignment_dir) / "results" / "histology" / f"{pid}.npz")


def debug_from_result(result: AlignmentResult, human_xyz: np.ndarray) -> dict:
    """Panels a-b inputs from an ibleatools alignment (:class:`AlignmentResult`): the trace, the
    features predicted along it (standardized), the recorded features and the channels'
    P(well aligned) placed at their aligned trace samples, the cost matrix and path."""
    trace = np.asarray(result.trace_xyz, dtype=float)
    j = np.asarray(result.diagnostics["channel_to_trace"], dtype=int)
    ok = np.asarray(result.valid, dtype=bool) & (j >= 0) & (j < len(trace))
    recorded = np.asarray(result.recorded, dtype=float)
    on_trace = np.full((len(trace), recorded.shape[1]), np.nan)
    on_trace[j[ok]] = recorded[ok]
    p_good = np.full(len(trace), np.nan)
    p_good[j[ok]] = np.asarray(result.p_good, dtype=float)[ok]
    out = dict(
        xyz_samples_ext=trace,
        recorded_on_trace_raw=on_trace,
        mu_std_trace=np.asarray(result.diagnostics["predicted_trace_std"], dtype=float),
        cost_matrix=np.asarray(result.cost_matrix, dtype=float),
        path=np.asarray(result.path, dtype=int),
        p_good_on_trace=p_good,
        j_map_all_i=j,
        est_xyz=np.asarray(result.channel_xyz, dtype=float),
    )
    return dict(recorded_full=recorded, xyz_histology=np.asarray(human_xyz), alignment_out=out)


def choose_example(metrics: pd.DataFrame, alignment_dir: Path, excluded: set) -> str:
    """The held-out insertion of panels a-b (see TARGET_PID)."""
    med_c, med_d = metrics["cosmos_acc"].median(), metrics[DISTANCE].median()
    near = metrics[
        ~metrics["pid"].astype(str).isin(excluded)
        & (metrics["cosmos_acc"] - med_c).abs().lt(EXAMPLE_COSMOS_TOL)
        & ((metrics[DISTANCE] - med_d).abs() / med_d).lt(EXAMPLE_DISTANCE_TOL)
    ]
    best, best_r = None, -np.inf
    for pid in near["pid"].astype(str):
        r = histology_result(alignment_dir, pid)
        rs = []
        for f in ("rms_lf", "rms_ap"):
            k = r.feature_names.index(f)
            a, b = r.recorded_std[r.valid, k], r.predicted_std[r.valid, k]
            g = np.isfinite(a) & np.isfinite(b)
            rs.append(np.corrcoef(a[g], b[g])[0, 1])
        if np.mean(rs) > best_r:
            best, best_r = pid, float(np.mean(rs))
    print(f"[auto_alignment] example {best}: mean correlation of RMS LF and AP {best_r:.2f} "
          f"({len(near)} candidates near the medians)")
    return best


def main():
    metrics = pd.read_csv(ALIGNMENT_DIR / "alignment_metrics.csv")
    metrics = metrics[metrics["method"].eq("histology") & metrics["error"].isna()].reset_index(drop=True)
    pid = TARGET_PID or choose_example(metrics, ALIGNMENT_DIR, set(release_excluded_pids()))
    row = metrics[metrics["pid"].astype(str).eq(pid)].iloc[0]
    print(
        f"[auto_alignment] {len(metrics)} held-out insertions: median Cosmos {metrics.cosmos_acc.median():.3f}, "
        f"median Beryl {metrics.beryl_acc.median():.3f}, median channel distance "
        f"{metrics[DISTANCE].median():.0f} um; example {pid}: Cosmos {row.cosmos_acc:.3f}, "
        f"Beryl {row.beryl_acc:.3f}, {row[DISTANCE]:.0f} um"
    )
    debug = debug_from_result(histology_result(ALIGNMENT_DIR, pid), load_probe(pid, VINTAGE)["human_xyz"])
    overlap = misplacement_overlap()
    for name, c in overlap.items():
        n = sum(c.values())
        print(f"[auto_alignment] panel d, {name} ({n}): QC bad {c['bad'] + c['both']} ({100 * (c['bad'] + c['both']) / n:.1f}%), "
              f">= {FAR_UM:.0f} um {c['far'] + c['both']} ({100 * (c['far'] + c['both']) / n:.1f}%), both {c['both']}, "
              f"QC bad only {c['bad']}, far only {c['far']}, neither {c['neither']}")
    plot_auto_alignment_figure(
        overlap=overlap,
        debug=debug,
        model=ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG),
        feature_list=[str(f) for f in FEATURE_LIST],
        brain_atlas=AllenAtlas(),
        save_path=FIGURES_DIR / "auto_alignment.pdf",
        cosmos_accuracy=metrics["cosmos_acc"].to_numpy(),
        alignment_distance_um=metrics[DISTANCE].to_numpy(),
        acc_good=metrics["cosmos_acc_high_conf"].dropna().to_numpy(),
        acc_suspicious=metrics["cosmos_acc_low_conf"].dropna().to_numpy(),
        example_summary=(f"Cosmos accuracy {100 * row.cosmos_acc:.0f}%, "
                         f"channel distance {row[DISTANCE]:.0f} µm"),
    )
    print("all done")


if __name__ == "__main__":
    main()
