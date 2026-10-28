"""Supplementary Figure 6 (this script's name is historical): adding unit-level evidence to
histology-based auto-alignment.

a. One held-out insertion: the channel-level cost matrix and the fused channel + unit cost matrix,
   each with its dynamic-time-warping path and the human alignment for reference.
b. Per held-out insertion, the high-confidence Cosmos accuracy, Beryl accuracy and channel
   distance (median over the channels of the insertion) of the channel-only and the channel + unit
   alignments (paired insertions only).

The alignments come from ``ibleatools/scripts/run_alignment_heldout.py`` (the reconstructed
histology track, ``--trace picks``); insertions missing from its output are aligned here first.
The unit cost is the likelihood of the units under the unit-level model (``UNIT_MODEL`` at
``UNIT_MODEL_REVISION`` of ``_release.py``).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig
from iblatlas.atlas import AllenAtlas

from ephysatlas.alignment.data import load_probe, split_pids
from ephysatlas.alignment.geometry import valid_xyz_mask
from ephysatlas.alignment.models import ChannelModel
from ephysatlas.alignment.result import AlignmentResult
from ephysatlas.alignment.runner import RunSettings, run_alignments
from ephys_atlas.paths import RESULTS_DIR

from _panel_labels import panel_label, place_panel_labels
from _release import (
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_TAG,
    UNIT_MODEL,
    UNIT_MODEL_REVISION,
    UNIT_PREPARED_DATA_DIR,
    VINTAGE,
    figures_dir as FIGURES_DIR,
)

# %% Settings ------------------------------------------------------------------------------------
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"heldout_{CHANNEL_MODEL_TAG}_unit_{UNIT_MODEL_REVISION}"
# Example of panel a: None picks the held-out insertion whose channel distance decreases most
# with the unit evidence (an insertion whose channel-level cost is ambiguous along the trace).
EXAMPLE_PID = None
RUN_MISSING = True  # align held-out insertions missing from ALIGNMENT_DIR before plotting
METHODS = ("histology", "histology_unit")
LABELS = {"histology": "Channel only", "histology_unit": "Channel + unit"}
COLORS = {"histology": "tab:blue", "histology_unit": "tab:orange"}
DISTANCE = "median_distance_um"  # channel distance of an insertion: the median over its channels
DISTANCE_MAX_UM = 1500.0  # larger distances are counted in the last bin
SAVE_PATH = FIGURES_DIR / "supp_fig6_unit_alignment.pdf"


def load_metrics(alignment_dir: Path = ALIGNMENT_DIR, run_missing: bool = RUN_MISSING) -> pd.DataFrame:
    """Per-insertion metrics of both methods, on the insertions both aligned; an insertion without
    units keeps its channel-only alignment (the unit evidence adds nothing)."""
    if run_missing:
        pids = split_pids(ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG), "test")
        run_alignments(
            pids,
            RunSettings(out_dir=alignment_dir, methods=METHODS, trace="picks", vintage=VINTAGE, channel_revision=CHANNEL_MODEL_TAG,
                        channel_repo_id=CHANNEL_MODEL_REPO_ID, unit_repo_id=UNIT_MODEL,
                        unit_revision=UNIT_MODEL_REVISION, unit_prepared_data_dir=UNIT_PREPARED_DATA_DIR),
            split_of={p: "test" for p in pids},
        )
    df = pd.read_csv(alignment_dir / "alignment_metrics.csv")
    no_units = df.loc[df["method"].eq(METHODS[1]) & df["error"].fillna("").str.contains("no unit evidence"), "pid"]
    fallback = df[df["method"].eq(METHODS[0]) & df["pid"].isin(no_units)].assign(method=METHODS[1])
    df = pd.concat([df[~(df["method"].eq(METHODS[1]) & df["pid"].isin(no_units))], fallback], ignore_index=True)
    df = df[df["method"].isin(METHODS) & df["error"].isna()]
    paired = df.groupby("pid")["method"].nunique() == len(METHODS)
    return df[df["pid"].isin(paired.index[paired])]


def pick_example(df: pd.DataFrame) -> str:
    """The insertion whose channel distance decreases most from the channel-only to the
    channel + unit alignment (both methods scored)."""
    wide = df.pivot(index="pid", columns="method", values=DISTANCE).dropna()
    return str((wide[METHODS[0]] - wide[METHODS[1]]).idxmax())


def human_trace_index(result: AlignmentResult, human_xyz: np.ndarray) -> np.ndarray:
    """Per channel row, the histology-trace sample nearest to the human-aligned position."""
    from scipy.spatial import cKDTree

    idx = np.full(len(human_xyz), np.nan)
    ok = valid_xyz_mask(human_xyz) & result.valid
    idx[ok] = cKDTree(result.trace_xyz).query(human_xyz[ok])[1]
    return idx


def plot_cost(ax, result: AlignmentResult, human_idx: np.ndarray, title: str):
    cost = np.asarray(result.cost_matrix, dtype=float)
    lo, hi = np.nanpercentile(cost[np.isfinite(cost)], [2, 98])
    im = ax.imshow(cost, aspect="auto", interpolation="nearest", cmap="inferno", vmin=lo, vmax=hi)
    rows = np.arange(len(human_idx))
    ax.plot(human_idx, rows, color="tab:cyan", lw=1.0, ls=(0, (2, 1.5)), label="Human alignment")
    ax.plot(result.path[:, 1], result.path[:, 0], color="white", lw=1.0, label="DTW path")
    ax.set_title(title, pad=3)
    ax.set_xlabel("Histology trace sample (10 µm)")
    ax.set_ylabel("Channel (top → tip)")
    return im


def paired_histogram(ax, df: pd.DataFrame, column: str, xlabel: str, *, bins, fmt, clip=None):
    wide = df.pivot(index="pid", columns="method", values=column).dropna()
    for method in METHODS:
        v = wide[method].to_numpy(dtype=float)
        if clip is not None:
            v = np.minimum(v, clip)
        m = float(np.median(wide[method]))
        print(f"[supp_fig6] {column} {method}: median {m:.4f}, n {len(wide)}")
        ax.hist(v, bins=bins, color=COLORS[method], alpha=0.55,
                label=f"{LABELS[method]}, median {fmt.format(m)}")
        ax.axvline(m, color=COLORS[method], lw=1.2)
    ax.text(0.5, 1.0, f"n = {len(wide)} insertions", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=5.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of insertions")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    # Accuracies pile up near 1 and distances near 0: keep the legend on the emptier side.
    ax.legend(frameon=False, fontsize=5, loc="upper right" if "distance" in column else "upper left")
    ax.spines[["top", "right"]].set_visible(False)


def make_figure(save_path: Path = SAVE_PATH, brain_atlas=None):
    figure_style()
    brain_atlas = brain_atlas or AllenAtlas()
    df = load_metrics()

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 5.6)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.0], hspace=0.45,
                             left=0.08, right=0.97, top=0.93, bottom=0.09)

    # a. Example cost matrices.
    gs_a = GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0],
                                   width_ratios=[1, 0.035, 0.28, 1, 0.035], wspace=0.08)
    pid = EXAMPLE_PID or pick_example(df)
    print(f"[supp_fig6] example {pid}")
    probe = load_probe(pid, VINTAGE)
    axes_a = []
    for k, method in enumerate(METHODS):
        result = AlignmentResult.load(ALIGNMENT_DIR / "results" / method / f"{pid}.npz")
        row = df[(df.pid == pid) & (df.method == method)].iloc[0]
        title = (f"{LABELS[method]}\nCosmos {row.cosmos_acc:.0%}, Beryl {row.beryl_acc:.0%}, "
                 f"distance {row[DISTANCE]:.0f} µm")
        ax = fig.add_subplot(gs_a[3 * k])
        im = plot_cost(ax, result, human_trace_index(result, probe["human_xyz"]), title)
        cbar = fig.colorbar(im, cax=fig.add_subplot(gs_a[3 * k + 1]))
        cbar.set_label("Channel cost" if method == "histology" else "Fused cost (a.u.)")
        axes_a.append(ax)
    axes_a[0].legend(fontsize=5.5, loc="lower left", labelcolor="white", facecolor="black",
                     framealpha=0.6, edgecolor="none")

    # b. Per-insertion scores (high-confidence channels).
    gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.35)
    axes_b = [fig.add_subplot(gs_b[i]) for i in range(3)]
    unit_bins = np.linspace(0, 1, 21)
    paired_histogram(axes_b[0], df, "cosmos_acc_high_conf", "Cosmos accuracy (high confidence)",
                     bins=unit_bins, fmt="{:.2f}")
    paired_histogram(axes_b[1], df, "beryl_acc_high_conf", "Beryl accuracy (high confidence)",
                     bins=unit_bins, fmt="{:.2f}")
    paired_histogram(axes_b[2], df, f"{DISTANCE}_high_conf",
                     "Channel distance (high confidence, µm)",
                     bins=np.linspace(0, DISTANCE_MAX_UM, 26), fmt="{:.0f} µm",
                     clip=DISTANCE_MAX_UM - 1e-6)
    axes_b[2].set_xticks([0, 500, 1000, 1500], ["0", "500", "1000", f"≥{DISTANCE_MAX_UM:.0f}"])
    for ax in axes_b[:2]:
        ax.set_xlim(0, 1)

    panel_label(axes_a[0], "a")
    panel_label(axes_b[0], "b")
    place_panel_labels(fig)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    make_figure()
