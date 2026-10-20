"""Figure 6: electrophysiology-only probe localization.

a. An example held-out insertion: its recording on the manual alignment, averaged in 100 µm depth
   bins, and the likelihood of one depth bin over the brain under the channel-level model. A
   single bin matches several regions; the sequence of bins along the probe, with the planned
   trajectory as a prior, does not.
b. The ephys-only localization of that insertion, with the manual alignment and the planned
   trajectory it started from.
c. Held-out insertions: Cosmos accuracy, Beryl accuracy and mean channel distance of the planned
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

from _release import CHANNEL_MODEL_REPO_ID, VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"heldout_{VINTAGE}"
EXAMPLE_PID = None  # None: the held-out insertion closest to the median ephys-only Cosmos accuracy and distance
RUN_MISSING = True  # localize / align held-out insertions missing from ALIGNMENT_DIR first
METHODS = ("histology", "ephys_only")
ORDER = ("planned", "ephys_only", "histology")  # left to right in panel c
LABELS = {"histology": "Histology-based", "ephys_only": "Ephys-only", "planned": "Planned"}
COLORS = {"histology": "tab:blue", "ephys_only": "tab:green", "planned": "0.55"}
HUMAN_COLOR, BIN_COLOR = "tab:red", "tab:orange"
DISTANCE_MAX_UM = 2000.0  # larger distances are drawn at this value
SAVE_PATH = FIGURES_DIR / "figure6_ephys_only_localization.pdf"


# %% Data ----------------------------------------------------------------------------------------
def load_metrics(alignment_dir: Path = ALIGNMENT_DIR, run_missing: bool = RUN_MISSING) -> pd.DataFrame:
    """Per-insertion scores of both methods, on the insertions both scored."""
    if run_missing:
        pids = split_pids(ChannelModel(CHANNEL_MODEL_REPO_ID, VINTAGE), "test")
        run_alignments(
            pids,
            RunSettings(out_dir=alignment_dir, methods=METHODS, trace="picks", vintage=VINTAGE,
                        channel_repo_id=CHANNEL_MODEL_REPO_ID),
            split_of={p: "test" for p in pids},
        )
    df = pd.read_csv(alignment_dir / "alignment_metrics.csv")
    df = df[df["method"].isin(METHODS) & df["error"].isna()]
    paired = df.groupby("pid")["method"].nunique() == len(METHODS)
    return df[df["pid"].isin(paired.index[paired])]


def pick_example(df: pd.DataFrame) -> str:
    """The insertion whose ephys-only Cosmos accuracy and mean channel distance are both closest
    to their medians (sum of the distances of their percentile ranks to 0.5)."""
    e = df[df.method == "ephys_only"].set_index("pid")
    gap = (e["cosmos_acc"].rank(pct=True) - 0.5).abs() + (e["mean_distance_um"].rank(pct=True) - 0.5).abs()
    return str(gap.idxmin())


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


def panel_a(fig, spec, brain_atlas, human_left, human_bins, grid_xyz, nll, xlim, ylim):
    """The recording on its manual alignment, and the likelihood of its middle depth bin."""
    gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=spec, width_ratios=[1, 1, 0.05], wspace=0.12)
    good = np.flatnonzero(np.isfinite(human_bins).all(axis=1))
    b = good[len(good) // 2]
    p = human_bins[b] * 1e6

    ax_probe = fig.add_subplot(gs[0])
    coronal_background(ax_probe, brain_atlas, np.nanmedian(human_left[:, 1]) * 1e6)
    ax_probe.plot(human_left[:, 0] * 1e6, human_left[:, 2] * 1e6, color=HUMAN_COLOR, lw=2,
                  solid_capstyle="round", label="Manual alignment")
    ax_probe.scatter(*human_bins[good][:, [0, 2]].T * 1e6, s=3, color="white", lw=0, zorder=5)
    ax_probe.scatter(p[0], p[2], marker="s", s=22, fc=BIN_COLOR, ec="white", lw=0.8, zorder=6,
                     label="One depth bin")
    brain_axes(ax_probe, xlim, ylim)
    ax_probe.set_title(f"Recording, {len(human_bins)} depth bins", pad=3)
    ax_probe.legend(frameon=False, fontsize=5, loc="lower left")

    ax = fig.add_subplot(gs[1])
    grid_um = grid_xyz * 1e6
    loglik = -(nll[b] - np.nanmin(nll[b]))  # 0 at the best voxel
    mask = np.abs(grid_um[:, 1] - p[1]) <= 100.0
    coronal_background(ax, brain_atlas, p[1])
    sc = ax.scatter(grid_um[mask, 0], grid_um[mask, 2], c=loglik[mask], cmap="magma",
                    vmin=np.nanpercentile(loglik[mask], 2), vmax=0, s=7.5, marker="s", lw=0, zorder=3)
    ax.scatter(p[0], p[2], marker="s", s=18, fc=BIN_COLOR, ec="white", lw=0.8, zorder=5)
    brain_axes(ax, xlim, ylim, ylabel=False)
    ax.set_title("Its likelihood under the atlas", pad=3)
    cbar = fig.colorbar(sc, cax=fig.add_subplot(gs[2]))
    cbar.set_label("Log-likelihood\n(relative to maximum)", fontsize=5.5)
    cbar.ax.tick_params(labelsize=5)
    return ax_probe


def panel_b(ax, brain_atlas, human_left, final_left, init_left, xlim, ylim, scores):
    """The ephys-only localization of the example, zoomed on the probe."""
    coronal_background(ax, brain_atlas, np.nanmedian(human_left[:, 1]) * 1e6)
    ax.plot(human_left[:, 0] * 1e6, human_left[:, 2] * 1e6, color=HUMAN_COLOR, lw=3, alpha=0.6,
            label="Manual alignment", zorder=6, solid_capstyle="round")
    label = f"Ephys-only (Cosmos {100 * scores['cosmos_acc']:.0f}%, {scores['mean_distance_um']:.0f} µm)"
    ax.plot(final_left[:, 0] * 1e6, final_left[:, 2] * 1e6, color=COLORS["ephys_only"], lw=3,
            alpha=0.8, label=label, zorder=7, solid_capstyle="round")
    ax.plot(init_left[:, 0] * 1e6, init_left[:, 2] * 1e6, ls="--", color="0.15", lw=1.1,
            label="Planned", zorder=8)
    pts = np.concatenate([human_left, final_left, init_left]) * 1e6
    pad = 900.0
    x0, x1 = np.nanmin(pts[:, 0]) - pad, min(np.nanmax(pts[:, 0]) + pad, 0.0)
    z0, z1 = np.nanmin(pts[:, 2]) - pad, np.nanmax(pts[:, 2]) + pad
    x0 = min(x0, x1 - 0.8 * (z1 - z0))  # not narrower than 0.8x its height
    brain_axes(ax, (max(x0, xlim[0]), x1), (max(z0, ylim[0]), min(z1, ylim[1])))
    ax.set_title("Ephys-only localization", pad=3)
    ax.legend(fontsize=5, loc="upper left", facecolor="white", framealpha=0.85, edgecolor="none")


def panel_c(ax, df, column, ylabel, *, fmt, clip=None):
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
    pid = EXAMPLE_PID or pick_example(df)
    scores = df[(df.method == "ephys_only") & (df.pid == pid)].iloc[0]
    print(f"[figure6] example insertion {pid}: Cosmos {scores['cosmos_acc']:.3f}, "
          f"{scores['mean_distance_um']:.0f} um")

    # The example's held-out localization, as scored in panel c.
    res = np.load(ALIGNMENT_DIR / "results" / "ephys_only" / f"{pid}.npz", allow_pickle=True)
    probe = load_probe(pid, VINTAGE)
    localizer = EphysOnlyLocalizer(ChannelModel(CHANNEL_MODEL_REPO_ID, VINTAGE), brain_atlas)
    grid_xyz, nll = localizer.bin_likelihood_maps(probe["features"], pid=pid)
    human_left = mirror_left(probe["human_xyz"])[valid_xyz_mask(probe["human_xyz"])]
    human_bins = bin_means(mirror_left(probe["human_xyz"]), np.asarray(res["diag_bin_channel_index"]),
                           len(res["diag_bin_centre_um"]))
    final_left = mirror_left(np.asarray(res["trace_xyz"]))
    init_left = mirror_left(np.asarray(res["diag_init_xyz"]))
    xlim, ylim = left_limits(brain_atlas)

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 5.2)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.85], hspace=0.38,
                             left=0.07, right=0.97, top=0.95, bottom=0.08)
    gs_top = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[2.1, 1], wspace=0.34)
    ax_a = panel_a(fig, gs_top[0], brain_atlas, human_left, human_bins, grid_xyz, nll, xlim, ylim)
    ax_b = fig.add_subplot(gs_top[1])
    panel_b(ax_b, brain_atlas, human_left, final_left, init_left, xlim, ylim, scores)

    gs_c = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.4)
    axes_c = [fig.add_subplot(gs_c[i]) for i in range(3)]
    panel_c(axes_c[0], df, "cosmos_acc", "Cosmos accuracy", fmt="{:.2f}")
    panel_c(axes_c[1], df, "beryl_acc", "Beryl accuracy", fmt="{:.2f}")
    panel_c(axes_c[2], df, "mean_distance_um", "Mean channel distance (µm)", fmt="{:.0f} µm",
            clip=DISTANCE_MAX_UM)
    for ax in axes_c[:2]:
        ax.set_ylim(0, 1.0)
    axes_c[2].set_ylim(0, DISTANCE_MAX_UM)
    axes_c[2].set_yticks([0, 500, 1000, 1500, 2000], ["0", "500", "1000", "1500", f"≥{DISTANCE_MAX_UM:.0f}"])

    for ax, letter in zip((ax_a, ax_b, axes_c[0]), "abc"):
        panel_label(fig, ax, letter)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig, stats


if __name__ == "__main__":
    make_figure()
