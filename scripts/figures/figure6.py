"""Figure 6: electrophysiology-only probe localization.

a. The recording is averaged in 100 µm depth bins; each bin has a Student-t likelihood over the
   brain under the channel-level model (three bins of an example held-out insertion shown).
b. The trajectory parameterisation searched by simulated annealing, and the score.
c. The annealing schedule of the selected restart and its best score.
d. The search, from the planned trajectory to the inferred one.
e. Held-out insertions: Cosmos accuracy, Beryl accuracy and mean channel distance of the
   ephys-only localization and of the histology-based alignment (channel-level cost along the
   reconstructed histological track), with the planned trajectory for reference.

The per-insertion scores come from ``ibleatools/scripts/run_alignment_heldout.py``; insertions
missing from its output are localized / aligned here first.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Arc
from matplotlib.ticker import MaxNLocator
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

from _release import CHANNEL_MODEL_REPO_ID, UNIT_MODEL_REPO_ID, VINTAGE, figures_dir as FIGURES_DIR

# %% Settings ------------------------------------------------------------------------------------
ALIGNMENT_DIR = RESULTS_DIR / "alignment" / f"heldout_{VINTAGE}"
EXAMPLE_PID = "2d2cdf86-4a0c-42d8-aed3-5b187f160013"  # None: the median ephys-only Cosmos accuracy
RUN_MISSING = True  # localize / align held-out insertions missing from ALIGNMENT_DIR first
METHODS = ("histology", "ephys_only")
LABELS = {"histology": "Histology-based", "ephys_only": "Ephys-only", "planned": "Planned"}
COLORS = {"histology": "tab:blue", "ephys_only": "tab:green", "planned": "0.35"}
BIN_COLORS = ("tab:blue", "tab:orange", "tab:purple")
HUMAN_COLOR, FINAL_COLOR, INIT_COLOR = "tab:red", "tab:green", "0.15"
N_SNAPSHOTS = 14
DISTANCE_MAX_UM = 2000.0  # larger distances are counted in the last bin
SAVE_PATH = FIGURES_DIR / "figure6_ephys_only_localization.pdf"


# %% Data ----------------------------------------------------------------------------------------
def load_metrics(alignment_dir: Path = ALIGNMENT_DIR, run_missing: bool = RUN_MISSING) -> pd.DataFrame:
    """Per-insertion scores of both methods, on the insertions both scored."""
    if run_missing:
        pids = split_pids(ChannelModel(CHANNEL_MODEL_REPO_ID, VINTAGE), "test")
        run_alignments(
            pids,
            RunSettings(out_dir=alignment_dir, methods=METHODS, trace="picks", vintage=VINTAGE,
                        channel_repo_id=CHANNEL_MODEL_REPO_ID, unit_repo_id=UNIT_MODEL_REPO_ID),
            split_of={p: "test" for p in pids},
        )
    df = pd.read_csv(alignment_dir / "alignment_metrics.csv")
    df = df[df["method"].isin(METHODS) & df["error"].isna()]
    paired = df.groupby("pid")["method"].nunique() == len(METHODS)
    return df[df["pid"].isin(paired.index[paired])]


def pick_example(df: pd.DataFrame) -> str:
    """The insertion whose ephys-only Cosmos accuracy is the median (ties: the smaller distance)."""
    e = df[df.method == "ephys_only"].copy()
    e["gap"] = (e["cosmos_acc"] - e["cosmos_acc"].median()).abs()
    return str(e.sort_values(["gap", "mean_distance_um"]).iloc[0]["pid"])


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
    gs = GridSpecFromSubplotSpec(1, 5, subplot_spec=spec, width_ratios=[1, 1, 1, 1, 0.05],
                                 wspace=0.12)
    ax_probe = fig.add_subplot(gs[0])
    n_bins = len(human_bins)
    good = np.flatnonzero(np.isfinite(human_bins).all(axis=1))
    chosen = [good[0], good[len(good) // 2], good[-1]]  # top, middle, bottom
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
    shown = []
    for b in chosen:
        ap = human_bins[b, 1] * 1e6
        shown.append(np.abs(grid_um[:, 1] - ap) <= 100.0)
    lo = np.nanpercentile(np.concatenate([loglik[b][m] for b, m in zip(chosen, shown)]), 2)
    for k, (b, mask, color) in enumerate(zip(chosen, shown, BIN_COLORS)):
        ax = fig.add_subplot(gs[k + 1])
        ap = human_bins[b, 1] * 1e6
        coronal_background(ax, brain_atlas, ap)
        sc = ax.scatter(grid_um[mask, 0], grid_um[mask, 2], c=loglik[b][mask], cmap="magma",
                        vmin=lo, vmax=0, s=7.5, marker="s", lw=0, zorder=3)
        ax.plot(human_left[:, 0] * 1e6, human_left[:, 2] * 1e6, color=HUMAN_COLOR, lw=1, alpha=0.8,
                zorder=4)
        p = human_bins[b] * 1e6
        ax.scatter(p[0], p[2], marker="s", s=18, fc=color, ec="white", lw=0.8, zorder=5)
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(1.5)
        brain_axes(ax, xlim, ylim, ylabel=False)
        ax.set_title(f"{('Top', 'Middle', 'Bottom')[k]} bin (AP {ap:.0f} µm)", color=color, pad=3)
    cbar = fig.colorbar(sc, cax=fig.add_subplot(gs[4]))
    cbar.set_label("Bin log-likelihood\n(relative to its maximum)", fontsize=5.5)
    cbar.ax.tick_params(labelsize=5)
    return ax_probe


def panel_b(ax):
    """Cartoon of the four-section trajectory (left) and the searched parameters and score (right)."""
    ax.set_axis_off()
    ax.set_xlim(-1.3, 1.5)
    ax.set_ylim(-0.1, 1.1)
    v = np.array([[-0.78, 0.95], [-0.73, 0.72], [-0.69, 0.49], [-0.59, 0.27], [-0.53, 0.05]])
    ax.plot(v[:, 0], v[:, 1], "-o", color="0.12", lw=2.5, ms=3, solid_capstyle="round", zorder=10)
    for i in range(4):
        p = 0.5 * (v[i] + v[i + 1])
        ax.text(p[0] - 0.1, p[1], f"section {i + 1}", fontsize=5, ha="right", va="center")
    # Centre of the trajectory.
    centre = 0.5 * (v[1] + v[2])
    ax.scatter(*centre, s=16, color="tab:red", zorder=20)
    # Inclination theta from the vertical at the top.
    start = v[0]
    ax.plot([start[0], start[0]], [start[1], start[1] - 0.24], ls="--", lw=0.7, color="0.45")
    a0 = np.degrees(np.arctan2(*(v[1] - v[0])[::-1])) % 360
    ax.add_patch(Arc(start, 0.2, 0.2, theta1=min(270.0, a0), theta2=max(270.0, a0), lw=0.7))
    ax.text(start[0] + 0.06, start[1] - 0.08, r"$\theta$", fontsize=6)
    # Bends: dashed continuation of the incoming section and the angle to the outgoing one.
    for j in range(1, 4):
        inc = (v[j] - v[j - 1]) / np.linalg.norm(v[j] - v[j - 1])
        out = (v[j + 1] - v[j]) / np.linalg.norm(v[j + 1] - v[j])
        ax.plot(*np.c_[v[j], v[j] + 0.18 * inc], ls="--", lw=0.7, color="0.48")
        a_in, a_out = (np.degrees(np.arctan2(u[1], u[0])) % 360 for u in (inc, out))
        end = a_in + ((a_out - a_in + 180.0) % 360.0) - 180.0
        ax.add_patch(Arc(v[j], 0.16, 0.16, theta1=min(a_in, end), theta2=max(a_in, end), lw=0.7))
        ax.text(v[j][0] + 0.09, v[j][1] - 0.02, rf"$\Delta\alpha_{j}$", fontsize=5.5)
    # Parameters and score.
    x0 = -0.05
    ax.text(x0, 1.02, "Simulated annealing over", fontsize=6, fontweight="bold", va="top")
    ax.text(x0, 0.9, "• centre $x, y, z$ (red)\n• inclination $\\theta$, azimuth $\\phi$\n"
            "• length\n• 3 bends $\\Delta\\alpha_j \\leq 10^\\circ$", fontsize=5.5, va="top",
            linespacing=1.45)
    ax.text(x0, 0.4, "Score", fontsize=6, fontweight="bold", va="top")
    ax.text(x0, 0.29, r"$S = \frac{1}{T}\sum_b \left[t_b + \mathrm{out}_b\right] + \Pi_{\mathrm{plan}}$",
            fontsize=6.5, va="top")
    ax.text(x0, 0.1, "Student-t bin likelihoods\n+ planned-trajectory prior", fontsize=5,
            va="top", color="0.3", linespacing=1.3)


def best_restart_history(diag: dict):
    rows = np.asarray(diag["history_restart"]) == int(diag["best_restart"])
    return {k: np.asarray(diag[k])[rows] for k in ("history_iteration", "history_temperature",
                                                     "history_best_score", "history_best_xyz")}


def panel_c(ax, hist):
    it = hist["history_iteration"]
    ax.plot(it, hist["history_temperature"], color="k", lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Temperature")
    ax2 = ax.twinx()
    ax2.plot(it, hist["history_best_score"], color="tab:green", lw=1.0)
    ax2.set_ylabel("Best score $c_p S$", color="tab:green")
    ax2.tick_params(axis="y", colors="tab:green", labelsize=5)
    ax.set_title("Annealing schedule", pad=3)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)


def panel_d(fig, ax, brain_atlas, hist, human_left, final_left, init_left, xlim, ylim):
    snaps = hist["history_best_xyz"]
    its = hist["history_iteration"]
    keep = np.unique(np.linspace(0, len(snaps) - 1, min(N_SNAPSHOTS, len(snaps))).round().astype(int))
    coronal_background(ax, brain_atlas, np.nanmedian(human_left[:, 1]) * 1e6)
    ax.plot(human_left[:, 0] * 1e6, human_left[:, 2] * 1e6, color=HUMAN_COLOR, lw=4, alpha=0.3,
            label="Manual alignment", zorder=6)
    ax.plot(final_left[:, 0] * 1e6, final_left[:, 2] * 1e6, color=FINAL_COLOR, lw=4, alpha=0.35,
            label="Ephys-only", zorder=7)
    cmap = plt.get_cmap("viridis")
    norm = mpl.colors.Normalize(vmin=float(its.min()), vmax=float(max(its.max(), its.min() + 1)))
    for i in keep:
        ax.plot(snaps[i][:, 0] * 1e6, snaps[i][:, 2] * 1e6, color=cmap(norm(its[i])), lw=0.9,
                alpha=0.9, zorder=10)
    ax.plot(init_left[:, 0] * 1e6, init_left[:, 2] * 1e6, ls="--", color=INIT_COLOR, lw=1.1,
            label="Planned (start)", zorder=12)
    # Zoom on the search region.
    pts = np.concatenate([human_left, final_left, init_left, snaps[keep].reshape(-1, 3)]) * 1e6
    pad = 700.0
    x0, x1 = np.nanmin(pts[:, 0]) - pad, min(np.nanmax(pts[:, 0]) + pad, 0.0)
    z0, z1 = np.nanmin(pts[:, 2]) - pad, np.nanmax(pts[:, 2]) + pad
    x0 = min(x0, x1 - 0.8 * (z1 - z0))  # not narrower than 0.8x its height
    brain_axes(ax, (max(x0, xlim[0]), x1), (max(z0, ylim[0]), min(z1, ylim[1])))
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("Iteration", fontsize=5.5)
    cbar.ax.tick_params(labelsize=5)
    ax.set_title("Search progression", pad=3)
    ax.legend(fontsize=4.8, loc="lower left", facecolor="white", framealpha=0.85, edgecolor="none")


def paired_histogram(ax, df, column, xlabel, *, bins, fmt, clip=None, planned=True):
    wide = df.pivot(index="pid", columns="method", values=column).dropna()
    series = {m: wide[m].to_numpy(dtype=float) for m in METHODS}
    if planned:
        plan = df[df.method == METHODS[0]].set_index("pid").loc[wide.index, f"planned_{column}"]
        series = {"planned": plan.to_numpy(dtype=float), **series}
    for name, v in series.items():
        m = float(np.nanmean(v))
        shown = np.minimum(v, clip) if clip is not None else v
        if name == "planned":
            ax.hist(shown, bins=bins, histtype="step", color=COLORS[name], lw=0.9, ls="--",
                    label=f"{LABELS[name]}, mean {fmt.format(m)}")
        else:
            ax.hist(shown, bins=bins, color=COLORS[name], alpha=0.5,
                    label=f"{LABELS[name]}, mean {fmt.format(m)}")
        ax.axvline(m, color=COLORS[name], lw=1.1, ls="--" if name == "planned" else "-")
    p = wilcoxon(wide[METHODS[0]], wide[METHODS[1]]).pvalue
    ax.text(0.5, 1.0, f"n = {len(wide)}; histology vs ephys-only, paired Wilcoxon p = {p:.1g}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of insertions")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=4.8, loc="upper right" if "distance" in column else "upper left",
              facecolor="white", framealpha=0.85, edgecolor="none")
    ax.spines[["top", "right"]].set_visible(False)


def panel_label(fig, ax, label, dx=-0.05):
    box = ax.get_position()
    fig.text(box.x0 + dx, box.y1 + 0.012, label, fontweight="bold", fontsize=9, ha="left", va="bottom")


# %% Figure --------------------------------------------------------------------------------------
def make_figure(save_path: Path = SAVE_PATH, brain_atlas=None, df: pd.DataFrame = None):
    figure_style()
    brain_atlas = brain_atlas or AllenAtlas()
    df = load_metrics() if df is None else df
    pid = EXAMPLE_PID or pick_example(df)
    print(f"[figure6] example insertion {pid}")

    channel_model = ChannelModel(CHANNEL_MODEL_REPO_ID, VINTAGE)
    localizer = EphysOnlyLocalizer(channel_model, brain_atlas)
    probe = load_probe(pid, VINTAGE)
    result = localizer.localize(probe["features"], probe["planned_xyz"], pid=pid, record_history=True)
    diag = result.diagnostics
    grid_xyz, nll = localizer.bin_likelihood_maps(probe["features"], pid=pid)
    human_left = mirror_left(probe["human_xyz"])[valid_xyz_mask(probe["human_xyz"])]
    human_bins = bin_means(mirror_left(probe["human_xyz"]), np.asarray(diag["bin_channel_index"]),
                           len(diag["bin_centre_um"]))
    hist = best_restart_history(diag)
    final_left = mirror_left(result.trace_xyz)
    init_left = np.asarray(diag["init_xyz"])
    xlim, ylim = left_limits(brain_atlas)

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 7.4)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.15, 0.85], hspace=0.42,
                             left=0.07, right=0.97, top=0.95, bottom=0.07)
    ax_a = panel_a(fig, outer[0], brain_atlas, human_left, human_bins, grid_xyz, nll, xlim, ylim)
    gs_mid = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.25, 0.85, 1.1],
                                     wspace=0.7)
    ax_b = fig.add_subplot(gs_mid[0])
    panel_b(ax_b)
    ax_c = fig.add_subplot(gs_mid[1])
    panel_c(ax_c, hist)
    ax_d = fig.add_subplot(gs_mid[2])
    panel_d(fig, ax_d, brain_atlas, hist, human_left, final_left, init_left, xlim, ylim)

    gs_e = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.35)
    axes_e = [fig.add_subplot(gs_e[i]) for i in range(3)]
    unit_bins = np.linspace(0, 1, 21)
    paired_histogram(axes_e[0], df, "cosmos_acc", "Cosmos accuracy", bins=unit_bins, fmt="{:.2f}")
    paired_histogram(axes_e[1], df, "beryl_acc", "Beryl accuracy", bins=unit_bins, fmt="{:.2f}")
    paired_histogram(axes_e[2], df, "mean_distance_um", "Mean channel distance (µm)",
                     bins=np.linspace(0, DISTANCE_MAX_UM, 26), fmt="{:.0f} µm",
                     clip=DISTANCE_MAX_UM - 1e-6)
    axes_e[2].set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1000", "1500", f"≥{DISTANCE_MAX_UM:.0f}"])
    for ax in axes_e[:2]:
        ax.set_xlim(0, 1)

    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d, axes_e[0]), "abcde"):
        panel_label(fig, ax, letter)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {save_path}")
    return fig, result


if __name__ == "__main__":
    make_figure()
