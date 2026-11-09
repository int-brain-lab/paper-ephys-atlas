"""
Visualize example waveforms and 3D autocorrelograms from a single insertion,
grouped by Cosmos region labels, with a probe scatter plot showing neuron locations.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from iblatlas.regions import BrainRegions
from neuropixel import trace_header

from ephys_atlas.paths import RESULTS_DIR

DATA_DIR = Path("/projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg")
CELL_AGG_DIR = Path("/projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates")
# Figures are written outside the repository (see ephys_atlas.paths).
results_dir = RESULTS_DIR.joinpath("spike_ephys")
OUTPUT_DIR = results_dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
NPZ_FILE = "2d2cdf86-4a0c-42d8-aed3-5b187f160013_wvf_3dacg.npz"
N_CHANNELS_DISPLAY = 10
N_EXAMPLES_PER_REGION = 3

br = BrainRegions()


def acronym_to_cosmos(acronyms):
    """Map fine-grained acronyms to Cosmos region labels."""
    cosmos = []
    for a in acronyms:
        try:
            idx = br.acronym2index(a)[1][0]
            cosmos_idx = br.mappings['Cosmos'][idx[0]]
            cosmos.append(str(br.acronym[cosmos_idx]))
        except Exception:
            cosmos.append('void')
    return np.array(cosmos)


def cosmos_color(region):
    """Get RGB color for a Cosmos region."""
    try:
        idx = br.acronym2index(region)[1][0][0]
        return br.rgb[idx] / 255.0
    except Exception:
        return np.array([0.5, 0.5, 0.5])


def load_insertion(data_dir, npz_file, cell_agg_dir=None):
    """Load data from a single insertion and add cosmos labels.

    If ``cell_agg_dir`` is provided, also align stPC (spike-triggered population
    coupling, ``(N, 1000)``) from ``cell_aggregates/{good_clusters.pqt, good_stpc.npy}``
    by (pid, cluster_id). Same source the segmentation model trains on
    (see pt_segmentation/dataset.py CombinedDataset).
    """
    data = np.load(data_dir / npz_file, allow_pickle=True)
    cosmos = acronym_to_cosmos(data["acronym"])
    pid_str = str(data["pid"])
    cluster_ids = np.asarray(data["cluster_ids"], dtype=np.int64)
    out = {
        "waveforms": data["mean_waveforms"],
        "acg_3d": data["acg_3d"],
        "n_spikes": data["n_spikes"],
        "cosmos": cosmos,
        "xyz": data["xyz"],
        "peak_channel": data["peak_channel"],
        "cluster_ids": cluster_ids,
        "pid": pid_str,
        "stpc": None,
        "coupling_strength": None,
    }

    if cell_agg_dir is not None:
        pqt_path = Path(cell_agg_dir) / "good_clusters.pqt"
        stpc_path = Path(cell_agg_dir) / "good_stpc.npy"
        if pqt_path.exists() and stpc_path.exists():
            import pandas as pd
            df = pd.read_parquet(pqt_path, columns=["pid", "cluster_id",
                                                     "coupling_strength"])
            mask = df["pid"].astype(str).values == pid_str
            sub_idx = np.where(mask)[0]
            if sub_idx.size:
                sub = df.iloc[sub_idx]
                cid_to_row = {int(c): sub_idx[k]
                              for k, c in enumerate(sub["cluster_id"].values)}
                stpc_all = np.load(stpc_path, mmap_mode="r")
                stpc = np.full((len(cluster_ids), stpc_all.shape[1]),
                               np.nan, dtype=np.float32)
                cs = np.full(len(cluster_ids), np.nan, dtype=np.float32)
                cs_sub = sub["coupling_strength"].values
                for k, cid in enumerate(cluster_ids):
                    r = cid_to_row.get(int(cid))
                    if r is not None:
                        stpc[k] = stpc_all[r]
                        # find local position to read coupling_strength
                        local_k = int(np.where(sub_idx == r)[0][0])
                        cs[k] = cs_sub[local_k]
                out["stpc"] = stpc
                out["coupling_strength"] = cs
    return out


def _strip_axes(ax, keep_title: bool = True) -> None:
    """Hide all spines/ticks/labels but optionally keep the title."""
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    if not keep_title:
        ax.set_title("")


def _scale_bar(ax, x0, y0, dx=None, dy=None,
               x_label=None, y_label=None,
               color="black", lw=2.0, fs=12,
               x_pad=4, y_pad=4) -> None:
    """L-shaped scale bar at (x0, y0) in data coords. dx/dy are signed lengths."""
    if dx is not None:
        ax.plot([x0, x0 + dx], [y0, y0], color=color, lw=lw, clip_on=False)
        if x_label:
            ax.annotate(x_label, xy=(x0 + dx / 2, y0),
                        xytext=(0, -y_pad), textcoords="offset points",
                        ha="center", va="top", fontsize=fs, color=color)
    if dy is not None:
        ax.plot([x0, x0], [y0, y0 + dy], color=color, lw=lw, clip_on=False)
        if y_label:
            ax.annotate(y_label, xy=(x0, y0 + dy / 2),
                        xytext=(-x_pad, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=fs, color=color)


def plot_insertion(data, n_examples=N_EXAMPLES_PER_REGION, drop_examples=None,
                   parent_fig=None, add_suptitle=True, wspace=0.3,
                   show_stpc_text=True):
    """Plot probe scatter + waveforms + 3D ACGs grouped by cosmos region.

    drop_examples : optional list of ``(region, occurrence_index)`` tuples to
        drop after rows are sorted by depth. e.g. ``[("OLF", 1)]`` drops the
        second OLF neuron in display order (top-to-bottom).
    parent_fig : if given (a Figure or SubFigure), draw into it instead of
        creating a new top-level figure. The function still returns the
        figure-like object it drew into.
    """
    cosmos = data["cosmos"]
    valid_mask = (cosmos != "root") & (cosmos != "void")
    regions = sorted(set(cosmos[valid_mask]))

    # Collect example rows: top-n by waveform ptp per region, then sort by depth
    rows = []
    for region in regions:
        mask = cosmos == region
        idxs = np.where(mask)[0]
        # Rank by max ptp across channels for clearer waveforms
        ptps = np.array([np.ptp(data["waveforms"][i], axis=1).max() for i in idxs])
        order = np.argsort(-ptps)
        for j in range(min(n_examples, len(idxs))):
            rows.append((region, idxs[order[j]]))
    # Sort by depth (z coordinate)
    depth_all = data["xyz"][:, 2]
    rows.sort(key=lambda r: -depth_all[r[1]])  # deep to shallow (top to bottom)

    if drop_examples:
        drop_set = {(str(r), int(i)) for r, i in drop_examples}
        counts: dict[str, int] = {}
        kept = []
        for region, idx in rows:
            c = counts.get(region, 0)
            if (region, c) not in drop_set:
                kept.append((region, idx))
            counts[region] = c + 1
        rows = kept

    has_stpc = data.get("stpc") is not None
    n = len(rows)
    # Add an extra short bottom row for the shared ACG colorbar.
    if parent_fig is None:
        if has_stpc:
            fig = plt.figure(figsize=(17, 2.2 * n + 0.6))
        else:
            fig = plt.figure(figsize=(14, 2.2 * n + 0.6))
    else:
        fig = parent_fig
    if has_stpc:
        gs = fig.add_gridspec(
            n + 1, 4,
            width_ratios=[0.8, 2, 2, 1.6],
            height_ratios=[1] * n + [0.06],
            wspace=wspace, hspace=0.3,
        )
    else:
        gs = fig.add_gridspec(
            n + 1, 3,
            width_ratios=[0.8, 2, 2],
            height_ratios=[1] * n + [0.06],
            wspace=wspace, hspace=0.3,
        )

    # -- Electrode array with neuron overlay (left column, spans all data rows) --
    ax_probe = fig.add_subplot(gs[:n, 0])

    h = trace_header()
    elec_x = np.array(h['x'])  # um
    elec_y = np.array(h['y'])  # um
    ax_probe.scatter(elec_x, elec_y, c="0.85", s=8, marker="s", zorder=1)

    peak_channels = data["peak_channel"]
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-3, 3, size=len(peak_channels))

    neuron_x = np.zeros(len(peak_channels))
    neuron_y = np.zeros(len(peak_channels))
    for ni, pc in enumerate(peak_channels):
        pc_clamped = min(pc, len(elec_x) - 1)
        neuron_x[ni] = elec_x[pc_clamped] + jitter[ni]
        neuron_y[ni] = elec_y[pc_clamped]

    for region in regions:
        mask = cosmos == region
        color = cosmos_color(region)
        ax_probe.scatter(
            neuron_x[mask], neuron_y[mask],
            c=[color], s=50, alpha=0.6, label=region, zorder=2,
        )
    for i, (region, idx) in enumerate(rows):
        color = cosmos_color(region)
        ax_probe.scatter(
            [neuron_x[idx]], [neuron_y[idx]],
            c=[color], s=150, edgecolors="k", linewidths=1.5, zorder=3,
        )

    ax_probe.set_xlim(-5, 75)
    ax_probe.set_ylim(neuron_y.min() - 50, neuron_y.max() + 50)
    ax_probe.set_title("Probe", fontsize=22, pad=18)
    _strip_axes(ax_probe)
    # 500 \u00b5m scale bar at the lower-left corner
    sb_y0 = neuron_y.min() - 30
    _scale_bar(ax_probe, x0=-2, y0=sb_y0, dy=500,
               y_label="500 \u00b5m", lw=2.5, fs=14)
    # Move legend outside the probe panel (below it).
    handles, labels_ = ax_probe.get_legend_handles_labels()
    ax_probe.legend(
        handles, labels_,
        loc="upper left", bbox_to_anchor=(0.0, -0.02),
        fontsize=14, ncol=1, frameon=False, handletextpad=0.4,
    )

    # -- Waveform / ACG / stPC panels per row --
    last_im = None
    last_acg_ax = None
    for i, (region, idx) in enumerate(rows):
        wvf = data["waveforms"][idx].T  # (40ch, 128t)
        acg = data["acg_3d"][idx]
        color = cosmos_color(region)

        peak_ch = np.argmax(np.ptp(wvf, axis=1))
        ch_start = max(0, peak_ch - N_CHANNELS_DISPLAY // 2)
        ch_end = min(wvf.shape[0], ch_start + N_CHANNELS_DISPLAY)
        ch_start = max(0, ch_end - N_CHANNELS_DISPLAY)
        wvf_subset = wvf[ch_start:ch_end] * 1e6
        peak_wvf = wvf[peak_ch] * 1e6

        # ---- Waveform ----
        ax_wvf = fig.add_subplot(gs[i, 1])
        for ch in range(wvf_subset.shape[0]):
            if (ch_start + ch) == peak_ch:
                continue
            ax_wvf.plot(wvf_subset[ch], color="0.7", lw=0.5, alpha=0.5)
        ax_wvf.plot(peak_wvf, color=color, lw=2)
        if i == 0:
            ax_wvf.set_title("Waveform (\u00b5V)", fontsize=22, pad=18)
        ax_wvf.text(-0.04, 0.5, region, transform=ax_wvf.transAxes,
                    fontsize=20, fontweight="bold", color=color,
                    ha="right", va="center")
        _strip_axes(ax_wvf)
        # Bottom-row scale bar: 1 ms (~30 samples @ 30 kHz) and 100 \u00b5V.
        if i == n - 1:
            ymin, ymax = ax_wvf.get_ylim()
            sb_x0 = 10
            sb_y0 = ymin - 0.18 * (ymax - ymin)
            _scale_bar(ax_wvf, x0=sb_x0, y0=sb_y0, dx=30, dy=100,
                       x_label="1 ms", y_label="100 \u00b5V", lw=2.0, fs=12)

        # ---- 3D ACG (per-row normalised; one shared colorbar at bottom) ----
        ax_acg = fig.add_subplot(gs[i, 2])
        amax = float(np.nanmax(acg)) if np.isfinite(acg).any() else 0.0
        acg_norm = acg / amax if amax > 0 else acg
        im = ax_acg.imshow(acg_norm, aspect="auto", cmap="viridis",
                           origin="lower", vmin=0.0, vmax=1.0)
        if i == 0:
            ax_acg.set_title("3D ACG", fontsize=22, pad=18)
        ax_acg.set_xticks([])
        ax_acg.set_yticks([])
        if i == n - 1:
            ax_acg.set_xlabel("Time lag bins", fontsize=18)
        last_im = im
        last_acg_ax = ax_acg

        # ---- stPC ----
        if has_stpc:
            ax_cp = fig.add_subplot(gs[i, 3])
            stpc_i = data["stpc"][idx]
            cs_i = (data["coupling_strength"][idx]
                    if data.get("coupling_strength") is not None else np.nan)
            if np.isfinite(stpc_i).any():
                t = np.arange(stpc_i.shape[0])
                ax_cp.plot(t, stpc_i, color=color, lw=2.5)
                ax_cp.axhline(0, color="0.5", lw=0.5, ls=":")
                if show_stpc_text and np.isfinite(cs_i):
                    ax_cp.text(
                        0.98, 0.95, f"cs={cs_i:.2f}",
                        ha="right", va="top", transform=ax_cp.transAxes,
                        fontsize=13, color=color,
                    )
            elif show_stpc_text:
                ax_cp.text(0.5, 0.5, "n/a", ha="center", va="center",
                           transform=ax_cp.transAxes, color="0.5", fontsize=14)
            if i == 0:
                ax_cp.set_title("stPC", fontsize=22, pad=18)
            ax_cp.margins(x=0)
            _strip_axes(ax_cp)
            if i == n - 1:
                ymin, ymax = ax_cp.get_ylim()
                sb_x0 = 800
                sb_y0 = ymin + 0.02 * (ymax - ymin)
                _scale_bar(ax_cp, x0=sb_x0, y0=sb_y0, dx=200, dy=1.0,
                           x_label="200 bins", y_label="1.0", lw=2.0, fs=12)

        # Connecting dashed line from probe dot to waveform row
        from matplotlib.patches import ConnectionPatch
        con_line = ConnectionPatch(
            xyA=(neuron_x[idx], neuron_y[idx]), coordsA=ax_probe.transData,
            xyB=(0, 0.5), coordsB=ax_wvf.transAxes,
            color=color, lw=1.0, alpha=0.6, linestyle="--",
        )
        fig.add_artist(con_line)

    # ---- Shared horizontal colorbar below ACG column ----
    if last_im is not None and last_acg_ax is not None:
        cbar_ax = fig.add_subplot(gs[n, 2])
        cb = fig.colorbar(last_im, cax=cbar_ax, orientation="horizontal")
        cb.set_label("Normalised rate (per neuron)", fontsize=14)
        cb.ax.tick_params(labelsize=12)

    pid = data["pid"][:8]
    if add_suptitle:
        fig.suptitle(f"Single insertion: {pid}...", fontsize=20, fontweight="bold", y=1.01)
    return fig


def plot_probe_scatter(data):
    """Plot standalone electrode array with neuron locations colored by cosmos."""
    cosmos = data["cosmos"]
    valid_mask = (cosmos != "root") & (cosmos != "void")
    regions = sorted(set(cosmos[valid_mask]))

    fig, ax = plt.subplots(figsize=(4, 14))

    # Electrode geometry
    h = trace_header()
    elec_x = np.array(h['x'])  # um
    elec_y = np.array(h['y'])  # um

    # Map electrode y to brain depth using neuron peak_channel -> xyz correspondence
    peak_channels = data["peak_channel"]
    xyz_z = data["xyz"][:, 2] * 1e3  # brain depth in mm

    # Build a mapping: electrode y (um) -> brain depth (mm) via linear fit
    elec_y_at_peak = np.array([elec_y[min(pc, len(elec_y) - 1)] for pc in peak_channels])
    from numpy.polynomial.polynomial import polyfit
    coeffs = polyfit(elec_y_at_peak, xyz_z, 1)  # linear fit
    elec_depth = coeffs[0] + coeffs[1] * elec_y  # electrode positions in brain depth (mm)

    # Draw electrode sites in brain depth coordinates
    ax.scatter(elec_x, elec_depth, c="0.85", s=8, marker="s", zorder=1)

    # Plot neurons at their x position (from peak channel) and actual brain depth
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-3, 3, size=len(peak_channels))
    neuron_x = np.array([elec_x[min(pc, len(elec_x) - 1)] for pc in peak_channels]) + jitter

    for region in regions:
        mask = (cosmos == region) & valid_mask
        color = cosmos_color(region)
        ax.scatter(
            neuron_x[mask], xyz_z[mask],
            c=[color], s=150, alpha=0.7, label=region, zorder=2,
        )

    ax.set_ylabel("Depth (mm)", fontsize=20)
    ax.set_xticks([])
    ax.set_xlim(-5, 75)
    ax.legend(fontsize=18, loc="lower left")
    ax.tick_params(labelsize=18)
    pid = data["pid"][:8]
    ax.set_title(f"Probe {pid}...", fontsize=22, fontweight="bold")
    fig.tight_layout()
    return fig


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", nargs="?", default=None,
                    help="Probe ID. Overrides NPZ_FILE if set.")
    ap.add_argument("--out_suffix", default="",
                    help="Suffix appended to output PNGs (e.g. '_04690e35').")
    args = ap.parse_args()

    npz_file = f"{args.pid}_wvf_3dacg.npz" if args.pid else NPZ_FILE
    print(f"Loading insertion {npz_file}...")
    data = load_insertion(DATA_DIR, npz_file, cell_agg_dir=CELL_AGG_DIR)
    cosmos = data["cosmos"]
    valid = cosmos[(cosmos != "root") & (cosmos != "void")]
    print(f"Cosmos regions: {np.unique(valid)}")
    if data.get("stpc") is None:
        print("(no stPC found in cell_aggregates — column will be omitted)")

    sfx = args.out_suffix
    fig = plot_insertion(data, drop_examples=[("TH", 2), ("HY", 1), ("OLF", 1)])
    out_path = OUTPUT_DIR / f"wvf_3dacg_by_region{sfx}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved figure to {out_path}")
    plt.close(fig)

    fig2 = plot_probe_scatter(data)
    out_path2 = OUTPUT_DIR / f"probe_scatter{sfx}.png"
    fig2.savefig(out_path2, dpi=150, bbox_inches="tight")
    print(f"Saved figure to {out_path2}")
    plt.close(fig2)


if __name__ == "__main__":
    main()
