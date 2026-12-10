"""Landmark candidates, released vs auto-aligned channel coordinates, three ways to colour the probes.

For every candidate of `landmarks_candidates.py` (regions, feature), one figure per coordinate set:
    top     large sagittal slices of the volume: the salient feature | the ephys gradient | PC1-3 as inks (+ key),
            with the probe trajectories and the region outlines
    row     the nearest probes sorted by AP, anchored on the region boundary, in four blocks by plot type:
            histology | feature | gradient along the probe | PC1-3 (the last three from the recorded channels);
            one depth axis, kept identical for both coordinate sets, the reference depth (region boundary) dotted,
            colorbars below their block

The auto-alignment re-aligns every displayed probe on the fly (`landmarks.realign_channels`, pinned model), without
review. The probe selection, colour scales and probe colours do not depend on the coordinates, so flipping between the
two figures only shows what the alignment moves: trajectories, depth anchors and anatomy.
Exploratory: writes `{name}_{released|realigned}.png` and `manifest.json` (probe shifts, anchor fallbacks) under
~/Documents/figures/{DATE}_landmark_compare.
"""
# %%
import json
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.edges
import ibl_style.style
import matplotlib
import matplotlib.cm
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage

import _parent  # noqa: F401  (puts scripts/figures on sys.path)
import landmarks as lm
import landmarks_candidates as lc

DATE = "2026-12-02"
OUT_DIR = Path.home().joinpath("Documents", "figures", f"{DATE}_landmark_compare")
FIG_W, FIG_H = 260, 186  # mm
X0, TOP = 16, 13  # mm, left margin (depth axis) and top of the slices
SLICE_W, SLICE_GAP, KEY_W = 60, 6, 44  # mm, the three slices and the PC key
ROW_Y, ROW_H = 78, 80  # mm, the probe row: top and height
BLOCK_GAP, STRIP_GAP = 5, 0.5  # mm, between the plot-type blocks and between the probes of a block
GRADIENT_SIGMA_UM = 100  # along-probe smoothing, the volume gradient's sigma
DPI = 150
PROFILE_W = 36  # mm, the optional depth profile right of the probes
COORDINATES = {"released": "Released coordinates", "realigned": "Auto-aligned on the fly"}
BLOCKS = ["Histology", "{feature}", "Ephys gradient along the probe", "Ephys PC1-3"]  # block titles, probes by AP
# New candidates from a scan of the Beryl interfaces (W42 features, W46 volume): ranked on the median edge strength of
# the interface voxels (DV-stacked voxels and the DV gradient for the vertical ones), the largest single-feature
# Cohen's d between the two regions on the probes crossing both, and the number of such probes. Interfaces of the
# hippocampus / thalamus edge (DG-LP, DG-LH, DG-MG, CA3-LGd), the habenula and APN/NOT were left out.
# Comments: Cohen's d of the feature, probes crossing both regions.
NEW_VERTICAL_CANDIDATES = [
    (["IRN", "MV"], ["decay_fit_r_squared"], 14),  # intermediate reticular / medial vestibular, d 2.1, 14 probes
    (["NTS", "SPIV"], ["decay_fit_r_squared"], 14),  # solitary tract / spinal vestibular, d 1.5, 14 probes
    (["AIv", "PIR"], ["psd_theta"], 14),  # ventral insular / piriform cortex, d -1.9, 11 probes
    (["EPv", "PIR"], ["psd_delta_bpr"], 14),  # ventral endopiriform / piriform, d -1.6, 12 probes
]
NEW_CANDIDATES = [
    (["LP", "POL"], ["psd_alpha"], 14),  # lateral posterior thalamus / posterior limiting nucleus, d 1.4, 20 probes
    (["DG", "SUB"], ["rms_ap"], 14),  # dentate gyrus / subiculum, d -1.1, 20 probes
    (["LAV", "SUV"], ["psd_gamma"], 14),  # lateral / superior vestibular nuclei, d 1.6, 12 probes
    (["PO", "VPLpc"], ["polarity"], 14),  # posterior / ventral posterolateral thalamus, d -1.0, 16 probes
]


def channel_gradient(df_pid, pca, sigma_um=GRADIENT_SIGMA_UM):
    """Gradient of the recorded channels' whitened PCs along the probe, the 1-D analogue of the edges volume.

    Parameters
    ----------
    df_pid : pandas.DataFrame
        One probe's channels, with `axial_um` and the PCA's feature columns.
    pca : dict
        `ephysatlas.edges.load_whitened_pcs` output.
    sigma_um : float
        Gaussian smoothing along the probe, in um.

    Returns
    -------
    numpy.ndarray
        Per channel, median across PCs of |d PC / d depth| (per mm), channels at one depth sharing one value.
    """
    pcs = np.nan_to_num(pca["project"](df_pid[pca["feature_names"]].to_numpy()))
    depths, inv = np.unique(df_pid["axial_um"].to_numpy(), return_inverse=True)
    per_depth = np.stack([np.bincount(inv, weights=pcs[:, c]) for c in range(pcs.shape[1])], axis=1)
    per_depth /= np.bincount(inv)[:, None]
    smooth = scipy.ndimage.gaussian_filter1d(per_depth, sigma_um / np.median(np.diff(depths)), axis=0, mode="nearest")
    return np.median(np.abs(np.gradient(smooth, depths / 1e3, axis=0)), axis=1)[inv]


def zoom_box(points, margin_um, aspect, extent):
    """(x0, x1, y0, y1) um around `points` (n, 2) plus `margin_um`, widened to `aspect` (width / height).

    Each axis keeps the orientation of `extent`, the `imshow` extent of the full slice.
    """
    lo, hi = points.min(axis=0) - margin_um, points.max(axis=0) + margin_um
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    half = np.maximum(half, [half[1] * aspect, half[0] / aspect])  # grow the short side to the aspect ratio
    box = []
    for c, h, (e0, e1) in zip(centre, half, (extent[:2], extent[2:])):
        box += [c - h, c + h] if e0 < e1 else [c + h, c - h]
    return box


def pc_colors(values, lo, hi):
    """RGBA of PC1-3 values as subtractive inks, with the volume's normalization."""
    return np.c_[lm.mix_inks(np.clip((values[:, :3] - lo) / (hi - lo), 0, 1)), np.ones(len(values))]


def anchor_depth(atlas, df_pid, df_sel_pid, regions, dv):
    """`axial_um` the probe is aligned on; falls back to the released coordinates when the probe left the regions."""
    for d in (df_pid, df_sel_pid):
        try:
            if len(regions) == 2:
                return lm.region_boundary_depth(atlas, d, *regions), d is not df_pid
            return lm.alignment_depth(atlas, d, regions[0], dv), d is not df_pid
        except ValueError:
            continue
    raise ValueError(f"probe crosses none of {regions}")


def probe_depths(atlas, df, df_sel, pids, regions, dv):
    """Per probe: (channels sorted by depth, depth relative to the anchor, region spans, anchor fell back)."""
    out = {}
    for pid in pids:
        df_pid, df_sel_pid = df.loc[pid].sort_values("axial_um"), df_sel.loc[pid].sort_values("axial_um")
        anchor, fallback = anchor_depth(atlas, df_pid, df_sel_pid, regions, dv)
        spans = [(s[0] - anchor, s[1] - anchor) for r in regions
                 if (s := lm.region_depth_span(atlas, df_pid, r)) is not None]
        out[pid] = (df_pid, df_pid["axial_um"].to_numpy() - anchor, spans, fallback)
    return out


def plot_compare(atlas, df, df_sel, pca, cmy, pc_lim, edges, regions, feature, n_probes, title, kind="",
                 depth_frames=(), k=3, zoom_margin_um=None, traj_alpha=1.0, profile=None):
    """One figure: three large slices, then the probes in four blocks: histology | feature | gradient | PC1-3.

    `df` holds the coordinates shown, `df_sel` the released ones (probe selection, colour scales); `kind` prefixes
    the gradient slice title ("DV " for the vertical candidates). The depth axis spans the probes anchored in `df`
    and in every frame of `depth_frames`, so figures drawn with the same `depth_frames` share it.
    With `zoom_margin_um`, the slices are cropped around the probes' channels in `regions` (`df_sel` and `df`, plus
    this margin), to the slices' aspect ratio; `traj_alpha` is the opacity of the trajectories.
    With `profile` = (grid_um, profiles), (depth from the boundary, (n probes, len(grid)) feature values), the figure
    widens by PROFILE_W to the right of the probes for their median (+- quartiles) on the same depth axis.

    Returns
    -------
    fig : matplotlib.figure.Figure
    probes : list of dict
        Per probe: pid, median shift between `df` and `df_sel` (um), and whether its anchor fell back.
    """
    ap, ml, dv = lm.region_centroid(atlas, df_sel, regions[0])
    pids = lm.select_probes(atlas, df_sel, regions, ap, ml, dv, n_probes, sort_by="ap")
    vol = lm.load_feature_volume(feature)
    lo, hi = np.nanpercentile(vol, [5, 95]), np.nanpercentile(df_sel[feature], [5, 95])
    fnorm = matplotlib.colors.Normalize(min(lo[0], hi[0]), max(lo[1], hi[1]))
    fcmap, gcmap = matplotlib.colormaps["berlin"], matplotlib.colormaps["bone"]
    gradients = {pid: channel_gradient(df_sel.loc[pid].sort_values("axial_um"), pca) for pid in pids}
    gnorm = matplotlib.colors.Normalize(0, np.percentile(np.concatenate(list(gradients.values())), 99))
    enorm = matplotlib.colors.Normalize(0, np.nanpercentile(edges, 99))

    fig_w = FIG_W + (PROFILE_W if profile is not None else 0)
    fig_w_prev, lm.FIG_W = lm.FIG_W, fig_w  # `lm.axes_mm` places axes in this figure's mm
    fig = plt.figure(figsize=(fig_w * lm.MM, FIG_H * lm.MM))
    fig.text(X0 / fig_w, 1 - 3 / FIG_H, title, fontsize=9, weight="bold", va="top")
    aspect = np.ptp(lm.plane_extent(atlas, 0)[:2]) / np.ptp(lm.plane_extent(atlas, 0)[2:])
    if zoom_margin_um is not None:
        inside = [d.loc[lm.region_channel_mask(atlas, d, regions), ["y", "z"]] for d in (df_sel.loc[pids], df.loc[pids])]
        zoom = zoom_box(pd.concat(inside).to_numpy() * 1e6, zoom_margin_um, aspect, lm.plane_extent(atlas, 0))
    slices = [  # (image, imshow kwargs, outline / trajectory colours, title, colorbar mappable)
        (lm.slice_2d(atlas, vol, ml, 0), {"cmap": fcmap, "norm": fnorm}, ("white", "white"),
         lm.short_feature(feature), matplotlib.cm.ScalarMappable(fnorm, fcmap)),
        (lm.slice_2d(atlas, edges, ml, 0), {"cmap": gcmap, "norm": enorm}, ("tab:red", "#ffd23f"),
         f"Ephys {kind}Gradient (per mm)", matplotlib.cm.ScalarMappable(enorm, gcmap)),
        (lm.slice_2d(atlas, cmy, ml, 0), {}, ("0.1", "0.1"), "Ephys PC1-3", None),
    ]
    for i, (img, kwargs, (c_outline, c_traj), name, mappable) in enumerate(slices):
        x = X0 + i * (SLICE_W + SLICE_GAP)
        ax = lm.axes_mm(fig, x, TOP + 4, SLICE_W, SLICE_W / aspect)
        lm.show_slice(ax, atlas, img, 0, **kwargs)
        lm.overlay_region_boundary(ax, atlas, regions, ml, axis=0, color=c_outline)
        for pid in pids:
            traj = df.loc[pid][["y", "z"]].to_numpy() * 1e6
            ax.plot(traj[:, 0], traj[:, 1], color=c_traj, lw=0.5, alpha=traj_alpha)
        if zoom_margin_um is not None:
            ax.set_xlim(*zoom[:2]), ax.set_ylim(*zoom[2:])
        ax.set_title(f"{name}, sagittal {ml * 1e3:.1f} mm", fontsize=7)
        if mappable is not None:
            cax = lm.axes_mm(fig, x + SLICE_W * 0.2, TOP + 6 + SLICE_W / aspect, SLICE_W * 0.6, 1.5)
            cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
            cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            scale = lm.DISPLAY_SCALE.get(feature, 1) if i == 0 else 1
            cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, s=scale: f"{v * s:g}"))
    lm.LAYOUT["key"] = (X0 + 3 * (SLICE_W + SLICE_GAP) - 6, TOP, KEY_W, SLICE_W / aspect + 12)
    lm.plot_pc_key(fig, pca)

    depths = probe_depths(atlas, df, df_sel, pids, regions, dv)
    probes = []
    for pid, (df_pid, _, _, fallback) in depths.items():
        df_sel_pid = df_sel.loc[pid]
        common = df_pid.index.intersection(df_sel_pid.index)
        shift = np.linalg.norm(df_pid.loc[common, ["x", "y", "z"]].to_numpy()
                               - df_sel_pid.loc[common, ["x", "y", "z"]].to_numpy(), axis=1)
        probes.append({"pid": pid, "shift_um": round(float(np.median(shift)) * 1e6, 1), "fallback": bool(fallback)})
    all_depths = [d for frame in (df, *depth_frames)
                  for _, d, _, _ in probe_depths(atlas, frame, df_sel, pids, regions, dv).values()]
    ylim = (min(d.min() for d in all_depths) / k - 20, max(d.max() for d in all_depths) / k + 20)
    colors = [
        lambda d: fcmap(fnorm(d[feature].to_numpy())),
        lambda d: gcmap(gnorm(channel_gradient(d, pca))),
        lambda d: pc_colors(pca["project"](d[pca["feature_names"]].to_numpy()), *pc_lim),
    ]
    ticks = np.arange(-4000, 4001, 1000)
    blocks = lm.split(X0, FIG_W - 4 - X0, [1] * len(BLOCKS), space=BLOCK_GAP)
    for b, ((bx, bw), block_title) in enumerate(zip(blocks, BLOCKS)):
        fig.text((bx + bw / 2) / fig_w, 1 - (ROW_Y - 5) / FIG_H, block_title.format(feature=lm.short_feature(feature)),
                 fontsize=7, weight="bold", ha="center", va="bottom")
        for i, ((cx, cw), pid) in enumerate(zip(lm.split(bx, bw, [1] * len(pids), space=STRIP_GAP), pids)):
            df_pid, depth, _, _ = depths[pid]
            ax = lm.axes_mm(fig, cx, ROW_Y, cw, ROW_H)
            if b == 0:  # histology
                lm.plot_anatomy_column(ax, df_pid["atlas_id"].to_numpy(), depth / k, atlas.regions, ylim, k=k)
            else:
                lm.plot_probe_column(ax, np.c_[df_pid["lateral_um"], depth], colors[b - 1](df_pid),
                                     ylim=(depth.min() / k - 20, depth.max() / k + 20), k=k)
                ax.set_xticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            ax.set_ylim(ylim)
            ax.axhline(0, color="0.1", ls=(0, (1, 1.5)), lw=0.8)  # the alignment boundary / reference depth
            if b == i == 0:  # the single depth axis
                ax.set_yticks(ticks / k, [f"{t}" for t in ticks])
                ax.set_ylim(ylim)
                ax.set_ylabel(f"Depth from {'/'.join(regions)} (um)", fontsize=6)
                ax.spines["left"].set_visible(True)
            else:
                ax.set_yticks([])
            fig.text((cx + cw / 2) / fig_w, 1 - (ROW_Y - 0.5) / FIG_H, pid[:4], fontsize=4, ha="center",
                     va="bottom", color="0.4", rotation=90)
    for i, ((cx, cw), p) in enumerate(zip(lm.split(*blocks[0], [1] * len(pids), space=STRIP_GAP), probes)):
        fig.text((cx + cw / 2) / fig_w, 1 - (ROW_Y + ROW_H + 1.5) / FIG_H,
                 f"{p['shift_um']:.0f} um" + ("*" if p["fallback"] else ""), fontsize=4.5, ha="center", va="top",
                 rotation=90,
                 color="tab:red" if p["fallback"] else "0.2")
    y = ROW_Y + ROW_H + 11  # colorbars / notes below their block
    for (bx, bw), mappable, label, scale in [
        (blocks[1], matplotlib.cm.ScalarMappable(fnorm, fcmap), lm.short_feature(feature), lm.DISPLAY_SCALE.get(feature, 1)),
        (blocks[2], matplotlib.cm.ScalarMappable(gnorm, gcmap), "Median over PCs, per mm", 1),
    ]:
        cb = fig.colorbar(mappable, cax=lm.axes_mm(fig, bx + bw * 0.1, y, bw * 0.8, 1.5), orientation="horizontal",
                          label=label)
        cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, s=scale: f"{v * s:g}"))
    fig.text(blocks[0][0] / fig_w, 1 - (y - 1) / FIG_H, "Under each probe: median channel shift from the released\n"
             "coordinates. * re-aligned probe leaves the regions:\nanchored on its released boundary", fontsize=5,
             va="top", color="0.3")
    fig.text(blocks[3][0] / fig_w, 1 - (y - 1) / FIG_H, "PC1-3 as the inks of the key above,\nwith the volume's "
             "normalization", fontsize=5, va="top", color="0.3")
    if profile is not None:
        plot_depth_profile(lm.axes_mm(fig, FIG_W + 2, ROW_Y, PROFILE_W - 8, ROW_H), *profile, feature, ylim, k, ticks)
    lm.FIG_W = fig_w_prev
    return fig, probes


def plot_depth_profile(ax, grid, profiles, feature, ylim, k, ticks, plateau_um=(300, 1000)):
    """Median feature (+- quartiles) across probes vs depth from the boundary / k, the plateau windows shaded."""
    q = np.nanpercentile(profiles, [25, 50, 75], axis=0) * lm.DISPLAY_SCALE.get(feature, 1)
    for sign in (-1, 1):
        ax.axhspan(sign * plateau_um[0] / k, sign * plateau_um[1] / k, color="0.93", lw=0, zorder=0)
    ax.fill_betweenx(grid / k, q[0], q[2], color="0.6", alpha=0.45, lw=0)
    ax.plot(q[1], grid / k, color="0.1", lw=1)
    ax.axhline(0, color="0.1", ls=(0, (1, 1.5)), lw=0.8)
    ax.set_ylim(ylim)
    ax.set_yticks(ticks / k, [])
    ax.set_ylim(ylim)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    ax.tick_params(labelsize=5)
    ax.set_xlabel(lm.short_feature(feature), fontsize=6)
    ax.set_title(f"Median, quartiles\n{len(profiles)} probes, released", fontsize=6, pad=3)



if __name__ == "__main__":
    lm.download_data()
    ibl_style.style.figure_style()
    lm.FIG_W, lm.FIG_H = FIG_W, FIG_H  # `lm.axes_mm` places axes in this figure's mm
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    pca = ephysatlas.edges.load_whitened_pcs(lm.VOLUME_FILE, atlas)
    pc_lim = np.nanpercentile(pca["pcs"][pca["valid"]][:, :3], [2, 98], axis=0)  # as panel a of the landmarks figure
    cmy = lm.mix_inks(np.nan_to_num(np.clip((pca["pcs"][..., :3] - pc_lim[0]) / (pc_lim[1] - pc_lim[0]), 0, 1)))
    cmy[~pca["valid"]] = 1
    edges = {"": ephysatlas.edges.edge_strength(pca["pcs"], pca["valid"], pca["res_um"], sigma_um=2 * pca["res_um"]),
             "DV ": lc.vertical_edge_strength(pca["pcs"], pca["valid"], pca["res_um"])}
    df_sel = lm.load_channel_dataframe()
    candidates = ([(c, "DV ", "dv_", "current") for c in lc.VERTICAL_CANDIDATES]
                  + [(c, "", "", "current") for c in lc.CANDIDATES]
                  + [(c, "DV ", "dv_", "new") for c in NEW_VERTICAL_CANDIDATES]
                  + [(c, "", "", "new") for c in NEW_CANDIDATES])
    pids = {pid for (regions, _, n), _, _, _ in candidates
            for pid in lm.select_probes(atlas, df_sel, regions, *lm.region_centroid(atlas, df_sel, regions[0]), n)}
    frames = {"released": df_sel, "realigned": lm.apply_realignment(df_sel, sorted(pids))}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for (regions, features, n_probes), kind, tag, group in candidates:
        for feature in features:
            name = f"{tag}{'-'.join(regions)}_{feature}"
            entry = {"name": name, "regions": regions, "feature": feature, "label": lm.short_feature(feature),
                     "gradient": "vertical (DV)" if kind else "3-D", "group": group, "images": {}}
            for coords, coords_title in COORDINATES.items():
                title = f"{' / '.join(regions)} · {lm.short_feature(feature)} · {coords_title}"
                fig, probes = plot_compare(atlas, frames[coords], df_sel, pca, cmy, pc_lim, edges[kind], regions,
                                           feature, n_probes, title, kind=kind,
                                           depth_frames=tuple(frames.values()))
                fig.savefig(OUT_DIR.joinpath(f"{name}_{coords}.png"), dpi=DPI)
                plt.close(fig)
                entry["images"][coords] = f"{name}_{coords}.png"
                if coords == "realigned":
                    entry["probes"] = probes
            manifest.append(entry)
            print(name, "done")
    OUT_DIR.joinpath("manifest.json").write_text(json.dumps(manifest, indent=1))
