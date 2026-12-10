"""Supplementary landmark figures: two more region-pair landmarks, and an interface crossed between probes.

DROPPED (2026-12-08): the targeting figure (`figure_targeting`) is not in the paper; its code is kept to come back
to it, and `python landmarks_supplementary.py --targeting` still writes it. Only the interfaces figure is written by
default.

`figure_interfaces` -> landmarks_supplementary_interfaces.pdf, one block per region pair of `INTERFACES`
    a, c. Sagittal slices of the landmark feature and of PC1-3 of the volume (zoomed on the probes, outlines of both
          regions, probe trajectories), and the `N_PROBES` probes crossing both regions nearest to the upper region's
          centroid, aligned on the boundary and sorted by AP: feature | PC1-3 | anatomy; right of them, the median
          (+- quartiles) of the feature vs depth from the boundary over every probe crossing both regions. A probe
          crosses both regions with >= `MIN_REGION_CHANNELS` channels in each (and in `REQUIRED_AREAS`: MO layer 5).
          The slices carry the feature colourbar and a small PC1-3 ink key.
    b, d. Cross-plot of all the features of the volume: each feature z-scored over all the channels of the atlas
          dataset, mean z-score of the channels of the upper region (x) vs the lower one (y), whiskers +-1 SEM across probes; colour: Cohen's d (lower - upper), shape:
          family (LFP, BPR, AP band, waveform); the `N_PER_FAMILY` largest |d| of each family are labelled and listed.
`figure_targeting` (DROPPED) -> landmarks_supplementary_targeting.pdf, two regions adjacent along AP (`TARGETING`, IC / CB)
    Most probes go through one region or the other, so the probes are not aligned on a boundary: each one is drawn at
    its atlas coordinates, and they are ordered by AP so that the transition shows up across the probes.
    a. Sagittal feature and PC1-3 slices, trajectories coloured by AP order.
    b. Feature vs AP of the channels within `NEAR_UM` of the other region: median +- quartiles per region in
       `AP_BIN_UM` bins, one dot per probe and region.
    c. The `N_TARGET` probes with >= `MIN_CHANNELS` such channels nearest to the other region, in the AP order of the
       slices, on the atlas DV axis: feature | PC1-3 | anatomy.
    d. Cross-plot as in `figure_interfaces`, on the channels within `NEAR_UM` of the other region.

Coordinates: the probes drawn (and those of the depth profiles) are re-aligned on the fly along their histology track
with the channel-level model pinned in `landmarks` (`landmarks.apply_realignment`); a re-alignment moving a probe by more
than `MAX_SHIFT_UM` (median channel shift) is not used and the probe keeps its released coordinates. The probe
selection, the slice positions, the cross-plots and the targeting AP profile pool every channel of the regions and use
the released coordinates.

Reproducible from public data only: `landmarks.download_data` fetches the channel features (`FEATURES_VINTAGE`) and the
50 um encoding volume (`VOLUME_VINTAGE`), the re-alignment uses the channel model pinned on the Hugging Face Hub and the
published histology tracks; the atlas comes with ephysatlas. Both figures are ibl_style double-column figures
(`ibl_style.utils.double_column_fig`, 180 mm wide) drawn with `ibl_style.style.figure_style`. Writes the PDF and PNG of
each figure under `landmarks.FIGURES_DIR`.
"""
# %%
import argparse
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.edges
import ibl_style.style
import ibl_style.utils
import matplotlib
import matplotlib.cm
import matplotlib.colors
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import scipy.ndimage

import landmarks as lm
from _panel_labels import panel_label, place_panel_labels

INTERFACES = [(["SUB", "SCm"], "spike_width_secs"), (["MO", "CP"], "slowness_s_per_m")]  # (upper, lower), feature
N_PROBES = 14
MIN_REGION_CHANNELS = 10  # interfaces: a probe needs this many channels in each region (and in each REQUIRED_AREAS)
REQUIRED_AREAS = {"MO": ["MOp5", "MOs5"]}  # upper region -> areas a probe must sample (any of): MO probes reach layer 5
TARGETING = (["IC", "CB"], "cor_ratio")  # regions adjacent along AP, feature
NEAR_UM = 1000  # targeting: channels within this distance of the other region are the interface channels
MIN_CHANNELS, N_TARGET, AP_BIN_UM = 10, 24, 150
N_PER_FAMILY = 4  # cross-plots: features labelled per family
STRIP_LAYOUT = "blocks"  # probe strips: "blocks" (feature, PC1-3, anatomy) or "interleaved" (per probe)
MAX_SHIFT_UM = 333  # re-alignments moving a probe more than this are not used
ZOOM_MARGIN_UM = 400  # slices: margin around the probes' channels in the regions
FAMILY_MARKERS = {"LFP": "o", "BPR": "D", "AP": "s", "Waveform": "^"}
NAMES = {"rms_lf": "LF RMS", "rms_lf_bpr": "LF RMS BPR", "rms_ap": "AP RMS", "cor_ratio": "AP correlation ratio",
         "alpha_mean": "Loc. alpha mean", "alpha_std": "Loc. alpha std", "tip_val": "Tip value",
         "spike_width_secs": "Spike width", "predepolarisation_width_secs": "Pre-depol. width",
         "slowness_s_per_m": "Slowness", "slowness_s_per_m_std": "Slowness std", "spatial_spread_um": "Spatial spread",
         "spatial_spread_um_std": "Spatial spread std", "spike_count": "Spike rate",
         "peak_to_trough_ratio_log": "Peak/trough ratio (log)", "decay_fit_r_squared": "Decay fit R2"}
UNITS = {"slowness_s_per_m": "Slowness (s/m)", "cor_ratio": "AP correlation ratio", "spike_width_secs": "Spike width (ms)",
         "spatial_spread_um": "Spatial spread (um)"}


# ---------------------------------------------------------------------------------------------- layout helpers
MM = ibl_style.utils.MM_TO_INCH


def new_figure(height_mm):
    """ibl_style double-column figure (180 mm wide), `height_mm` tall, drawn with the ibl_style rc parameters."""
    ibl_style.style.figure_style()
    fig = ibl_style.utils.double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], height_mm * MM)
    return fig


def axes_mm(fig, x, y, w, h):
    """Axes at (x, y, w, h) mm from the top-left corner of `fig`."""
    fw, fh = fig.get_size_inches() / MM
    return fig.add_axes([x / fw, 1 - (y + h) / fh, w / fw, h / fh])


def text_mm(fig, x, y, s, **kwargs):
    """Figure text at (x, y) mm from the top-left corner of `fig`."""
    fw, fh = fig.get_size_inches() / MM
    return fig.text(x / fw, 1 - y / fh, s, **kwargs)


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


def rect_mm(fig, x, y, w, h, **kwargs):
    """Filled rectangle at (x, y, w, h) mm from the top-left corner of `fig`."""
    fw, fh = fig.get_size_inches() / MM
    fig.add_artist(matplotlib.patches.Rectangle((x / fw, 1 - (y + h) / fh), w / fw, h / fh, lw=0,
                                                transform=fig.transFigure, **kwargs))


def feature_label(feature):
    """Axis / colourbar label of a feature, with its display unit."""
    return UNITS.get(feature, lm.short_feature(feature))


def tick_formatter(feature):
    scale = lm.DISPLAY_SCALE.get(feature, 1)
    return matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * scale:g}")


# ---------------------------------------------------------------------------------------------- features
def family(feature):
    """BPR (band power ratios), LFP (other LF powers and spectrum fits), AP (AP-band RMS, correlation) or Waveform."""
    if feature.endswith("_bpr"):
        return "BPR"
    if feature in ("rms_ap", "cor_ratio"):
        return "AP"
    if feature.startswith(("rms_lf", "psd_", "aperiodic_", "decay_")):
        return "LFP"
    return "Waveform"


def pretty(feature):
    """Short display name: `NAMES`, else LFP band powers / BPRs / residuals and a capitalised fallback."""
    if feature in NAMES:
        return NAMES[feature]
    if feature.startswith("psd_"):
        parts = feature[4:].split("_")
        band = parts[-2] if parts[-1] == "bpr" else parts[-1]
        band = "LFP" if band == "lfp" else band.capitalize()
        return f"{band} {'residual' if parts[0] == 'residual' else 'BPR' if parts[-1] == 'bpr' else 'power'}"
    return feature.replace("_", " ").capitalize()


def pc_inks(pca):
    """PC1-3 of the volume as inks (AP, ML, DV, 3) RGB, white outside the brain, and the (2, 3) PC limits used."""
    pc_lim = np.nanpercentile(pca["pcs"][pca["valid"]][:, :3], [2, 98], axis=0)
    cmy = lm.mix_inks(np.nan_to_num(np.clip((pca["pcs"][..., :3] - pc_lim[0]) / (pc_lim[1] - pc_lim[0]), 0, 1)))
    cmy[~pca["valid"]] = 1
    return cmy, pc_lim


def channel_inks(df, pca, pc_lim):
    """PC1-3 of each channel of `df` as RGBA inks, with the volume's normalisation."""
    pcs = pca["project"](df[pca["feature_names"]].to_numpy())[:, :3]
    return np.c_[lm.mix_inks(np.clip((pcs - pc_lim[0]) / (pc_lim[1] - pc_lim[0]), 0, 1)), np.ones(len(pcs))]


# ---------------------------------------------------------------------------------------------- cross-plot
def crossplot_table(atlas, df, upper, lower, features, mu, sd):
    """Per feature: z-scored channel means of both regions, SEM across probes, Cohen's d (lower - upper), family.

    Parameters
    ----------
    atlas : ephysatlas.anatomy.ClassifierAtlas
    df : pandas.DataFrame
        Channels, indexed by (pid, channel); those labelled in `upper` / `lower` (or a descendant) are used.
    upper, lower : str
    features : list of str
    mu, sd : pandas.Series
        Mean and SD of each feature over all the channels, for the z-scoring.

    Returns
    -------
    pandas.DataFrame
        Indexed by feature, sorted by decreasing |d|: x, y (means), x_sem, y_sem, x_n, y_n (channels), d, family.
    """
    rows, chans = {}, {}
    for side, region in (("x", upper), ("y", lower)):
        z = (df.loc[lm.region_channel_mask(atlas, df, region), features] - mu) / sd
        per_probe = z.groupby(level="pid").mean()
        rows[side], rows[f"{side}_sem"] = z.mean(), per_probe.std() / np.sqrt(len(per_probe))
        rows[f"{side}_n"] = pd.Series(len(z), index=features)
        chans[side] = z
    a, b = chans["x"], chans["y"]
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    out = pd.DataFrame(rows)
    out["d"] = (b.mean() - a.mean()) / pooled
    out["family"] = [family(f) for f in features]
    return out.sort_values("d", key=np.abs, ascending=False)


def label_codes(table, n_per_family=N_PER_FAMILY):
    """{feature: code} for the `n_per_family` largest |d| of each family: L1.., B1.., A1.., W1.. (`table` by |d|)."""
    top = table.groupby("family", sort=False).head(n_per_family)
    return {f: f"{fam[0]}{i}" for fam in FAMILY_MARKERS for i, f in enumerate(top.index[top["family"] == fam], 1)}


def place_labels(ax, xy, others, step=0.5, min_pt=8, iterations=300):
    """Label positions (points offsets) pushed apart from each other and from the markers, display units.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    xy : numpy.ndarray
        (n, 2) data coordinates of the labelled markers.
    others : numpy.ndarray
        (m, 2) data coordinates of every marker, to keep the labels off.
    step : float
        Fraction of the overlap corrected at each iteration.
    min_pt : float
        Minimum distance between two labels and between a label and a marker, in points.

    Returns
    -------
    numpy.ndarray
        (n, 2) offsets in points from each marker.
    """
    to_pt = 72 / ax.figure.dpi
    anchors = ax.transData.transform(xy) * to_pt
    markers = ax.transData.transform(others) * to_pt
    away = anchors - anchors.mean(axis=0)
    pos = anchors + 7 * away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-6)
    for _ in range(iterations):
        moved = False
        for i in range(len(pos)):
            for other in np.r_[np.delete(pos, i, axis=0), markers]:
                delta = pos[i] - other
                dist = np.linalg.norm(delta)
                if dist < min_pt:
                    pos[i] += step * (min_pt - dist) * (delta / dist if dist > 1e-6 else np.array([1.0, 0.0]))
                    moved = True
        if not moved:
            break
    return pos - anchors


def d_colors(d_lim):
    """Colormap and norm of Cohen's d, symmetric around 0."""
    return matplotlib.colormaps["RdBu_r"], matplotlib.colors.Normalize(-d_lim, d_lim)


def crossplot_lim(table):
    """Half-width of a square cross-plot holding every marker and its whiskers, rounded up to 0.5."""
    reach = table[["x", "y"]].abs().to_numpy() + table[["x_sem", "y_sem"]].to_numpy()
    return np.ceil(np.nanmax(reach) * 1.1 * 2) / 2


def plot_feature_crossplot(ax, table, upper, lower, d_lim, codes, marker_size=14, label_pt=8, fontsize=5, lim=None):
    """Cross-plot of the z-scored channel means of two regions, one marker per feature, the `codes` labelled."""
    cmap, norm = d_colors(d_lim)
    lim = crossplot_lim(table) if lim is None else lim
    ax.plot([-lim, lim], [-lim, lim], color="0.6", ls="--", lw=0.5, zorder=0)
    ax.axhline(0, color="0.88", lw=0.5, zorder=0), ax.axvline(0, color="0.88", lw=0.5, zorder=0)
    order = table.iloc[::-1]  # largest |d| drawn last, on top
    ax.errorbar(order["x"], order["y"], xerr=order["x_sem"], yerr=order["y_sem"], fmt="none", ecolor="0.6",
                elinewidth=0.4, zorder=2)
    for fam, marker in FAMILY_MARKERS.items():
        sel = order[order["family"] == fam]
        ax.scatter(sel["x"], sel["y"], s=marker_size, marker=marker, c=cmap(norm(sel["d"].to_numpy())),
                   edgecolors="0.2", linewidths=0.3, zorder=4)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel=f"{upper} channels, mean z-score",
           ylabel=f"{lower} channels, mean z-score")
    labelled = table.loc[list(codes)]
    offsets = place_labels(ax, labelled[["x", "y"]].to_numpy(), table[["x", "y"]].to_numpy(), min_pt=label_pt)
    for (feature, row), off in zip(labelled.iterrows(), offsets):
        ax.annotate(codes[feature], (row["x"], row["y"]), xytext=off, textcoords="offset points", fontsize=fontsize,
                    weight="bold", color="0.1", ha="center", va="center", zorder=5,
                    arrowprops={"arrowstyle": "-", "color": "0.45", "lw": 0.35, "shrinkA": 2, "shrinkB": 1.5}
                    if np.linalg.norm(off) > label_pt else None)


def plot_crossplot_key(fig, x, y, w, table, codes, upper, lower, d_lim, fontsize=5, ncols=2):
    """Under a cross-plot: the d colourbar, the family markers and the labelled features with their d (mm layout),
    the families in `ncols` (1 or 2) columns."""
    cmap, norm = d_colors(d_lim)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=axes_mm(fig, x + w * 0.15, y, w * 0.7, 1.3),
                      orientation="horizontal")
    cb.set_label(f"Cohen's d, {lower} - {upper}", fontsize=fontsize + 0.5, labelpad=1)
    cb.ax.tick_params(labelsize=fontsize, length=1.5, pad=1)
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    columns = lm.split(x, w, [1] * ncols, space=2)
    for (cx, _), fams in zip(columns, (("LFP", "BPR"), ("AP", "Waveform")) if ncols == 2 else (tuple(FAMILY_MARKERS),)):
        cy = y + 9
        for fam in fams:
            rows = [f for f in codes if table.loc[f, "family"] == fam]
            ax = axes_mm(fig, cx, cy - 1.6, 2, 2)
            ax.scatter([0], [0], marker=FAMILY_MARKERS[fam], s=8, color="0.45", edgecolors="0.2", linewidths=0.3)
            ax.axis("off")
            text_mm(fig, cx + 2.5, cy, fam, fontsize=fontsize, weight="bold", va="center")
            text_mm(fig, cx, cy + 1.6, "\n".join(f"{codes[f]} {pretty(f)} {table.loc[f, 'd']:+.1f}" for f in rows),
                    fontsize=fontsize - 0.3, va="top", linespacing=1.3)
            cy += 3.2 + 2.35 * len(rows)


# ---------------------------------------------------------------------------------------------- probes
def plot_slices(fig, atlas, df, pids, regions, feature, x, y, w, h, gap, zoom, ml, traj_colors, fnorm, cmy):
    """Sagittal feature and PC1-3 slices side by side at `ml` (m), zoomed on `zoom`, regions outlined, trajectories.

    Returns the two axes.
    """
    axes = []
    for i, (img, kwargs, outline) in enumerate([
        (lm.slice_2d(atlas, lm.load_feature_volume(feature), ml, 0), {"cmap": "berlin", "norm": fnorm}, "white"),
        (lm.slice_2d(atlas, cmy, ml, 0), {}, "0.15"),
    ]):
        ax = axes_mm(fig, x + i * (w + gap), y, w, h)
        lm.show_slice(ax, atlas, img, 0, **kwargs)
        lm.overlay_region_boundary(ax, atlas, regions, ml, axis=0, color=outline)
        for pid, c in zip(pids, traj_colors):
            traj = df.loc[pid].sort_values("axial_um")[["y", "z"]].to_numpy() * 1e6
            ax.plot(traj[:, 0], traj[:, 1], color=c, lw=0.5, alpha=0.7)
        ax.set_xlim(*zoom[:2]), ax.set_ylim(*zoom[2:])
        ax.set_title(f"{feature_label(feature) if i == 0 else 'Ephys PC1-3'}, sagittal {ml * 1e3:.1f} mm", fontsize=6)
        axes.append(ax)
    # 1 mm scale bar under the PC1-3 slice (the slices are zoomed, both axes in um at equal scale)
    frac = 1000 / abs(zoom[1] - zoom[0])
    ax.plot([1 - frac, 1], [-0.06, -0.06], transform=ax.transAxes, color="0.1", lw=1.2, clip_on=False,
            solid_capstyle="butt")
    ax.text(1 - frac / 2, -0.09, "1 mm", transform=ax.transAxes, ha="center", va="top", fontsize=5)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(fnorm, "berlin"), cax=axes_mm(fig, x + w * 0.2, y + h + 2, w * 0.6, 1.3),
                      orientation="horizontal")
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    cb.ax.xaxis.set_major_formatter(tick_formatter(feature))
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
    key = plot_pc_key(fig, x + w + gap + w * 0.1, y + h + 0.8, 14, 6.5)
    return axes + [cb.ax, key]


def plot_pc_key(fig, x, y, w, h, fontsize=5):
    """Small triangle key of the PC1-3 inks (barycentric mix, as `landmarks.plot_pc_key`) at (x, y, w, h) mm."""
    ax = axes_mm(fig, x, y, w, h)
    vertices = np.array([[0.5, np.sqrt(3) / 2], [0, 0], [1, 0]])
    gx, gy = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, np.sqrt(3) / 2, 200))
    t = np.linalg.solve(np.c_[vertices[0] - vertices[2], vertices[1] - vertices[2]],
                        np.c_[gx.ravel(), gy.ravel()].T - vertices[2][:, None])
    bary = np.c_[t[0], t[1], 1 - t[0] - t[1]]
    key = np.c_[lm.mix_inks(np.clip(bary, 0, 1)), np.all(bary >= 0, axis=1)].reshape(200, 200, 4)
    ax.imshow(key, extent=[0, 1, 0, np.sqrt(3) / 2], origin="lower", interpolation="bilinear")
    ax.add_patch(matplotlib.patches.Polygon(vertices, fill=False, edgecolor="0.3", linewidth=0.4))
    for c, (tx, ty, ha) in enumerate([(0.62, 0.8, "left"), (-0.08, 0.02, "right"), (1.08, 0.02, "left")]):
        ax.text(tx, ty, f"PC{c + 1}", ha=ha, va="center", fontsize=fontsize)
    ax.set_xlim(-0.6, 1.6), ax.set_ylim(-0.05, 0.92), ax.set_aspect("equal"), ax.axis("off")
    return ax


def plot_channel_column(ax, depth, colors, ylim, max_half_um=30):
    """Channels as one column of coloured bars on a white background, one bar per depth (colours averaged).

    Each bar reaches half-way to the neighbouring depths, at most `max_half_um`, so the gaps a re-alignment opens up
    between channels stay white.
    """
    order = np.argsort(depth)
    depth, colors = depth[order], np.asarray(colors)[order, :3]
    levels, inverse = np.unique(depth, return_inverse=True)
    rgb = np.array([colors[inverse == i].mean(axis=0) for i in range(len(levels))])
    half = np.diff(levels) / 2
    below = np.minimum(np.r_[max_half_um, half], max_half_um)
    above = np.minimum(np.r_[half, max_half_um], max_half_um)
    ax.bar(np.zeros(len(levels)), below + above, bottom=levels - below, width=1, color=rgb, linewidth=0)
    ax.set(xlim=(-0.5, 0.5), ylim=ylim, xticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_probe_strips(fig, atlas, df, pids, depths, ylim, regions, feature, fnorm, pca, pc_lim, x, y, w, h,
                      ylabel, ticks, tick_labels, layout=STRIP_LAYOUT):
    """The probes in `pids` order, left to right, as feature, PC1-3 and anatomy strips on a shared depth axis.

    `depths` maps each pid to the depth (um) of its channels, sorted by `axial_um`; the region spans along each probe
    are outlined on its anatomy. `layout` "blocks": three titled blocks (feature, PC1-3, anatomy) of all the probes;
    "interleaved": one group per probe, feature | PC1-3 | anatomy.

    Returns
    -------
    axes : list of matplotlib.axes.Axes
    slots : dict
        {"feature" | "pcs" | "anatomy": [(x, w) mm of each probe]}.
    """
    kinds = ("feature", "pcs", "anatomy")
    if layout == "blocks":
        blocks = lm.split(x, w, [1, 1, 0.7], space=3)
        slots = {k: lm.split(bx, bw, [1] * len(pids), space=0.4) for k, (bx, bw) in zip(kinds, blocks)}
        for (bx, bw), title in zip(blocks, (feature_label(feature), "Ephys PC1-3", "Anatomy")):
            text_mm(fig, bx + bw / 2, y - 3.5, title, fontsize=6, weight="bold", ha="center", va="bottom")
    else:
        groups = [lm.split(gx, gw, [2, 2, 1.4], space=0.15) for gx, gw in lm.split(x, w, [1] * len(pids), space=0.6)]
        slots = {k: [g[j] for g in groups] for j, k in enumerate(kinds)}
    axes = []
    for j, kind in enumerate(kinds):
        for i, (pid, (cx, cw)) in enumerate(zip(pids, slots[kind])):
            d = df.loc[pid].sort_values("axial_um")
            depth = depths[pid]
            ax = axes_mm(fig, cx, y, cw, h)
            if kind == "anatomy":
                spans = [(depth[m].min(), depth[m].max()) for r in regions
                         if (m := lm.region_channel_mask(atlas, d, r).to_numpy()).any()]
                lm.plot_anatomy_column(ax, d["atlas_id"].to_numpy(), depth, atlas.regions, ylim, spans, k=1)
            else:
                colors = matplotlib.colormaps["berlin"](fnorm(d[feature].to_numpy())) if kind == "feature" else \
                    channel_inks(d, pca, pc_lim)
                plot_channel_column(ax, depth, colors, ylim)
            ax.set_ylim(ylim)
            if i == j == 0:
                ax.set_yticks(ticks, tick_labels)
                ax.set_ylim(ylim)
                ax.set_ylabel(ylabel, fontsize=6)
                ax.spines["left"].set_visible(True)
            else:
                ax.set_yticks([])
                ax.tick_params(left=False)
            axes.append(ax)
    return axes, slots


def feature_norm(vol, values):
    """One colour norm for slice and probes, spanning the 5-95 percentiles of both."""
    lo, hi = np.nanpercentile(vol, [5, 95]), np.nanpercentile(values, [5, 95])
    return matplotlib.colors.Normalize(min(lo[0], hi[0]), max(lo[1], hi[1]))


# ---------------------------------------------------------------------------------------------- targeting
def distance_to_region(atlas, df, region):
    """Distance (um) of every channel of `df` to the nearest atlas voxel of `region`."""
    res_um = abs(atlas.bc.dxyz[0]) * 1e6
    dist = scipy.ndimage.distance_transform_edt(~lm.region_mask(atlas, region), sampling=res_um)  # (AP, ML, DV)
    i = [atlas.bc.y2i(df["y"].to_numpy()), atlas.bc.x2i(df["x"].to_numpy()), atlas.bc.z2i(df["z"].to_numpy())]
    return pd.Series(dist[tuple(i)], index=df.index)


def interface_channels(atlas, df, regions, near_um=NEAR_UM):
    """Channels of each region within `near_um` of the other -> ({region: boolean mask}, {region: distance (um)})."""
    a, b = regions
    masks, dists = {}, {}
    for region, other in ((a, b), (b, a)):
        dists[region] = distance_to_region(atlas, df, other)
        masks[region] = lm.region_channel_mask(atlas, df, region) & (dists[region] <= near_um)
    return masks, dists


def select_targeting_probes(df, masks, dists, n_probes=N_TARGET, min_channels=MIN_CHANNELS):
    """Probes with >= `min_channels` interface channels, the `n_probes` nearest to the other region.

    Returns
    -------
    pandas.DataFrame
        Indexed by pid: ap_um, ml_um (mean of the interface channels), distance_um, and the interface channel count of
        each region (n_<region>); not sorted.
    """
    regions = list(masks)
    near = masks[regions[0]] | masks[regions[1]]
    dist = pd.concat([dists[r][masks[r]] for r in regions]).groupby(level="pid").min()
    counts = near.groupby(level="pid").sum()
    pids = dist[counts.reindex(dist.index) >= min_channels].sort_values().index[:n_probes]
    ch = df.loc[near]
    return pd.DataFrame({
        "ap_um": ch["y"].groupby(level="pid").mean().loc[pids] * 1e6,
        "ml_um": ch["x"].groupby(level="pid").mean().loc[pids] * 1e6,
        "distance_um": dist.loc[pids],
        **{f"n_{r}": masks[r].groupby(level="pid").sum().reindex(pids, fill_value=0) for r in regions},
    })


def plot_ap_profile(ax, df, masks, pids, feature, xlim, colors, bin_um=AP_BIN_UM, min_channels=20):
    """Feature vs AP of the interface channels: median +- quartiles per region in AP bins, one dot per probe."""
    scale = lm.DISPLAY_SCALE.get(feature, 1)
    for region, color in colors.items():
        ch = df.loc[masks[region], ["y", feature]]
        ap = ch["y"].to_numpy() * 1e6
        bins = np.arange(np.floor(ap.min() / bin_um), np.ceil(ap.max() / bin_um) + 1) * bin_um
        g = ch[feature].groupby(np.digitize(ap, bins))
        q = g.quantile([0.25, 0.5, 0.75]).unstack()[g.size() >= min_channels] * scale
        x = (bins[q.index - 1] + bin_um / 2) / 1e3
        ax.fill_between(x, q[0.25], q[0.75], color=color, alpha=0.2, lw=0)
        ax.plot(x, q[0.5], color=color, lw=1, label=region)
        per_probe = ch.loc[ch.index.get_level_values("pid").isin(pids)].groupby(level="pid").median()
        ax.scatter(per_probe["y"] * 1e3, per_probe[feature] * scale, s=6, color=color, edgecolor="white", lw=0.3,
                   zorder=3)
    ax.set_xlim(*xlim)
    ax.set(xlabel="AP (mm)", ylabel=feature_label(feature))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.legend(frameon=False, loc="best", handlelength=1.2, fontsize=6)


# ---------------------------------------------------------------------------------------------- re-alignment
def crossing_probes(atlas, df, regions, min_channels=MIN_REGION_CHANNELS, required=REQUIRED_AREAS):
    """Probes with >= `min_channels` (released) channels in each of `regions` and, if the upper region has an entry in
    `required`, in at least one of those areas.

    Returns
    -------
    list of str
    """
    pid_level = df.index.get_level_values("pid")
    counts = [pd.Series(lm.region_channel_mask(atlas, df, r).to_numpy(), index=pid_level).groupby(level=0).sum() for r in regions]
    ok = (counts[0] >= min_channels) & (counts[1] >= min_channels)
    if regions[0] in required:
        mask = np.any([lm.region_channel_mask(atlas, df, a) for a in required[regions[0]]], axis=0)
        ok &= pd.Series(mask, index=pid_level).groupby(level=0).sum() >= min_channels
    return sorted(ok.index[ok])


def realign_probes(atlas, df, pids, max_shift_um=MAX_SHIFT_UM):
    """Copy of `df` with `pids` re-aligned along their histology track (`landmarks.realign_channels`).

    A re-alignment that moves the probe by more than `max_shift_um` (median distance between the re-aligned and the
    released position of its channels) is not used: that probe keeps its released coordinates. The re-aligned probes
    lose the channels the alignment leaves unplaced, and their channels are re-labelled in `atlas`.

    Returns
    -------
    df_out : pandas.DataFrame
    shifts : pandas.DataFrame
        Indexed by pid: shift_um (median channel shift of the re-alignment) and realigned (whether it is used).
    """
    xyz = ["x", "y", "z"]
    new = lm.realign_channels(sorted(set(pids)))
    new = new.loc[new.index.intersection(df.index)]
    dist = np.linalg.norm(new[xyz].to_numpy() - df.loc[new.index, xyz].to_numpy(), axis=1) * 1e6
    shift = pd.Series(dist, index=new.index).groupby(level="pid").median()
    shifts = pd.DataFrame({"shift_um": shift, "realigned": shift <= max_shift_um})
    used = shifts.index[shifts["realigned"]]
    pid_level = df.index.get_level_values("pid")
    new = new[new.index.get_level_values("pid").isin(used)]
    out = df[~pid_level.isin(used) | df.index.isin(new.index)].copy()
    atlas_id = atlas.get_labels(new[xyz].to_numpy(), mapping="Allen")
    out.loc[new.index, xyz] = new[xyz].to_numpy()
    out.loc[new.index, "atlas_id"] = atlas_id
    out.loc[new.index, "acronym"] = atlas.regions.id2acronym(atlas_id)
    print(f"re-aligned {len(used)} / {len(shifts)} probes (median shift <= {max_shift_um} um), "
          f"shifts {np.round(shifts['shift_um'].to_numpy())}")
    return out, shifts


def boundary_depths(atlas, df, df_released, pids, regions):
    """Depth (um) of the channels of each probe from the `regions` boundary, channels sorted by `axial_um`.

    The boundary comes from `df`; a probe that no longer crosses both regions there is anchored on its boundary in
    `df_released`.
    """
    out = {}
    for pid in pids:
        d = df.loc[pid].sort_values("axial_um")
        try:
            boundary = lm.region_boundary_depth(atlas, d, *regions)
        except ValueError:
            boundary = lm.region_boundary_depth(atlas, df_released.loc[pid], *regions)
        out[pid] = d["axial_um"].to_numpy() - boundary
    return out


def plot_depth_profile(ax, df, depths, feature, ylim, step_um=20, min_probes=5):
    """Median (+- quartiles) of `feature` across probes vs depth from the boundary, on the strips' depth axis.

    Each probe's channels are averaged per depth and interpolated on a `step_um` grid; depths covered by fewer than
    `min_probes` probes are left out.
    """
    grid = np.arange(ylim[0], ylim[1] + step_um, step_um)
    profiles = []
    for pid, depth in depths.items():
        per_depth = pd.Series(df.loc[pid].sort_values("axial_um")[feature].to_numpy(), index=depth).groupby(level=0).mean()
        profiles.append(np.interp(grid, per_depth.index, per_depth.to_numpy(), left=np.nan, right=np.nan))
    profiles = np.array(profiles)
    q = np.nanpercentile(profiles, [25, 50, 75], axis=0)
    q[:, np.sum(np.isfinite(profiles), axis=0) < min_probes] = np.nan
    ax.fill_betweenx(grid, q[0], q[2], color="0.6", alpha=0.45, lw=0)
    ax.plot(q[1], grid, color="0.1", lw=0.8)
    ax.axhline(0, color="0.1", ls=(0, (1, 1.5)), lw=0.6)
    ax.set_ylim(ylim)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
    ax.tick_params(axis="x", labelsize=5, length=1.5, pad=1)
    ax.set_title(f"All {len(depths)} probes\nmedian, IQR", fontsize=5.5)
    ax.set_xlabel(feature_label(feature), fontsize=5.5, labelpad=1)


# ---------------------------------------------------------------------------------------------- figures
def figure_interfaces(atlas, df, pca, interfaces=INTERFACES, n_probes=N_PROBES):
    """Two region-pair landmarks, one block each: slices and probes aligned on the boundary, then the cross-plot.

    Parameters
    ----------
    atlas : ephysatlas.anatomy.ClassifierAtlas
    df : pandas.DataFrame
        Channel features and released coordinates (`landmarks.load_channel_dataframe`).
    pca : dict
        Whitened PCs of the volume (`ephysatlas.edges.load_whitened_pcs`).
    interfaces : list of (list of str, str)
        ([upper, lower], feature) per block.
    n_probes : int

    Returns
    -------
    matplotlib.figure.Figure
    """
    block_h = 96
    fig = new_figure(6 + block_h * len(interfaces))
    features = [str(f) for f in pca["feature_names"]]
    mu, sd = df[features].mean(), df[features].std()
    cmy, pc_lim = pc_inks(pca)
    tables = [crossplot_table(atlas, df, *regions, features, mu, sd) for regions, _ in interfaces]
    d_lim = max(0.5, np.ceil(max(t["d"].abs().max() for t in tables) * 2) / 2)  # one colour scale for the figure
    xy_lim = max(crossplot_lim(t) for t in tables)  # same axes for every cross-plot, so the contrasts compare
    extent = lm.plane_extent(atlas, 0)
    x0, slice_w, slice_h, gap = 16, 36, 26, 5  # x0: room on the left for the depth axis and the panel labels
    strip_y, strip_h = 45, block_h - 57  # from the top of the block
    strips_w = 2 * slice_w + gap - 15  # the depth profile takes the rest of the width of the slices
    for b, ((regions, feature), table) in enumerate(zip(interfaces, tables)):
        y0 = 6 + b * block_h
        ap, ml, dv = lm.region_centroid(atlas, df, regions[0])
        crossing = crossing_probes(atlas, df, regions)
        pids = lm.select_probes(atlas, df.loc[crossing], regions, ap, ml, dv, n_probes, sort_by="ap")  # post. -> ant.
        fnorm = feature_norm(lm.load_feature_volume(feature), df[feature])
        df_draw, shifts = realign_probes(atlas, df, crossing)
        sel = df.loc[pids]  # slice position from the released coordinates
        in_regions = sel.loc[lm.region_channel_mask(atlas, sel, regions)]
        inside = in_regions[["y", "z"]].to_numpy() * 1e6
        # the slice through the probes, not the region centroid; probes of both hemispheres pooled on the majority side
        ml = np.sign(np.median(in_regions["x"])) * np.median(np.abs(in_regions["x"]))
        zoom = zoom_box(inside, ZOOM_MARGIN_UM, slice_w / slice_h, extent)
        slices = plot_slices(fig, atlas, df_draw, pids, regions, feature, x0, y0 + 4, slice_w, slice_h, gap, zoom, ml,
                             ["white"] * len(pids), fnorm, cmy)
        depths = boundary_depths(atlas, df_draw, df, pids, regions)
        ylim = (min(v.min() for v in depths.values()) - 60, max(v.max() for v in depths.values()) + 60)
        ticks = np.arange(-4000, 4001, 1000)
        strips, _ = plot_probe_strips(fig, atlas, df_draw, pids, depths, ylim, regions, feature, fnorm, pca, pc_lim,
                                      x0, y0 + strip_y, strips_w, strip_h, f"Depth from {'/'.join(regions)} "
                                      "boundary (um)", ticks, [f"{t}" for t in ticks])
        for ax in strips:
            ax.axhline(0, color="0.1", ls=(0, (1, 1.5)), lw=0.6)
        # depth profile of every probe crossing both regions, on the strips' depth axis
        ax = axes_mm(fig, x0 + strips_w + 3, y0 + strip_y, 2 * slice_w + gap - strips_w - 3, strip_h)
        plot_depth_profile(ax, df_draw, boundary_depths(atlas, df_draw, df, crossing, regions), feature, ylim)
        ax.xaxis.set_major_formatter(tick_formatter(feature))
        strips.append(ax)
        n_used = shifts.loc[pids, "realigned"].sum()
        text_mm(fig, x0 + strips_w / 2, y0 + strip_y + strip_h + 1.5, f"{len(pids)} probes ({n_used} re-aligned), "
                "posterior  →  anterior"
                + ("" if STRIP_LAYOUT == "blocks" else f": {feature_label(feature)} | PC1-3 | anatomy"), fontsize=5.5,
                ha="center", va="top")
        panel_label(slices + strips, "abcdef"[2 * b])
        codes = label_codes(table)
        ax = axes_mm(fig, 110, y0 + 4, 42, 42)
        plot_feature_crossplot(ax, table, *regions, d_lim, codes, lim=xy_lim)
        ax.set_title(f"{'/'.join(regions)}: {int(table['x_n'].iloc[0]):,} / {int(table['y_n'].iloc[0]):,} channels\n"
                     f"each feature z-scored over all {len(df):,} atlas channels", fontsize=6)
        plot_crossplot_key(fig, 100, y0 + 56, 78, table, codes, *regions, d_lim)
        panel_label(ax, "abcdef"[2 * b + 1])
    place_panel_labels(fig)
    return fig


def figure_targeting(atlas, df, pca, targeting=TARGETING, near_um=NEAR_UM):
    """Two regions adjacent along AP, crossed between probes: slices, AP profile, probes in AP order, cross-plot.

    DROPPED from the paper (2026-12-08), kept to come back to it: written only with ``--targeting``.

    Parameters
    ----------
    atlas : ephysatlas.anatomy.ClassifierAtlas
    df : pandas.DataFrame
        Channel features and released coordinates (`landmarks.load_channel_dataframe`).
    pca : dict
        Whitened PCs of the volume (`ephysatlas.edges.load_whitened_pcs`).
    targeting : (list of str, str)
        ([region a, region b], feature); Cohen's d is b - a.
    near_um : float

    Returns
    -------
    matplotlib.figure.Figure
    """
    regions, feature = targeting
    fig = new_figure(172)
    features = [str(f) for f in pca["feature_names"]]
    mu, sd = df[features].mean(), df[features].std()
    cmy, pc_lim = pc_inks(pca)
    masks, dists = interface_channels(atlas, df, regions, near_um)
    probes = select_targeting_probes(df, masks, dists)
    extent = lm.plane_extent(atlas, 0)
    probes = probes.sort_values("ap_um", ascending=bool(extent[0] < extent[1]))  # left to right as on the slices
    pids = probes.index.tolist()
    df_draw, shifts = realign_probes(atlas, df, pids)  # selection, AP profile and cross-plot: released coordinates
    ramp = matplotlib.colormaps["plasma"](np.linspace(0.05, 0.9, len(pids)))
    near = masks[regions[0]] | masks[regions[1]]
    fnorm = feature_norm(lm.load_feature_volume(feature), df.loc[near, feature])

    # a: slices at the median |ML| of the probes, on the side of most of them (both hemispheres are sampled)
    ml = np.sign(np.median(probes["ml_um"])) * np.median(np.abs(probes["ml_um"])) / 1e6
    slice_w, slice_h = 48, 34
    in_probes = near & df.index.get_level_values("pid").isin(pids)
    zoom = zoom_box(df.loc[in_probes, ["y", "z"]].to_numpy() * 1e6, ZOOM_MARGIN_UM, slice_w / slice_h, extent)
    slices = plot_slices(fig, atlas, df_draw, pids, regions, feature, 12, 12, slice_w, slice_h, 5, zoom, ml, ramp, fnorm,
                         cmy)
    panel_label(slices, "a")

    # b: AP profile, AP axis as on the slices
    colors = dict(zip(regions, ("#c2185b", "#1565c0")))
    ax = axes_mm(fig, 130, 12, 46, 34)
    plot_ap_profile(ax, df, masks, pids, feature, np.array(zoom[:2]) / 1e3, colors)
    ax.set_title(f"Channels within {near_um / 1e3:g} mm\nof the other region", fontsize=6)
    panel_label(ax, "b")

    # c: probes in the AP order of the slices, on the atlas DV axis
    depths = {pid: df_draw.loc[pid].sort_values("axial_um")["z"].to_numpy() * 1e6 for pid in pids}
    ylim = (min(v.min() for v in depths.values()) - 60, max(v.max() for v in depths.values()) + 60)
    ticks = np.arange(np.ceil(ylim[0] / 1000), ylim[1] / 1000 + 0.01) * 1000
    x0, y0, w = 12, 66, 110
    strips, slots = plot_probe_strips(fig, atlas, df_draw, pids, depths, ylim, regions, feature, fnorm, pca, pc_lim, x0,
                                      y0, w, 84, "DV (mm)", ticks, [f"{t / 1000:g}" for t in ticks])
    # AP-order colour above each probe: per block, or over each feature | PC1-3 | anatomy group
    groups = list(slots.values()) if STRIP_LAYOUT == "blocks" else \
        [[(f[0], a[0] + a[1] - f[0]) for f, a in zip(slots["feature"], slots["anatomy"])]]
    for group in groups:
        for (gx, gw), c in zip(group, ramp):
            rect_mm(fig, gx, y0 - 2, gw, 1.1, color=c)
    text_mm(fig, x0 + w / 2, y0 + 85.5, f"{len(pids)} probes ({shifts['realigned'].sum()} re-aligned), anterior  →  "
            "posterior (colour as the trajectories in a)"
            + ("" if STRIP_LAYOUT == "blocks" else f": {feature_label(feature)} | PC1-3 | anatomy"), fontsize=5.5,
            ha="center", va="top")
    panel_label(strips, "c")

    # d: cross-plot on the interface channels
    table = crossplot_table(atlas, df.loc[near], *regions, features, mu, sd)
    d_lim = max(0.5, np.ceil(table["d"].abs().max() * 2) / 2)
    codes = label_codes(table)
    ax = axes_mm(fig, 136, 66, 40, 40)
    plot_feature_crossplot(ax, table, *regions, d_lim, codes)
    ax.set_title(f"{int(table['x_n'].iloc[0]):,} / {int(table['y_n'].iloc[0]):,} channels\nnear the interface",
                 fontsize=6)
    plot_crossplot_key(fig, 130, 116, 48, table, codes, *regions, d_lim, ncols=1)
    panel_label(ax, "d")
    place_panel_labels(fig)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targeting", action="store_true", help="also write the dropped targeting figure")
    args = parser.parse_args()
    lm.download_data()
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    df = lm.load_channel_dataframe()
    pca = ephysatlas.edges.load_whitened_pcs(lm.VOLUME_FILE, atlas)
    lm.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures = [("interfaces", figure_interfaces)] + ([("targeting", figure_targeting)] if args.targeting else [])
    for name, make in figures:
        fig = make(atlas, df, pca)
        for ext in ("pdf", "png"):
            fig.savefig(lm.FIGURES_DIR.joinpath(f"{Path(__file__).stem}_{name}.{ext}"), dpi=300)
        plt.close(fig)
        print(f"{Path(__file__).stem}_{name} written to {lm.FIGURES_DIR}")
