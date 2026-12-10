"""Adjacent regions sampled by different probes: inferior colliculus (IC) / cerebellum (CB), shown as targeting.

Most probes go through IC or the anterior cerebellum, few through both, so the interface is crossed across probes
(along AP) rather than along one probe. No re-alignment: every probe is drawn at its released atlas coordinates.

selection   probes with >= MIN_CHANNELS channels in IC or CB within NEAR_UM of the other region (distance transform of
            the atlas labels), the N_PROBES nearest to the interface, ordered by the AP of those channels.
cross-plot  `landmarks_crossplot.plot_crossplot` on the channels of each region within NEAR_UM of the other one (all
            probes), z-scored against all channels; Cohen's d CB - IC.
figures     for the N_PLOT_PER_FAMILY largest |d| of each family: sagittal feature and PC1-3 slices (zoomed, the
            trajectories numbered in AP order), the AP profile of the feature (channels near the interface, median
            +- quartiles per region in AP bins, one dot per probe and region), and the probe strips in AP order on
            the atlas DV axis: histology | feature | PC1-3.
Exploratory: writes `IC-CB_stats.csv`, `IC-CB_crossplot.{png,pdf}`, `IC-CB_{feature}.png`, `probes.csv` and
`manifest.json` under ~/Documents/figures/{DATE}_landmark_targeting_IC-CB.
"""
# %%
import json
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.edges
import ibl_style.style
import matplotlib.cm
import matplotlib.colors
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import _parent  # noqa: F401  (puts scripts/figures on sys.path)
import landmarks as lm
import landmarks_candidates_compare as lcc
import landmarks_crossplot as lx
from landmarks_supplementary import (
    crossplot_table,
    interface_channels,
    pretty,
    select_targeting_probes,
)

DATE = "2026-12-08"
REGIONS = ("IC", "CB")  # (a, b): Cohen's d is b - a
OUT_DIR = Path.home().joinpath("Documents", "figures", f"{DATE}_landmark_targeting_{'-'.join(REGIONS)}")
NEAR_UM = 1000  # channels within this distance of the other region count as the interface
MIN_CHANNELS = 10
N_PROBES = 24
AP_BIN_UM = 150
FIG_W, FIG_H = 260, 196  # mm
REGION_COLORS = {REGIONS[0]: "#c2185b", REGIONS[1]: "#1565c0"}








def ap_profile(ax, df, masks, probes, feature, xlim):
    """Feature vs AP of the interface channels: median +- quartiles per region in AP bins, one dot per probe."""
    scale = lm.DISPLAY_SCALE.get(feature, 1)
    for region, color in REGION_COLORS.items():
        ch = df.loc[masks[region], ["y", feature]]
        ap = ch["y"].to_numpy() * 1e6
        bins = np.arange(np.floor(ap.min() / AP_BIN_UM), np.ceil(ap.max() / AP_BIN_UM) + 1) * AP_BIN_UM
        g = ch[feature].groupby(np.digitize(ap, bins))
        ok = g.size() >= 20
        q = g.quantile([0.25, 0.5, 0.75]).unstack()[ok] * scale
        x = (bins[q.index - 1] + AP_BIN_UM / 2) / 1e3
        ax.fill_between(x, q[0.25], q[0.75], color=color, alpha=0.2, lw=0)
        ax.plot(x, q[0.5], color=color, lw=1.2, label=f"{region} channels near {'/'.join(REGIONS)}")
        per_probe = ch.loc[ch.index.get_level_values("pid").isin(probes.index)].groupby(level="pid").median()
        ax.scatter(per_probe["y"] * 1e3, per_probe[feature] * scale, s=10, color=color, edgecolor="white", lw=0.4,
                   zorder=3)
    ax.set_xlim(*xlim)
    ax.set(xlabel="AP (mm)", ylabel=lm.short_feature(feature))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.legend(fontsize=5, frameon=False, loc="best")
    ax.set_title("AP profile: median, quartiles;\ndots: one per probe and region", fontsize=6.5)


def plot_targeting(atlas, df, pca, cmy, pc_lim, masks, probes, feature, title):
    """Slices with the numbered trajectories, AP profile, probe strips in AP order on the atlas DV axis."""
    lm.FIG_W, lm.FIG_H = FIG_W, FIG_H
    fig = plt.figure(figsize=(FIG_W * lm.MM, FIG_H * lm.MM))
    fig.text(16 / FIG_W, 1 - 3 / FIG_H, title, fontsize=9, weight="bold", va="top")
    pids = probes.index.tolist()
    ramp = matplotlib.colormaps["plasma"](np.linspace(0.05, 0.9, len(pids)))  # AP order, slices and strips
    # both hemispheres are sampled: the slice at the median |ML|, on the side of most probes
    ml = np.sign(np.median(probes["ml_um"])) * np.median(np.abs(probes["ml_um"])) / 1e6
    extent = lm.plane_extent(atlas, 0)
    slice_w, slice_h = 72, 52
    near = masks[REGIONS[0]] | masks[REGIONS[1]]
    zoom = lcc.zoom_box(df.loc[near & df.index.get_level_values("pid").isin(pids), ["y", "z"]].to_numpy() * 1e6,
                        400, slice_w / slice_h, extent)
    vol = lm.load_feature_volume(feature)
    lo, hi = np.nanpercentile(vol, [5, 95]), np.nanpercentile(df.loc[near, feature], [5, 95])
    fnorm, fcmap = matplotlib.colors.Normalize(min(lo[0], hi[0]), max(lo[1], hi[1])), matplotlib.colormaps["berlin"]
    scale = lm.DISPLAY_SCALE.get(feature, 1)
    for i, (img, kwargs, color, name) in enumerate([
        (lm.slice_2d(atlas, vol, ml, 0), {"cmap": fcmap, "norm": fnorm}, "white", lm.short_feature(feature)),
        (lm.slice_2d(atlas, cmy, ml, 0), {}, "0.1", "Ephys PC1-3"),
    ]):
        ax = lm.axes_mm(fig, 16 + i * (slice_w + 6), 16, slice_w, slice_h)
        lm.show_slice(ax, atlas, img, 0, **kwargs)
        for region, rc in REGION_COLORS.items():
            lm.overlay_region_boundary(ax, atlas, region, ml, axis=0, color=rc if i else color)
        for pid, c in zip(pids, ramp):
            traj = df.loc[pid].sort_values("axial_um")[["y", "z"]].to_numpy() * 1e6
            ax.plot(traj[:, 0], traj[:, 1], color=c, lw=0.7, alpha=0.8)
        ax.set_xlim(*zoom[:2]), ax.set_ylim(*zoom[2:])
        ax.set_title(f"{name}, sagittal {ml * 1e3:.1f} mm (outlines: {', '.join(REGIONS)})", fontsize=6.5)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(fnorm, fcmap), orientation="horizontal",
                      cax=lm.axes_mm(fig, 16 + slice_w * 0.2, 16 + slice_h + 3, slice_w * 0.6, 1.5))
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * scale:g}"))
    ap_profile(lm.axes_mm(fig, 186, 16, 66, slice_h), df, masks, probes, feature, np.array(zoom[:2]) / 1e3)

    # strips, in the AP order of the slices (left to right), on the atlas DV axis
    z_all = np.concatenate([df.loc[p, "z"].to_numpy() for p in pids]) * 1e6
    ylim = (z_all.min() - 50, z_all.max() + 50)
    row_y, row_h = 96, 76
    blocks = lm.split(16, FIG_W - 20, [1, 1, 1], space=6)
    colors = [None, lambda d: fcmap(fnorm(d[feature].to_numpy())),
              lambda d: lcc.pc_colors(pca["project"](d[pca["feature_names"]].to_numpy()), *pc_lim)]
    for b, ((bx, bw), block_title) in enumerate(zip(blocks, ["Histology", lm.short_feature(feature), "Ephys PC1-3"])):
        fig.text((bx + bw / 2) / FIG_W, 1 - (row_y - 6) / FIG_H, block_title, fontsize=7, weight="bold", ha="center")
        for rank, ((cx, cw), pid) in enumerate(zip(lm.split(bx, bw, [1] * len(pids), space=0.5), pids), 1):
            d = df.loc[pid].sort_values("axial_um")
            z = d["z"].to_numpy() * 1e6
            ax = lm.axes_mm(fig, cx, row_y, cw, row_h)
            if b == 0:
                lm.plot_anatomy_column(ax, d["atlas_id"].to_numpy(), z, atlas.regions, ylim, k=1)
            else:
                lm.plot_probe_column(ax, np.c_[d["lateral_um"], z], colors[b](d), k=1)
                for spine in ax.spines.values():
                    spine.set_visible(False)
            for region, rc in REGION_COLORS.items():  # region extent along the probe, as a bar on its left
                zr = z[lm.region_channel_mask(atlas, d, region).to_numpy()]
                if len(zr) and b == 0:
                    ax.plot([0.04, 0.04], [zr.min(), zr.max()], color=rc, lw=1.6, solid_capstyle="butt")
            ax.set_ylim(ylim)
            if b == rank - 1 == 0:
                ticks = np.arange(np.ceil(ylim[0] / 1000), ylim[1] / 1000 + 0.01) * 1000
                ax.set_yticks(ticks, [f"{t / 1000:g}" for t in ticks])
                ax.set_ylabel("DV (mm, atlas)", fontsize=6)
                ax.spines["left"].set_visible(True)
            else:
                ax.set_yticks([])
            fig.text((cx + cw / 2) / FIG_W, 1 - (row_y - 0.5) / FIG_H, str(rank), fontsize=4.5, ha="center",
                     va="bottom", color="0.3")
            fig.patches.append(matplotlib.patches.Rectangle(((cx + 0.15 * cw) / FIG_W, 1 - (row_y - 3.2) / FIG_H),
                               0.7 * cw / FIG_W, 1.2 / FIG_H, color=ramp[rank - 1], transform=fig.transFigure))
            if b == 0:
                fig.text((cx + cw / 2) / FIG_W, 1 - (row_y + row_h + 1.5) / FIG_H,
                         f"{probes.loc[pid, 'ap_um'] / 1e3:.2f}", fontsize=4.2, ha="center", va="top",
                         rotation=90, color="0.2")
    fig.text(blocks[0][0] / FIG_W, 1 - (row_y + row_h + 9) / FIG_H,
             f"Probes in AP order, as on the slices (trajectory colour); under each: AP (mm) of its\nchannels near the interface. "
             f"Bars: {REGIONS[0]} (pink) and {REGIONS[1]} (blue) along the probe.", fontsize=5, color="0.3", va="top")
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(fnorm, fcmap), orientation="horizontal",
                      cax=lm.axes_mm(fig, blocks[1][0] + blocks[1][1] * 0.1, row_y + row_h + 8, blocks[1][1] * 0.8, 1.5),
                      label=lm.short_feature(feature))
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * scale:g}"))
    return fig


if __name__ == "__main__":
    lm.download_data()
    ibl_style.style.figure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    df = lm.load_channel_dataframe()
    pca = ephysatlas.edges.load_whitened_pcs(lm.VOLUME_FILE, atlas)
    features = [str(f) for f in pca["feature_names"]]
    mu, sd = df[features].mean(), df[features].std()

    masks, dists = interface_channels(atlas, df, REGIONS, NEAR_UM)
    probes = select_targeting_probes(df, masks, dists, N_PROBES, MIN_CHANNELS)
    extent = lm.plane_extent(atlas, 0)
    probes = probes.sort_values("ap_um", ascending=bool(extent[0] < extent[1]))  # left to right on the slices
    probes.to_csv(OUT_DIR.joinpath("probes.csv"))
    print(probes.round(0).to_string())

    # cross-plot on the interface channels
    a, b = REGIONS
    name = f"{a}-{b}"
    near = df.loc[masks[a] | masks[b]]
    table = crossplot_table(atlas, near, a, b, features, mu, sd)
    table.to_csv(OUT_DIR.joinpath(f"{name}_stats.csv"))
    fig = lx.plot_crossplot(table, a, b, f"{a} vs {b}, channels within {NEAR_UM} um of the other region: "
                            f"{int(table['x_n'].iloc[0])} / {int(table['y_n'].iloc[0])} channels")
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR.joinpath(f"{name}_crossplot.{ext}"), dpi=300)
    plt.close(fig)
    feats = list(table.groupby("family", sort=False).head(lx.N_PLOT_PER_FAMILY).index)
    print(table.loc[feats, ["d", "family"]].round(2).to_string())

    # targeting figures
    lm.LABELS["feature_rename"].update({f: pretty(f) for f in features if f not in lm.LABELS["feature_rename"]})
    pc_lim = np.nanpercentile(pca["pcs"][pca["valid"]][:, :3], [2, 98], axis=0)
    cmy = lm.mix_inks(np.nan_to_num(np.clip((pca["pcs"][..., :3] - pc_lim[0]) / (pc_lim[1] - pc_lim[0]), 0, 1)))
    cmy[~pca["valid"]] = 1
    manifest = []
    for feature in feats:
        title = f"{a} / {b} targeting · {lm.short_feature(feature)} · released coordinates, d = {table.loc[feature, 'd']:+.2f}"
        fig = plot_targeting(atlas, df, pca, cmy, pc_lim, masks, probes, feature, title)
        fig.savefig(OUT_DIR.joinpath(f"{name}_{feature}.png"), dpi=lcc.DPI)
        plt.close(fig)
        manifest.append({"name": f"{name}_{feature}", "interface": name, "feature": feature,
                         "label": lm.short_feature(feature), "family": table.loc[feature, "family"],
                         "d": round(float(table.loc[feature, "d"]), 2), "image": f"{name}_{feature}.png",
                         "crossplot": f"{name}_crossplot.png"})
        print(feature, "done")
    OUT_DIR.joinpath("manifest.json").write_text(json.dumps(manifest, indent=1))
