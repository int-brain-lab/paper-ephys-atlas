"""Region-pair landmarks: feature cross-plots of the channels and the full compare figures, for several interfaces.

cross-plot  one marker per feature of the encoding volume: mean of region A (x) vs region B (y), z-scored against all
            channels. Filled markers: channels labeled in the region (all probes), whiskers +-1 SEM across probes (the
            mean of each probe as the unit). Marker shape: feature family (LFP, BPR, AP, Waveform); colour: Cohen's d
            between the channels of B and A (pooled SD), colourbar on the side, symmetric around 0; the N_PER_FAMILY
            largest |d| of each family are labelled on the plot (L1, B1, A1, W1...) and listed on the right. The means
            of the volume voxels of each region (same z-scoring) are in the stats only.
stats       per feature: the cross-plot values, and the fraction of probes crossing A -> B whose striatal / lower
            plateau (300-1000 um below the boundary) is lower than the upper one (`landmarks_mo_cp.plateau_stats`).
figures     `landmarks_candidates_compare.plot_compare` (released and auto-aligned) for the N_PLOT_PER_FAMILY largest
            |d| of each family, with the median depth profile (+- quartiles) of the probes crossing the boundary.
Feature families, display names and the cross-plot statistics come from `landmarks_supplementary`.
Exploratory: writes `{interface}_crossplot.png` / `.pdf`, `{interface}_stats.csv`, the compare figures and
`manifest.json` under ~/Documents/figures/{DATE}_landmark_interfaces.
"""
# %%
import json
import sys
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.edges
import ibl_style.style
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _parent  # noqa: F401  (puts scripts/figures on sys.path)
import landmarks as lm
import landmarks_candidates_compare as lcc
import landmarks_mo_cp as mc
from landmarks_supplementary import (
    FAMILY_MARKERS,
    crossplot_lim,
    crossplot_table,
    place_labels,
    pretty,
)

DATE = "2026-12-08"
OUT_DIR = Path.home().joinpath("Documents", "figures", f"{DATE}_landmark_interfaces")
INTERFACES = [("MO", "CP"), ("SUB", "SCm"), ("MB", "P"), ("CB", "MY")]  # (upper, lower): motor cortex / striatum,
# subiculum / motor SC, and two low-contrast controls: midbrain / pons, cerebellum / medulla
N_PER_FAMILY = N_PLOT_PER_FAMILY = 4  # features labelled on the cross-plots / drawn as compare figures, per family
N_PROBES = 14
PROFILE_GRID = np.arange(-2500, 2501, 20)  # um from the boundary, depth profiles of the compare figures
ZOOM_MARGIN_UM, TRAJ_ALPHA = 500, 0.45  # compare figures: slices cropped around the probes, see-through trajectories












def region_volume_means(atlas, regions, features):
    """Mean of each feature over the valid voxels of each region -> DataFrame (region, feature)."""
    archive = np.load(lm.VOLUME_FILE, allow_pickle=True)
    vol = archive["ephys_atlas_vol"]  # (ML, AP, DV, feature)
    index = [list(archive["feature_names"]).index(f) for f in features]
    valid = ~np.all(vol == 0, axis=-1)
    out = {}
    for region in regions:
        mask = np.swapaxes(lm.region_mask(atlas, region), 0, 1) & valid
        out[region] = vol[mask][:, index].astype(np.float64).mean(axis=0)
    return pd.DataFrame(out, index=features).T




def boundary_profiles(atlas, df, pids, regions, feature, grid):
    """(len(pids), len(grid)) feature along each probe vs depth above the `regions` boundary (channels averaged per
    depth, linear interpolation, NaN beyond the probe)."""
    out = []
    for pid in pids:
        d = df.loc[pid]
        boundary = lm.region_boundary_depth(atlas, d, *regions)
        per_depth = d.groupby("axial_um")[feature].mean()
        out.append(np.interp(grid, per_depth.index - boundary, per_depth.to_numpy(), left=np.nan, right=np.nan))
    return np.array(out)


def plot_crossplot(table, upper, lower, title, lim, d_lim):
    """Cross-plot of the channel feature means of two regions, coloured by Cohen's d.

    `lim` (half-width of the square axes) and `d_lim` (colour scale) are shared across interfaces, so they compare.
    """
    lm.FIG_W, lm.FIG_H = 180, 112
    fig = plt.figure(figsize=(lm.FIG_W * lm.MM, lm.FIG_H * lm.MM))
    ax = lm.axes_mm(fig, 16, 12, 88, 88)
    cmap, norm = matplotlib.colormaps["RdBu_r"], matplotlib.colors.Normalize(-d_lim, d_lim)
    ax.plot([-lim, lim], [-lim, lim], color="0.6", ls="--", lw=0.6, zorder=0)
    ax.axhline(0, color="0.85", lw=0.6, zorder=0), ax.axvline(0, color="0.85", lw=0.6, zorder=0)
    order = table.iloc[::-1]  # largest |d| drawn last, on top
    ax.errorbar(order["x"], order["y"], xerr=order["x_sem"], yerr=order["y_sem"], fmt="none", ecolor="0.55",
                elinewidth=0.5, zorder=2)
    for fam, marker in FAMILY_MARKERS.items():
        sel = order[order["family"] == fam]
        colors = cmap(norm(sel["d"].to_numpy()))
        ax.scatter(sel["x"], sel["y"], s=22, marker=marker, c=colors, edgecolors="0.2", linewidths=0.4, zorder=4)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
           xlabel=f"{upper} channels, mean z-score", ylabel=f"{lower} channels, mean z-score")
    top = table.groupby("family", sort=False).head(N_PER_FAMILY)  # table is sorted by |d|
    codes = {f: f"{fam[0]}{i}" for fam in FAMILY_MARKERS for i, f in enumerate(top.index[top["family"] == fam], 1)}
    offsets = place_labels(ax, top[["x", "y"]].to_numpy(), table[["x", "y"]].to_numpy(), min_pt=10)
    for (feature, row), off in zip(top.iterrows(), offsets):
        far = np.linalg.norm(off) > 10
        ax.annotate(codes[feature], (row["x"], row["y"]), xytext=off, textcoords="offset points", fontsize=5.5,
                    weight="bold", color="0.1", ha="center", va="center", zorder=5,
                    arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.4, "shrinkA": 2.5, "shrinkB": 2}
                    if far else None)
    ax.set_title(title, fontsize=7, loc="left")

    # ranked lists per family, legends and colourbar on the right
    x0, y = 112, 12
    fig.text(x0 / lm.FIG_W, 1 - y / lm.FIG_H, f"Largest |Cohen's d| per family ({lower} - {upper})", fontsize=6.5,
             weight="bold", va="top")
    for fam, marker in FAMILY_MARKERS.items():
        rows = top[top["family"] == fam]
        y += 4.5
        fig.text(x0 / lm.FIG_W, 1 - y / lm.FIG_H, fam, fontsize=6, weight="bold", va="top")
        fig.text((x0 + 14) / lm.FIG_W, 1 - y / lm.FIG_H, "\n".join(
            f"{codes[f]}  {pretty(f)}   d = {r['d']:+.2f}" for f, r in rows.iterrows()), fontsize=5.8, va="top",
            linespacing=1.45)
        y += 2.9 * len(rows)
    handles = [matplotlib.lines.Line2D([], [], ls="", marker=m, color="0.4", markersize=4, label=f)
               for f, m in FAMILY_MARKERS.items()]
    handles += [matplotlib.lines.Line2D([], [], ls="", marker="+", color="0.55", markersize=5,
                                        label="+-1 SEM across probes")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x0 / lm.FIG_W, 1 - 80 / lm.FIG_H), fontsize=5.5,
               frameon=False, ncol=2, handletextpad=0.2, columnspacing=0.8)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), orientation="horizontal",
                      cax=lm.axes_mm(fig, x0 + 4, 97, 50, 1.6))
    cb.set_label(f"Cohen's d, {lower} - {upper} (channels)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    return fig


if __name__ == "__main__":
    lm.download_data()
    ibl_style.style.figure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    df_sel = lm.load_channel_dataframe()
    pca = ephysatlas.edges.load_whitened_pcs(lm.VOLUME_FILE, atlas)
    features = [str(f) for f in pca["feature_names"]]
    mu, sd = df_sel[features].mean(), df_sel[features].std()
    vol_means = region_volume_means(atlas, sorted({r for pair in INTERFACES for r in pair}), features)

    tables, plots, paired = {}, {}, {}
    for upper, lower in INTERFACES:
        name = f"{upper}-{lower}"
        table = crossplot_table(atlas, df_sel, upper, lower, features, mu, sd)
        for side, region in (("x", upper), ("y", lower)):
            table[f"{side}_vol"] = (vol_means.loc[region] - mu) / sd
        plateaus = mc.plateau_stats(atlas, df_sel, [upper, lower], features)
        up, lo = plateaus.xs("upper", level=1), plateaus.xs("lower", level=1)
        table["plateau_lower_frac"], table["plateau_probes"] = (lo < up).mean(), len(up)
        paired[(upper, lower)] = list(up.index)
        table.to_csv(OUT_DIR.joinpath(f"{name}_stats.csv"))
        tables[(upper, lower)] = table

    # one axis range and one colour scale for every interface (symmetric, in steps of 0.5)
    lim = max(crossplot_lim(t) for t in tables.values())
    d_lim = max(0.5, np.ceil(max(t["d"].abs().max() for t in tables.values()) * 2) / 2)
    for (upper, lower), table in tables.items():
        name = f"{upper}-{lower}"
        title = (f"{upper} vs {lower}: {int(table['x_n'].iloc[0])} / {int(table['y_n'].iloc[0])} channels, "
                 f"each feature z-scored over all {len(df_sel):,} atlas channels")
        fig = plot_crossplot(table, upper, lower, title, lim, d_lim)
        for ext in ("png", "pdf"):
            fig.savefig(OUT_DIR.joinpath(f"{name}_crossplot.{ext}"), dpi=300)
        plt.close(fig)
        plots[(upper, lower)] = list(table.groupby("family", sort=False).head(N_PLOT_PER_FAMILY).index)
        print(name, "cross-plot done:", plots[(upper, lower)])

    if "--crossplots-only" in sys.argv:
        sys.exit()
    # full compare figures, released vs auto-aligned; display names for the features without one
    lm.LABELS["feature_rename"].update({f: pretty(f) for f in features if f not in lm.LABELS["feature_rename"]})
    lm.FIG_W, lm.FIG_H = lcc.FIG_W, lcc.FIG_H
    pc_lim = np.nanpercentile(pca["pcs"][pca["valid"]][:, :3], [2, 98], axis=0)
    cmy = lm.mix_inks(np.nan_to_num(np.clip((pca["pcs"][..., :3] - pc_lim[0]) / (pc_lim[1] - pc_lim[0]), 0, 1)))
    cmy[~pca["valid"]] = 1
    edges = ephysatlas.edges.edge_strength(pca["pcs"], pca["valid"], pca["res_um"], sigma_um=2 * pca["res_um"])
    selected = {pair: lm.select_probes(atlas, df_sel, list(pair), *lm.region_centroid(atlas, df_sel, pair[0]), N_PROBES)
                for pair in INTERFACES}
    frames = {"released": df_sel,
              "realigned": lm.apply_realignment(df_sel, sorted({p for pids in selected.values() for p in pids}))}
    manifest = []
    for (upper, lower), feats in plots.items():
        regions, table = [upper, lower], tables[(upper, lower)]
        for feature in feats:
            profile = (PROFILE_GRID, boundary_profiles(atlas, df_sel, paired[(upper, lower)], regions, feature,
                                                       PROFILE_GRID))
            name = f"{upper}-{lower}_{feature}"
            entry = {"name": name, "interface": f"{upper}-{lower}", "regions": regions, "feature": feature,
                     "label": lm.short_feature(feature), "d": round(float(table.loc[feature, "d"]), 2),
                     "crossplot": f"{upper}-{lower}_crossplot.png", "images": {}}
            for coords, coords_title in lcc.COORDINATES.items():
                title = f"{upper} / {lower} · {lm.short_feature(feature)} · {coords_title}"
                fig, probes = lcc.plot_compare(atlas, frames[coords], df_sel, pca, cmy, pc_lim, edges, regions,
                                               feature, N_PROBES, title, depth_frames=tuple(frames.values()),
                                               zoom_margin_um=ZOOM_MARGIN_UM, traj_alpha=TRAJ_ALPHA,
                                               profile=profile)
                fig.savefig(OUT_DIR.joinpath(f"{name}_{coords}.png"), dpi=lcc.DPI)
                plt.close(fig)
                entry["images"][coords] = f"{name}_{coords}.png"
                if coords == "realigned":
                    entry["probes"] = probes
            manifest.append(entry)
            print(name, "done")
    OUT_DIR.joinpath("manifest.json").write_text(json.dumps(manifest, indent=1))
