"""Landmark candidates from large-amplitude, spatially smooth transitions, and the BPR features in the cerebellum.

The edges volume (`ephysatlas.edges.edge_strength`) favours sharp, small transitions: the whitened PCs are smoothed with
a 100 um Gaussian, differentiated per mm, and the median is taken over the 8 whitened PCs, so PC4-8 (2-9 % of the
variance each) weigh as much as PC1-3. A transition of large amplitude spread over 500 um (polarity from cortex to
striatum) barely shows up in it. Here instead:

    scale     the volume step amplitude at scale sigma, ``sqrt(2 pi) sigma |grad(G_sigma * f)|``, the height of the step
              a Gaussian-blurred edge of that slope would have: independent of sigma for a sharp step, and growing with
              sigma for a smooth one. Aggregated over features as the RMS step in z-scored feature units (PCs weighted
              by their variance, not whitened).
    scan      every transition between two Beryl regions along every probe (runs of >= RUN_UM, white matter gaps of
              <= GAP_UM in between), the per-feature step ``median(deeper window) - median(shallower window)`` with
              windows of WINDOWS_UM on either side, in units of the feature's colour range (channels p5-p95). An
              interface / feature scores the median step over its probes times the fraction of probes agreeing in sign.
    figures   for the best smooth candidates and the cerebellum: feature slice with trajectories | probes aligned on
              the boundary (feature, histology) | the median profile across probes (+- quartiles).

Exploratory: writes `{DATE}_smooth_*.png` and the scan tables (`.csv`) under ~/Documents/figures/{DATE}_landmark_smooth.
"""
# %%
import itertools
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.edges
import ibl_style.style
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage

import _parent  # noqa: F401  (puts scripts/figures on sys.path)
import landmarks as lm

DATE = "2026-12-07"
OUT_DIR = Path.home().joinpath("Documents", "figures", f"{DATE}_landmark_smooth")
RUN_UM, GAP_UM = 200, 400  # minimum extent of a region run along a probe, maximum gap between two runs
WINDOWS_UM = {"sharp": (0, 100), "plateau": (300, 1000)}  # (near, far) um from the boundary, both sides
MIN_PROBES = 8
NON_GREY = ("root", "void", "fiber tracts")


# ---------------------------------------------------------------------------------------------- volume
def step_amplitude(pcs, valid, res_um, explained, sigma_um, erode_um=100):
    """RMS step amplitude over the features (z units) at scale `sigma_um`, from the whitened PCs.

    Parameters
    ----------
    pcs : numpy.ndarray
        (AP, ML, DV, k) whitened PCs.
    valid : numpy.ndarray
        (AP, ML, DV) bool mask of voxels with data.
    res_um : float
        Voxel size in um.
    explained : numpy.ndarray
        (k,) explained variance ratio, to undo the whitening (PC variance ~ explained * n_features).
    sigma_um, erode_um : float
        Gaussian scale and mask erosion, in um.

    Returns
    -------
    numpy.ndarray
        (AP, ML, DV) float32, NaN outside the eroded mask: ``sqrt(2 pi) sigma |grad|``, the height of the equivalent
        step, as the root mean square over the features of the z-scored volume.
    """
    sigma = sigma_um / res_um
    weight = np.maximum(scipy.ndimage.gaussian_filter(valid.astype(np.float32), sigma), 1e-3)
    inner = scipy.ndimage.binary_erosion(valid, iterations=round(erode_um / res_um))
    grad_sq = np.zeros(valid.shape, dtype=np.float32)
    for c in range(pcs.shape[-1]):
        smooth = scipy.ndimage.gaussian_filter(np.nan_to_num(pcs[..., c]), sigma) / weight
        grad_sq += explained[c] * sum(g ** 2 for g in np.gradient(smooth, sigma))  # per sigma, variance weighted
    out = np.full(valid.shape, np.nan, dtype=np.float32)
    out[inner] = np.sqrt(2 * np.pi * grad_sq[inner])
    return out


# ---------------------------------------------------------------------------------------------- scan
def probe_runs(depth, region):
    """Runs of constant `region` along `depth` (shallow first) -> list of (region, top, bottom), >= RUN_UM long."""
    breaks = np.r_[0, np.flatnonzero(region[1:] != region[:-1]) + 1, len(region)]
    runs = [(region[i0], depth[i0], depth[i1 - 1]) for i0, i1 in itertools.pairwise(breaks)]
    return [r for r in runs if r[0] not in NON_GREY and r[1] - r[2] >= RUN_UM]


def scan_transitions(df, features, colour_range, level):
    """Per-feature steps across every transition between two `level` regions of every probe.

    Parameters
    ----------
    df : pandas.DataFrame
        Channels indexed by (pid, channel), with axial_um, the `level` column and the `features`.
    features : list of str
    colour_range : pandas.Series
        Per feature p95 - p5 over the channels, the step unit.
    level : str
        Column of the region labels, "beryl" or "cosmos".

    Returns
    -------
    pandas.DataFrame
        One row per (pid, transition, window): upper / lower region (shallow / deep), boundary axial_um, window name
        and the per-feature steps (lower - upper) in colour-range units. Each window spans [near, far] um from the
        boundary on both sides, clipped to the two region runs; a side with fewer than 5 depths (~100 um) is skipped.
    """
    rows = []
    for pid, df_pid in df.groupby(level="pid"):
        per_depth = df_pid.groupby("axial_um").agg({**{f: "mean" for f in features}, level: "first"})
        depth = per_depth.index.to_numpy()[::-1]  # shallow first: axial_um is the distance from the tip
        values = per_depth[features].to_numpy()[::-1]
        runs = probe_runs(depth, per_depth[level].to_numpy()[::-1])
        for (ra, a0, a1), (rb, b0, b1) in itertools.pairwise(runs):
            if ra == rb or a1 - b0 > GAP_UM:
                continue
            boundary = (a1 + b0) / 2
            for name, (near, far) in WINDOWS_UM.items():
                up = (depth <= a0) & (depth >= a1) & (depth - boundary >= near) & (depth - boundary <= far)
                lo = (depth <= b0) & (depth >= b1) & (boundary - depth >= near) & (boundary - depth <= far)
                if up.sum() < 5 or lo.sum() < 5:  # less than ~100 um of channels
                    continue
                step = np.nanmedian(values[lo], axis=0) - np.nanmedian(values[up], axis=0)
                rows.append({"pid": pid, "upper": ra, "lower": rb, "boundary_um": boundary, "window": name,
                             **dict(zip(features, step / colour_range[features].to_numpy()))})
    return pd.DataFrame(rows)


def score_interfaces(steps, features):
    """(upper, lower, window, feature) -> n probes, median step, sign agreement and score, best first."""
    long = steps.melt(id_vars=["pid", "upper", "lower", "boundary_um", "window"], value_vars=features,
                      var_name="feature", value_name="step").dropna()
    g = long.groupby(["upper", "lower", "window", "feature"])["step"]
    out = pd.DataFrame({"n": g.size(), "median": g.median(),
                        "agree": g.apply(lambda s: max((s > 0).mean(), (s < 0).mean()))})
    out["score"] = out["median"].abs() * out["agree"]
    return out[out["n"] >= MIN_PROBES].sort_values("score", ascending=False)


# ---------------------------------------------------------------------------------------------- figures
def aligned_profiles(df, steps, upper, lower, feature, grid):
    """(n probes, len(grid)) feature along each probe of `steps` crossing upper -> lower, vs depth above the boundary."""
    rows = steps[(steps["upper"] == upper) & (steps["lower"] == lower)].drop_duplicates("pid")
    out = []
    for pid, boundary in zip(rows["pid"], rows["boundary_um"]):
        per_depth = df.loc[pid].groupby("axial_um")[feature].mean()
        out.append(np.interp(grid, per_depth.index - boundary, per_depth.to_numpy(), left=np.nan, right=np.nan))
    return np.array(out)


def plot_profile(ax, grid, profiles, feature, color="tab:blue"):
    """Median feature profile across probes (+- quartiles), the plateau windows shaded."""
    q = np.nanpercentile(profiles, [25, 50, 75], axis=0) * lm.DISPLAY_SCALE.get(feature, 1)
    near, far = WINDOWS_UM["plateau"]
    for sign in (-1, 1):
        ax.axhspan(sign * near, sign * far, color="0.92", zorder=0)
    ax.fill_betweenx(grid, q[0], q[2], color=color, alpha=0.3, lw=0)
    ax.plot(q[1], grid, color=color, lw=1)
    ax.axhline(0, color="0.1", ls=(0, (1, 1.5)), lw=0.8)
    ax.set(ylim=(grid[0], grid[-1]), xlabel=lm.short_feature(feature), ylabel="Depth from the boundary (um)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))


def plot_candidate(atlas, df, steps, scores, regions, upper, lower, feature, n_probes=14):
    """Landmark row (`landmarks.plot_landmark`: slice | probes aligned on the boundary) + the median profile."""
    lm.FIG_W, lm.FIG_H = 250, 74
    lm.LANDMARKS = {"a": (regions, feature, n_probes)}
    lm.LAYOUT = {"a": (8, 13, lm.FIG_W - 8 - 52, 50)}
    fig = plt.figure(figsize=(lm.FIG_W * lm.MM, lm.FIG_H * lm.MM))
    lm.plot_landmark(fig, "a", atlas, df, df)
    grid = np.arange(-2000, 2001, 20)
    profiles = aligned_profiles(df, steps, upper, lower, feature, grid)
    plot_profile(lm.axes_mm(fig, lm.FIG_W - 36, 13, 30, 50), grid, profiles, feature)
    sc = scores.loc[(upper, lower)].xs(feature, level="feature")
    steps_txt = ", ".join(f"{w} {sc.loc[w, 'median']:+.2f} ({sc.loc[w, 'agree']:.0%})" if w in sc.index else f"{w} n/a"
                          for w in WINDOWS_UM)
    fig.text(8 / lm.FIG_W, 1 - 2 / lm.FIG_H, f"{upper} -> {lower} · {lm.short_feature(feature)} · step in colour-range "
             f"units (probes agreeing): {steps_txt}, {len(profiles)} probes", fontsize=7, weight="bold", va="top")
    return fig


def plot_scales(atlas, pca, edges, sections, sigmas_um=(100, 300, 500)):
    """Sagittal slices: the published edges (sigma 100 um, median over whitened PCs) vs the step amplitude at sigmas."""
    amplitudes = [step_amplitude(pca["pcs"], pca["valid"], pca["res_um"], pca["explained"], s) for s in sigmas_um]
    columns = [("Edges, sigma 100 um,\nmedian of whitened PCs (per mm)", edges)] + [
        (f"Step amplitude, sigma {s} um,\nRMS over features (z)", a) for s, a in zip(sigmas_um, amplitudes)]
    aspect = np.ptp(lm.plane_extent(atlas, 0)[:2]) / np.ptp(lm.plane_extent(atlas, 0)[2:])
    w = 55
    lm.FIG_W, lm.FIG_H = 8 + len(columns) * (w + 4), 10 + len(sections) * (w / aspect + 14)
    fig = plt.figure(figsize=(lm.FIG_W * lm.MM, lm.FIG_H * lm.MM))
    for j, (title, vol) in enumerate(columns):
        norm = matplotlib.colors.Normalize(0, np.nanpercentile(vol, 99))
        for i, (ml, outlines) in enumerate(sections):
            x, y = 8 + j * (w + 4), 8 + i * (w / aspect + 14)
            ax = lm.axes_mm(fig, x, y, w, w / aspect)
            lm.show_slice(ax, atlas, lm.slice_2d(atlas, vol, ml, 0), 0, cmap="bone", norm=norm)
            for acronym in outlines:
                lm.overlay_region_boundary(ax, atlas, acronym, ml, axis=0, color="tab:red")
            ax.set_title(f"{title}, sagittal {ml * 1e3:.1f} mm", fontsize=6)
    return fig


def plot_strips(fig, atlas, df, pids, anchors, features, x0, y0, width, height, k=3):
    """Probes as strips aligned on `anchors` (axial_um), one block per column: histology, then each feature."""
    depths = {pid: df.loc[pid].sort_values("axial_um") for pid in pids}
    rel = {pid: d["axial_um"].to_numpy() - anchors[pid] for pid, d in depths.items()}
    ylim = (min(r.min() for r in rel.values()) / k - 20, max(r.max() for r in rel.values()) / k + 20)
    channels = pd.concat(depths.values())
    blocks = lm.split(x0, width, [1] * (len(features) + 1), space=4)
    cmap = matplotlib.colormaps["berlin"]
    for b, ((bx, bw), feature) in enumerate(zip(blocks, [None] + list(features))):
        norm = None if feature is None else matplotlib.colors.Normalize(*channels[feature].quantile([0.05, 0.95]))
        fig.text((bx + bw / 2) / lm.FIG_W, 1 - (y0 - 4) / lm.FIG_H, "Histology" if feature is None else
                 lm.short_feature(feature), fontsize=6, weight="bold", ha="center", va="bottom")
        for i, ((cx, cw), pid) in enumerate(zip(lm.split(bx, bw, [1] * len(pids), space=0.4), pids)):
            d, r = depths[pid], rel[pid]
            ax = lm.axes_mm(fig, cx, y0, cw, height)
            if feature is None:
                lm.plot_anatomy_column(ax, d["atlas_id"].to_numpy(), r / k, atlas.regions, ylim, k=k)
            else:
                lm.plot_probe_column(ax, np.c_[d["lateral_um"], r], cmap(norm(d[feature].to_numpy())),
                                     ylim=(r.min() / k - 20, r.max() / k + 20), k=k)
                for spine in ax.spines.values():
                    spine.set_visible(False)
            ax.axhline(0, color="0.1", ls=(0, (1, 1.5)), lw=0.6)
            ticks = np.arange(-4000, 4001, 1000)
            ax.set_yticks(ticks / k, [f"{t}" for t in ticks] if b == i == 0 else [])
            ax.set_ylim(ylim)  # after the ticks, which would extend it
            if not b == i == 0:
                ax.tick_params(left=False)
        if feature is not None:
            cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), orientation="horizontal",
                              cax=lm.axes_mm(fig, bx + bw * 0.15, y0 + height + 4, bw * 0.7, 1.2))
            cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
            cb.ax.tick_params(labelsize=5)


def plot_cerebellum_slices(atlas, df, features, mls, ap_cut=-4.6e-3):
    """Posterior sagittal slices of the `features` volumes (rows) at `mls` (columns), CB probes within 0.5 mm."""
    w, h = 42, 30
    lm.FIG_W, lm.FIG_H = 30 + len(mls) * (w + 6), 10 + len(features) * (h + 4)
    fig = plt.figure(figsize=(lm.FIG_W * lm.MM, lm.FIG_H * lm.MM))
    cb_pids = df.index.get_level_values("pid")[df["cosmos"] == "CB"].unique()
    for i, feature in enumerate(features):
        vol = lm.load_feature_volume(feature)
        sel = np.isfinite(vol) & (atlas.label > 0)
        sel[atlas.bc.y2i(ap_cut):] = False  # posterior part only (AP decreases with the index? checked below)
        norm = matplotlib.colors.Normalize(*np.nanpercentile(vol[:atlas.bc.y2i(ap_cut)], [5, 95]))
        fig.text(2 / lm.FIG_W, 1 - (10 + i * (h + 4) + h / 2) / lm.FIG_H, lm.short_feature(feature), fontsize=6,
                 va="center", rotation=90)
        for j, ml in enumerate(mls):
            ax = lm.axes_mm(fig, 30 + j * (w + 6), 10 + i * (h + 4), w, h)
            lm.show_slice(ax, atlas, lm.slice_2d(atlas, vol, ml, 0), 0, cmap="berlin", norm=norm)
            ext = lm.plane_extent(atlas, 0)
            ax.set_xlim(*sorted((ext[:2].min(), ap_cut * 1e6), reverse=bool(ext[0] > ext[1])))
            ax.set_ylim(-6500, ext[2:].max())
            lm.overlay_region_boundary(ax, atlas, "CB", ml, axis=0, color="white")
            for pid in cb_pids:
                traj = df.loc[pid][["x", "y", "z"]].to_numpy() * 1e6
                if np.abs(np.median(traj[:, 0]) - ml * 1e6) < 500:
                    ax.plot(traj[:, 1], traj[:, 2], color="white", lw=0.3)
            if i == 0:
                ax.set_title(f"sagittal {ml * 1e3:+.1f} mm", fontsize=6)
            if j == len(mls) - 1:
                cax = lm.axes_mm(fig, 30 + len(mls) * (w + 6) - 4, 10 + i * (h + 4) + 4, 1.2, h - 8)
                cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, "berlin"), cax=cax)
                cb.ax.tick_params(labelsize=5)
    return fig


# ---------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    lm.download_data()
    ibl_style.style.figure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    pca = ephysatlas.edges.load_whitened_pcs(lm.VOLUME_FILE, atlas)
    features = [str(f) for f in pca["feature_names"]]
    df = lm.load_channel_dataframe()
    df["beryl"] = atlas.regions.id2acronym(atlas.regions.remap(df["atlas_id"].to_numpy(), "Allen", "Beryl"))
    colour_range = df[features].quantile(0.95) - df[features].quantile(0.05)
    df["cosmos"] = atlas.regions.id2acronym(atlas.regions.remap(df["atlas_id"].to_numpy(), "Allen", "Cosmos"))
    for level in ("beryl", "cosmos") if not OUT_DIR.joinpath("scores_cosmos.csv").exists() else ():
        steps = scan_transitions(df, features, colour_range, level)
        steps.to_csv(OUT_DIR.joinpath(f"steps_{level}.csv"), index=False)
        score_interfaces(steps, features).to_csv(OUT_DIR.joinpath(f"scores_{level}.csv"))

    # smooth candidates: (regions as `plot_landmark` wants them, slice region first), upper, lower, feature, level
    candidates = [
        (["CP", "Isocortex"], "Isocortex", "CNU", "polarity", "cosmos"),
        (["CP", "Isocortex"], "Isocortex", "CNU", "aperiodic_offset", "cosmos"),
        (["MOp", "CP"], "MOp", "CP", "slowness_s_per_m_std", "beryl"),
        (["MOp", "CP"], "MOp", "CP", "slowness_s_per_m", "beryl"),
        (["CP", "Isocortex"], "Isocortex", "CNU", "slowness_s_per_m", "cosmos"),
        (["CP", "Isocortex"], "Isocortex", "CNU", "slowness_s_per_m_std", "cosmos"),
        (["VISa", "CA1"], "VISa", "CA1", "psd_alpha_bpr", "beryl"),
        (["SUB", "SCm"], "SUB", "SCm", "spike_width_secs", "beryl"),
        (["SCs", "SCm"], "SCs", "SCm", "psd_delta_bpr", "beryl"),
        (["EPd", "PIR"], "EPd", "PIR", "psd_gamma_bpr", "beryl"),
        (["OLF", "CTXsp"], "CTXsp", "OLF", "psd_gamma_bpr", "cosmos"),
        (["SSp-m", "CP"], "SSp-m", "CP", "psd_beta", "beryl"),
    ]
    tables = {level: (pd.read_csv(OUT_DIR.joinpath(f"steps_{level}.csv")),
                      pd.read_csv(OUT_DIR.joinpath(f"scores_{level}.csv"), index_col=[0, 1, 2, 3]))
              for level in ("beryl", "cosmos")}
    for regions, upper, lower, feature, level in candidates:
        fig = plot_candidate(atlas, df, *tables[level], regions, upper, lower, feature)
        fig.savefig(OUT_DIR.joinpath(f"{DATE}_smooth_{upper}-{lower}_{feature}.png"), dpi=200)
        plt.close(fig)

    # the scale of the gradient, at the cortex / striatum and the cerebellum
    edges = ephysatlas.edges.edge_strength(pca["pcs"], pca["valid"], pca["res_um"], sigma_um=2 * pca["res_um"])
    fig = plot_scales(atlas, pca, edges, [(lm.region_centroid(atlas, df, "MOp")[1], ["MOp", "CP"]),
                                          (1.5e-3, ["CB"])])
    fig.savefig(OUT_DIR.joinpath(f"{DATE}_smooth_scales.png"), dpi=200)
    plt.close(fig)

    # cerebellum: BPR features, volume and probes aligned on the cerebellar surface
    bpr = [f for f in features if f.endswith("_bpr")]
    fig = plot_cerebellum_slices(atlas, df, bpr, mls=(0.5e-3, 1.5e-3, 2.5e-3))
    fig.savefig(OUT_DIR.joinpath(f"{DATE}_smooth_cerebellum_slices.png"), dpi=200)
    plt.close(fig)
    for name, ml in (("vermis", 0.5e-3), ("hemisphere", 2.3e-3)):
        pids = lm.select_probes(atlas, df, ["CB"], -6.2e-3, ml, -2.5e-3, 12, sort_by="ap")
        anchors = {pid: df.loc[pid].loc[df.loc[pid, "cosmos"] == "CB", "axial_um"].max() for pid in pids}
        lm.FIG_W, lm.FIG_H = 260, 120
        fig = plt.figure(figsize=(lm.FIG_W * lm.MM, lm.FIG_H * lm.MM))
        fig.text(8 / lm.FIG_W, 1 - 2 / lm.FIG_H, f"Cerebellum, {name} (ML {ml * 1e3:+.1f} mm): 12 probes by AP, "
                 "aligned on their first cerebellar channel; colour scales p5-p95 of these probes", fontsize=7,
                 weight="bold", va="top")
        plot_strips(fig, atlas, df, pids, anchors, bpr, 14, 14, lm.FIG_W - 18, 95)
        fig.savefig(OUT_DIR.joinpath(f"{DATE}_smooth_cerebellum_probes_{name}.png"), dpi=200)
        plt.close(fig)
