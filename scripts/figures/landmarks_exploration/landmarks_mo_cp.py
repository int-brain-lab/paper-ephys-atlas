"""Motor cortex (MO = MOp + MOs) / striatum (CP) landmark: per-probe plateau statistics and the full compare figures.

stats     every probe with >= 200 um of channels in both MO and CP: the per-feature median over a deep-cortex plateau
          (300-1000 um above the MO/CP boundary, MO channels) and a striatal plateau (300-1000 um below, CP channels),
          in the features' own units; the fraction of probes where CP is lower.
figures   `landmarks_candidates_compare.plot_compare` for each feature, released and auto-aligned coordinates, as in
          the landmark alignment flip pages.
Exploratory: writes `stats.csv`, `{feature}_{released|realigned}.png` and `manifest.json` under
~/Documents/figures/{DATE}_landmark_compare_MO-CP.
"""
# %%
import json
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.edges
import ibl_style.style
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _parent  # noqa: F401  (puts scripts/figures on sys.path)
import landmarks as lm
import landmarks_candidates as lc
import landmarks_candidates_compare as lcc

DATE = "2026-12-08"
OUT_DIR = Path.home().joinpath("Documents", "figures", f"{DATE}_landmark_compare_MO-CP")
REGIONS = ["MO", "CP"]
N_PROBES = 14
FEATURES = ["slowness_s_per_m", "slowness_s_per_m_std", "spike_width_secs", "spatial_spread_um", "cor_ratio"]
STAT_FEATURES = FEATURES + ["spatial_spread_um_std", "spike_amplitude", "polarity", "spike_count", "rms_ap", "rms_lf",
                            "psd_delta", "psd_theta", "psd_gamma", "aperiodic_offset"]
PLATEAU_UM = (300, 1000)
MIN_UM = 200


def plateau_stats(atlas, df, regions, features):
    """Per probe crossing both regions: median of each feature on the upper and lower plateaus.

    Returns
    -------
    pandas.DataFrame
        Indexed by (pid, side) with side "upper" (`regions[0]`) or "lower" (`regions[1]`), one column per feature.
    """
    near, far = PLATEAU_UM
    rows = {}
    for pid in df.index.get_level_values("pid").unique():
        d = df.loc[pid]
        spans = [lm.region_depth_span(atlas, d, r) for r in regions]
        if any(s is None or s[1] - s[0] < MIN_UM for s in spans) or spans[0][0] < spans[1][0]:
            continue  # missing / too short, or not with the upper region above the lower one
        boundary = lm.region_boundary_depth(atlas, d, *regions)
        dist = d["axial_um"] - boundary  # positive above the boundary
        for side, r, sel in (("upper", regions[0], dist.between(near, far)), ("lower", regions[1], (-dist).between(near, far))):
            sel &= lm.region_channel_mask(atlas, d, r)
            if sel.sum() >= 10:
                rows[(pid, side)] = d.loc[sel, features].median()
    out = pd.DataFrame(rows).T
    paired = out.index.get_level_values(0).value_counts()
    return out.loc[paired.index[paired == 2]]


if __name__ == "__main__":
    lm.download_data()
    ibl_style.style.figure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    df_sel = lm.load_channel_dataframe()

    plateaus = plateau_stats(atlas, df_sel, REGIONS, STAT_FEATURES)
    upper, lower = plateaus.xs("upper", level=1), plateaus.xs("lower", level=1)
    stats = pd.DataFrame({"MO deep": upper.median(), "CP": lower.median(), "CP - MO": (lower - upper).median(),
                          "fraction CP lower": (lower < upper).mean(), "n": len(upper)})
    stats.to_csv(OUT_DIR.joinpath("stats.csv"))
    print(stats.to_string(float_format="{:.4g}".format))

    # full compare figures, released vs auto-aligned
    lm.FIG_W, lm.FIG_H = lcc.FIG_W, lcc.FIG_H
    pca = ephysatlas.edges.load_whitened_pcs(lm.VOLUME_FILE, atlas)
    pc_lim = np.nanpercentile(pca["pcs"][pca["valid"]][:, :3], [2, 98], axis=0)
    cmy = lm.mix_inks(np.nan_to_num(np.clip((pca["pcs"][..., :3] - pc_lim[0]) / (pc_lim[1] - pc_lim[0]), 0, 1)))
    cmy[~pca["valid"]] = 1
    edges = ephysatlas.edges.edge_strength(pca["pcs"], pca["valid"], pca["res_um"], sigma_um=2 * pca["res_um"])
    pids = lm.select_probes(atlas, df_sel, REGIONS, *lm.region_centroid(atlas, df_sel, REGIONS[0]), N_PROBES)
    frames = {"released": df_sel, "realigned": lm.apply_realignment(df_sel, sorted(pids))}
    lc.lm.LABELS["feature_rename"].update({"slowness_s_per_m": "Slowness (s/m)", "spatial_spread_um": "Spatial spread (um)",
                                           "cor_ratio": "AP correlation ratio"})
    manifest = []
    for feature in FEATURES:
        name = f"MO-CP_{feature}"
        entry = {"name": name, "regions": REGIONS, "feature": feature, "label": lm.short_feature(feature),
                 "gradient": "3-D", "group": "MO/CP", "images": {}}
        for coords, coords_title in lcc.COORDINATES.items():
            title = f"MO / CP · {lm.short_feature(feature)} · {coords_title}"
            fig, probes = lcc.plot_compare(atlas, frames[coords], df_sel, pca, cmy, pc_lim, edges, REGIONS, feature,
                                           N_PROBES, title, depth_frames=tuple(frames.values()))
            fig.savefig(OUT_DIR.joinpath(f"{name}_{coords}.png"), dpi=lcc.DPI)
            plt.close(fig)
            entry["images"][coords] = f"{name}_{coords}.png"
            if coords == "realigned":
                entry["probes"] = probes
        manifest.append(entry)
        print(name, "done")
    OUT_DIR.joinpath("manifest.json").write_text(json.dumps(manifest, indent=1))
