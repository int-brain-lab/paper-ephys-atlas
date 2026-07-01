# %%
"""Load MERFISH cell-type density volumes, raw and denoised."""
from pathlib import Path
import numpy as np
from packaging.version import Version
import iblatlas
from iblatlas.genomics import merfish

assert Version(iblatlas.__version__) >= Version("1.1.0"), "merfish.load_volume requires iblatlas>=1.1.0"

LEVEL = "class"  # one of "class" (34), "subclass" (338), "supertype" (1201), "cluster" (5322)

# volume: (n_types, *grid) float16, per-voxel cell-type density, on the AGEA 200 um grid.
# labels: (n_types,) type ids, same key space as df_classes.index (etc.) from merfish.load().
# agea_atlas: brainatlas matching the volume grid -- use its .bc/.label, not a plain AllenAtlas().
raw, labels_raw, agea_atlas = merfish.load_volume(level=LEVEL, label="")
# 'processed' (the default) drops non-neuronal types, fills NaNs, smooths and renormalizes via
# merfish.denoise_volume() -- see that function's docstring for why brain_mask matters.
denoised, labels, _ = merfish.load_volume(level=LEVEL, label="processed")

# %%
"""Display every type's density on 4 figures: {sagittal, coronal} x {raw, denoised}."""
import matplotlib.pyplot as plt
import seaborn as sns
import addcopyfighandler  # noqa: F401

sns.set_theme(context="notebook")

FIG_DIR = Path.home().joinpath("Documents", "figures")
DATE = "2026-07-01"

_, df_classes, df_subclasses, df_supertypes, df_clusters, _, _ = merfish.load()
level_df = {
    "class": df_classes, "subclass": df_subclasses, "supertype": df_supertypes, "cluster": df_clusters,
}[LEVEL]
n_types = denoised.shape[0]
type_names = level_df.loc[labels, LEVEL].values
raw = np.array(raw[:n_types], dtype=np.float32)

# Raw is an unnormalized density count (0-1000s); denoised sums to 1 across types at every voxel.
# Comparing them on a literal shared scale buries the denoised (<=1) signal under the raw scale, so
# compare like-for-like instead: the raw *share* of density per voxel, same units as `denoised`.
raw_share = raw / (np.nansum(raw, axis=0, keepdims=True) + 1e-10)

ap_um, ml_um = 0, 0  # coronal / sagittal slice coordinates, bregma frame, um


def slice_index(coordinate_um, axis):
    """Voxel index along `axis` for a plot_cslice (axis=1) / plot_sslice (axis=0) call."""
    return agea_atlas.bc.xyz2i(np.array([coordinate_um * 1e-6] * 3))[axis]


def per_type_vmax(index, axis):
    """
    Per-type vmax from the values actually present in *this one 2-D slice* (not the whole
    volume): every type's per-voxel share spans the full [0, 1] range somewhere in the brain, so a
    volume-wide vmax is 1.0 for almost every type and defeats the point of a per-type scale. Raw
    and denoised share this vmax so the two stay directly comparable.
    """
    raw_2d = np.take(raw_share, index, axis=axis + 1)      # +1: skip the leading type axis
    denoised_2d = np.take(denoised, index, axis=axis + 1)
    return np.fmax(np.nanmax(raw_2d, axis=(1, 2)), denoised_2d.max(axis=(1, 2)))


n_cols = 6
n_rows = int(np.ceil((n_types + 1) / n_cols))  # +1 for the Allen-regions reference panel
CMAP = "magma"


def plot_type_grid(vol, slice_fn, coordinate_um, vmax_per_type, title):
    """One reference "Allen regions" panel, then one share-of-density panel (+ colorbar) per type."""
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.4 * n_rows))
    axs = axs.ravel()

    slice_fn(coordinate_um * 1e-6, volume="annotation", ax=axs[0])
    axs[0].set_title("Allen regions", fontsize=8)

    for i in range(n_types):
        ax = axs[i + 1]
        slice_fn(coordinate_um * 1e-6, volume="volume", region_values=vol[i],
                  cmap=CMAP, vmin=0, vmax=vmax_per_type[i], ax=ax)
        ax.set_title(type_names[i], fontsize=8)
        fig.colorbar(ax.images[-1], ax=ax, fraction=0.046, pad=0.04)

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axs[n_types + 1:]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


for slice_name, slice_fn, coordinate_um, axis in [
    ("sagittal", agea_atlas.plot_sslice, ml_um, 0),
    ("coronal", agea_atlas.plot_cslice, ap_um, 1),
]:
    vmax_per_type = per_type_vmax(slice_index(coordinate_um, axis), axis)
    for vol_name, vol in [("raw share", raw_share), ("denoised", denoised)]:
        fig = plot_type_grid(vol, slice_fn, coordinate_um, vmax_per_type,
                              f"{vol_name} {LEVEL} density - {slice_name} @ {coordinate_um}um")
        tag = vol_name.replace(" ", "_")
        fig.savefig(FIG_DIR.joinpath(f"{DATE}_merfish_{LEVEL}_{slice_name}_{tag}.png"), dpi=150)