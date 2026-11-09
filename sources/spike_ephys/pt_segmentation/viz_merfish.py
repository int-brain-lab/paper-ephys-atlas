"""Visualize MERFISH cell-type probability volume for sanity checking.

Usage (login node):
    python -m spike_ephys.pt_segmentation.viz_merfish
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from iblatlas.atlas import AllenAtlas


def main():
    merfish_dir = AllenAtlas._get_cache_dir() / "merfish"

    # ── Raw volume ──
    raw = np.load(merfish_dir / "merfish_class.npy")
    label_ids = np.load(merfish_dir / "merfish_class_labels.npy", allow_pickle=True)
    # Load descriptive names from classes.pqt
    import pandas as pd
    classes_df = pd.read_parquet(merfish_dir / "classes.pqt")
    id_to_name = dict(zip(classes_df.index, classes_df["class"]))
    labels = np.array([id_to_name.get(int(lid), str(lid)) for lid in label_ids])
    print(f"Raw volume shape: {raw.shape}  dtype: {raw.dtype}")
    print(f"Labels ({len(labels)}): {list(labels)}")
    print(f"Raw value range: [{np.nanmin(raw):.4f}, {np.nanmax(raw):.4f}]")
    nan_mask = np.isnan(raw).all(axis=0)
    total_voxels = np.prod(raw.shape[1:])
    print(f"All-NaN voxels: {nan_mask.sum()}/{total_voxels} ({100*nan_mask.sum()/total_voxels:.1f}%)")

    # ── Preprocessing (same as _get_merfish_volume) ──
    vol = raw.astype(np.float32)
    print(f"\nDropping last 5 non-neuronal classes: {list(labels[-5:])}")
    vol = vol[:-5]
    neuronal_labels = labels[:-5]
    print(f"Neuronal types ({len(neuronal_labels)}): {list(neuronal_labels)}")

    vol = vol / (np.sum(vol, axis=0, keepdims=True) + 1e-10)
    nan_idx = np.where(np.isnan(vol).all(axis=0))
    rng = np.random.RandomState(42)
    vol[:, nan_idx[0], nan_idx[1], nan_idx[2]] = (
        rng.dirichlet(np.ones(vol.shape[0]), size=len(nan_idx[0])).T
    )
    n_types = vol.shape[0]
    print(f"\nProcessed volume: {vol.shape}, n_types={n_types}")
    print(f"Value range: [{vol.min():.4f}, {vol.max():.4f}]")
    print(f"Per-voxel sum range: [{vol.sum(0).min():.4f}, {vol.sum(0).max():.4f}]")

    # ── Dominant type per voxel ──
    dominant = vol.argmax(axis=0)  # (d0, d1, d2)
    max_prob = vol.max(axis=0)

    # ── Entropy per voxel (measure of certainty) ──
    entropy = -np.sum(vol * np.log(vol + 1e-10), axis=0)

    # ── Print per-type voxel counts ──
    print(f"\nDominant type distribution:")
    for i, name in enumerate(neuronal_labels):
        count = (dominant == i).sum()
        print(f"  {name:<20} {count:>6} voxels ({100*count/total_voxels:.1f}%)")

    # ── Plot: 3 orthogonal slices ──
    cmap = plt.colormaps.get_cmap("tab20").resampled(n_types)

    d0, d1, d2 = vol.shape[1], vol.shape[2], vol.shape[3]
    mid0, mid1, mid2 = d0 // 2, d1 // 2, d2 // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Row 1: dominant type
    slices_dom = [
        (dominant[mid0, :, :], f"Coronal (dim0={mid0})"),
        (dominant[:, mid1, :], f"Horizontal (dim1={mid1})"),
        (dominant[:, :, mid2], f"Sagittal (dim2={mid2})"),
    ]
    for ax, (sl, title) in zip(axes[0], slices_dom):
        im = ax.imshow(sl.T, origin="lower", cmap=cmap, vmin=0, vmax=n_types - 1,
                        interpolation="nearest")
        ax.set_title(f"Dominant type — {title}")
        ax.set_aspect("equal")

    # Row 2: max probability (certainty)
    slices_prob = [
        (max_prob[mid0, :, :], f"Coronal (dim0={mid0})"),
        (max_prob[:, mid1, :], f"Horizontal (dim1={mid1})"),
        (max_prob[:, :, mid2], f"Sagittal (dim2={mid2})"),
    ]
    for ax, (sl, title) in zip(axes[1], slices_prob):
        im = ax.imshow(sl.T, origin="lower", cmap="viridis", vmin=0, vmax=1,
                        interpolation="nearest")
        ax.set_title(f"Max probability — {title}")
        ax.set_aspect("equal")
        plt.colorbar(im, ax=ax, shrink=0.7)

    # Legend for cell types
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i / (n_types - 1)))
               for i in range(n_types)]
    fig.legend(handles, neuronal_labels, loc="center right",
               fontsize=7, ncol=1, bbox_to_anchor=(1.15, 0.5))

    fig.suptitle("MERFISH class volume — _get_merfish_volume('class')", fontsize=14)
    plt.tight_layout()

    # Written outside the repository (see ephys_atlas.paths).
    from ephys_atlas.paths import RESULTS_DIR

    results_dir = RESULTS_DIR.joinpath("spike_ephys")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "viz_merfish_class.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved to {out_path}")
    plt.close()


if __name__ == "__main__":
    main()
