"""Build the encoding volumes of a feature release from its dense 50 um channel-level atlas.

``generate_dense_ephys_atlas_50um.py`` writes the predictions of the released channel-level model
at every non-void voxel of the 50 um Allen CCF grid (HDF5, one row per voxel). This script turns
them into the two files the public bucket serves under
``aggregates/atlas/encoding_volumes/<project>/<label>/`` (``ephysatlas.data.download_encoding_volume``
and ``download_edges_volume``):

- ``brainwide_ephys_atlas_50um.npz``: ``ephys_atlas_vol`` (ML, AP, DV, feature) float16, 0 outside
  the voxels of the dense atlas; ``feature_names``; ``mean_per_feature`` and ``std_per_feature``
  over those voxels; ``grid_shape``; ``res_um``;
- ``brainwide_ephys_edges_50um.npz``: its edges volume (``ephysatlas.edges.compute_edges_volume``,
  default settings).

The files are written to ``DATA_DIR/encoding_volumes/<project>/<label>/``, where the figure scripts
read the public files, so the figures can be made before the files are uploaded.

    python build_encoding_volumes.py
"""

import json
from pathlib import Path

import h5py
import numpy as np
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR

# --- user-editable settings ---------------------------------------------------------------------
LABEL = "2026_W50"  # feature release (and encoding-volume label) of the channel-level model
MODEL_TAG = "1.0.0"  # the channel-level model the dense atlas was predicted with
PROJECT = "ea_active"
DENSE_ATLAS = RESULTS_DIR / "dense_atlas" / f"ephys_atlas_50um_{MODEL_TAG}.h5"  # generate_dense_ephys_atlas_50um.py
OUT_DIR = DATA_DIR / "encoding_volumes" / PROJECT / LABEL
# -------------------------------------------------------------------------------------------------


def encoding_volume(dense_atlas: Path, out_file: Path) -> Path:
    """Write the dense atlas as an encoding volume ``.npz``."""
    from iblatlas.atlas import AllenAtlas

    with h5py.File(dense_atlas, "r") as f:
        res_um = int(f.attrs["atlas_resolution_um"])
        index = f["ccf_xyz_index"][:].astype(np.int64)  # (ML, AP, DV) voxel indices
        features = f["predicted_features"][:]
        names = f["feature_names"][:].astype(str)
    grid = AllenAtlas(res_um=res_um).bc.nxyz  # (ML, AP, DV)
    vol = np.zeros((*grid, len(names)), dtype=np.float16)
    vol[index[:, 0], index[:, 1], index[:, 2]] = features.astype(np.float16)
    # Statistics in float64: float32 sums over millions of voxels drift by several percent.
    mean = features.astype(np.float64).mean(axis=0)
    std = features.astype(np.float64).std(axis=0)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        ephys_atlas_vol=vol,
        feature_names=names,
        mean_per_feature=mean.astype(np.float32),
        std_per_feature=std.astype(np.float32),
        grid_shape=np.asarray(grid, dtype=np.int32),
        res_um=np.asarray([res_um], dtype=np.int32),
    )
    return out_file


def main():
    from ephysatlas.edges import compute_edges_volume

    atlas_file = encoding_volume(DENSE_ATLAS, OUT_DIR / "brainwide_ephys_atlas_50um.npz")
    print(f"-> {atlas_file}")
    compute_edges_volume(atlas_file)  # writes brainwide_ephys_edges_50um.npz next to it
    print(f"-> {atlas_file.with_name('brainwide_ephys_edges_50um.npz')}")
    with h5py.File(DENSE_ATLAS, "r") as f:
        provenance = {k: (v.item() if hasattr(v, "item") else str(v)) for k, v in f.attrs.items()}
    (OUT_DIR / "provenance.json").write_text(
        json.dumps({"label": LABEL, "model_version": MODEL_TAG, "dense_atlas": DENSE_ATLAS.name, **provenance}, indent=1)
    )


if __name__ == "__main__":
    main()
