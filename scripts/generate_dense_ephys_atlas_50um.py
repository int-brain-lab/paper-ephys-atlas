from __future__ import annotations

"""
Generate a dense 50 µm channel-level Ephys Atlas volume.

For every non-void voxel of the 50 µm Allen CCF grid, in both hemispheres:
  1. sample the frozen AGEA + MERFISH context used by the released model,
  2. retrieve the nearest TRAINING-set electrophysiology channels,
  3. predict all channel-level ephys features, in the original feature units.

The model was trained on positions mirrored to the left hemisphere about the atlas midline
(``ephysatlas.hemispheres``), so every voxel is queried at its mirrored position and written at its
own. The 50 µm grid is not symmetric about the midline (its x centres are 5 µm off it), so right
voxels cannot reuse left-voxel predictions.

The output is a chunked/compressed HDF5 file so the full 50 µm atlas does not
need to fit in RAM. It is written under RESULTS_DIR (outside the repository).

The released model is downloaded from the Hugging Face Hub; it ships the context
volumes and the TRAINING-channel neighbour bank, so no recording data is needed.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import torch
from iblatlas.atlas import AllenAtlas
from tqdm import tqdm

from ephys_atlas.paths import RESULTS_DIR
from ephysatlas import load_pretrained
from ephysatlas.hemispheres import MIDLINE_X, mirror_xyz_to_left
from ephysatlas.spatial_encoder.utils import FEATURE_LIST, get_device

# Grid queries belong to no insertion: an id absent from the neighbour bank excludes nothing.
GRID_PID = "dense_atlas_voxel"

VINTAGE = "0.0.1"  # Hub tag (version) of the channel-level release (trained on the 2026_W42 features)
# The local release directory written by ``scripts/run_channel_model.py --mode train --no-upload``
# is used when present (same files as the published release); otherwise the Hub release.
LOCAL_RELEASE = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{VINTAGE}_encoder"


@dataclass
class ExportConfig:
    vintage: str = VINTAGE

    # Released model: a Hugging Face repo id (at revision=vintage) or a local release directory.
    hf_repo_id: Optional[str] = (
        str(LOCAL_RELEASE) if LOCAL_RELEASE.is_dir() else "int-brain-lab/ea-encoder-channel"
    )

    # Output, outside the repository
    output_dir: Path = RESULTS_DIR / "dense_atlas"
    output_name: Optional[str] = None

    # Dense atlas
    atlas_resolution_um: int = 50
    batch_size: int = 4096

    # Model execution
    device: torch.device = get_device()
    seed: int = 0

    # HDF5
    compression: str = "gzip"
    compression_opts: int = 4
    h5_chunk_rows: int = 8192


def _release_settings(wrapper) -> dict:
    """Read the model-defining settings from the release manifest."""
    config = wrapper.config
    context = config.get("context", {})
    neighbors = config.get("neighbourhood", {})
    return {
        "n_cell_pcs": int(context.get("n_cell_pcs", 50)),
        "n_gene_pcs": int(context.get("n_gene_pcs", 50)),
        "radius_um": int(neighbors.get("radius_um", 500)),
        "m_max": int(neighbors.get("m_max", 8)),
    }


def _predict_original_units(wrapper, xyz_m: np.ndarray, batch_size: int) -> np.ndarray:
    """
    Predict ephys at arbitrary xyz locations with the released model.

    Each position is queried at its position mirrored to the left of the midline: the context, the
    training-channel neighbour bank and the model's positional input all live in the left
    hemisphere. Neighbours are the nearest ``m_max`` training channels within the radius, exactly
    as ``SpatialEncoder.predict``, so the atlas equals the published model's own predictions.

    Parameters
    ----------
    xyz_m
        [N, 3] CCF coordinates in meters, either hemisphere.

    Returns
    -------
    pred
        [N, F] predictions in ORIGINAL ephys feature units.
    """
    query = pd.DataFrame(
        mirror_xyz_to_left(np.asarray(xyz_m, dtype=np.float32)),
        columns=["x", "y", "z"],
        index=pd.Index(np.full(len(xyz_m), GRID_PID), name="pid"),
    )
    pred = wrapper.predict(query, batch_size=batch_size)
    expected = [f"pred_{f}" for f in FEATURE_LIST]
    if list(pred.columns) != expected:
        raise RuntimeError("Released prediction columns do not match FEATURE_LIST.")
    return pred.to_numpy(dtype=np.float32)


def _make_extendable_dataset(
    h5: h5py.File,
    name: str,
    *,
    trailing_shape: tuple[int, ...],
    dtype,
    cfg: ExportConfig,
):
    chunk_rows = max(1, int(cfg.h5_chunk_rows))
    return h5.create_dataset(
        name,
        shape=(0, *trailing_shape),
        maxshape=(None, *trailing_shape),
        chunks=(chunk_rows, *trailing_shape),
        dtype=dtype,
        compression=cfg.compression,
        compression_opts=cfg.compression_opts,
        shuffle=True,
    )


def _append(ds: h5py.Dataset, values: np.ndarray) -> None:
    values = np.asarray(values)
    n0 = ds.shape[0]
    n1 = n0 + values.shape[0]
    ds.resize((n1, *ds.shape[1:]))
    ds[n0:n1] = values


def _region_ids_for_x_slice(
    atlas: AllenAtlas,
    x_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return y indices, z indices, and Allen region IDs for non-void voxels at x_index.

    AllenAtlas.label is indexed [y, x, z]. The label values are region indices.
    We map those indices to canonical Allen region IDs before saving.
    """
    label_yz = atlas.label[:, x_index, :]
    region_index_yz = atlas._get_mapping(mapping="Allen")[label_yz]
    region_id_yz = atlas.regions.id[region_index_yz]

    keep = region_id_yz != 0
    y_i, z_i = np.where(keep)
    region_id = region_id_yz[y_i, z_i].astype(np.int32)
    return y_i.astype(np.int32), z_i.astype(np.int32), region_id


def _release_provenance(wrapper, repo_id) -> dict:
    """Which published release the atlas was predicted with."""
    release_dir = Path(wrapper.path_model)
    in_hub_cache = release_dir.parent.name == "snapshots"
    return {
        "model_repo_id": str(repo_id),
        "model_id": str(wrapper.index.get("model_id", "")),
        # The Hub commit of the snapshot; empty for a local release directory.
        "model_commit": release_dir.name if in_hub_cache else "",
        "release_checksums_sha1": hashlib.sha1(
            release_dir.joinpath("checksums.json").read_bytes()
        ).hexdigest(),
    }


def main(cfg: Optional[ExportConfig] = None) -> Path:
    cfg = cfg or ExportConfig()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    out_name = cfg.output_name or f"ephys_atlas_{cfg.atlas_resolution_um}um_{cfg.vintage}.h5"
    out_path = cfg.output_dir / out_name

    # ------------------------------------------------------------------
    # 1. Released model + frozen artifacts, from the Hugging Face Hub
    #    (checksums verified on download).
    # ------------------------------------------------------------------
    wrapper = load_pretrained(cfg.hf_repo_id, revision=cfg.vintage, device=str(cfg.device))
    release_dir = wrapper.path_model
    if list(wrapper.features) != list(FEATURE_LIST):
        raise RuntimeError("Released feature order does not match FEATURE_LIST.")
    model_cfg = _release_settings(wrapper)
    provenance = _release_provenance(wrapper, cfg.hf_repo_id)

    # ------------------------------------------------------------------
    # 2. Native 50 µm Allen CCF grid
    # ------------------------------------------------------------------
    atlas = AllenAtlas(res_um=cfg.atlas_resolution_um)
    nx = len(atlas.bc.xscale)
    ny = len(atlas.bc.yscale)
    nz = len(atlas.bc.zscale)

    print(f"Device: {cfg.device}")
    print(f"Release: {release_dir} ({provenance})")
    print(f"50 um atlas shape [x,y,z] = [{nx},{ny},{nz}]")
    print(f"Output: {out_path}")

    # ------------------------------------------------------------------
    # 3. Stream predictions directly to HDF5, one x slice at a time
    # ------------------------------------------------------------------
    string_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(out_path, "w") as h5:
        h5.attrs["format_version"] = 1
        h5.attrs["description"] = (
            "Dense channel-level Ephys Atlas predictions on the 50 um Allen CCF grid."
        )
        h5.attrs["vintage"] = cfg.vintage
        h5.attrs["atlas_resolution_um"] = int(cfg.atlas_resolution_um)
        h5.attrs["coordinate_units"] = "meters"
        h5.attrs["coordinate_order"] = "x,y,z"
        h5.attrs["hemisphere_convention"] = "-1=left, +1=right, 0=midline"
        h5.attrs["prediction_units"] = "original feature units (not standardized)"
        h5.attrs["neighbor_source"] = "training split only"
        h5.attrs["neighbor_radius_um"] = int(model_cfg["radius_um"])
        h5.attrs["max_neighbors"] = int(model_cfg["m_max"])
        h5.attrs["neighbor_selection"] = str(dict(zip(("trilinear_context", "neighbour_draws"), wrapper.prediction_options())))
        h5.attrs["void_rule"] = "Allen region ID == 0 excluded"
        h5.attrs["mirror_rule"] = (
            "every voxel predicted at its position mirrored left of the atlas midline "
            "(x = -44 um), written at its own"
        )
        for key, value in provenance.items():
            h5.attrs[key] = value

        h5.create_dataset(
            "feature_names",
            data=np.asarray(FEATURE_LIST, dtype=object),
            dtype=string_dtype,
        )

        ds_idx = _make_extendable_dataset(
            h5, "ccf_xyz_index", trailing_shape=(3,), dtype=np.int16, cfg=cfg
        )
        ds_xyz = _make_extendable_dataset(
            h5, "ccf_xyz_m", trailing_shape=(3,), dtype=np.float32, cfg=cfg
        )
        ds_rid = _make_extendable_dataset(
            h5, "region_id", trailing_shape=(), dtype=np.int32, cfg=cfg
        )
        ds_hemi = _make_extendable_dataset(
            h5, "hemisphere", trailing_shape=(), dtype=np.int8, cfg=cfg
        )
        ds_pred = _make_extendable_dataset(
            h5,
            "predicted_features",
            trailing_shape=(len(FEATURE_LIST),),
            dtype=np.float32,
            cfg=cfg,
        )

        n_left = 0
        n_right = 0
        n_midline = 0

        for ix in tqdm(range(nx), desc="Predicting 50 um slices"):
            y_i, z_i, region_id = _region_ids_for_x_slice(atlas, int(ix))
            if len(y_i) == 0:
                continue

            idx = np.column_stack(
                [
                    np.full(len(y_i), int(ix), dtype=np.int32),
                    y_i,
                    z_i,
                ]
            )
            xyz_m = atlas.bc.i2xyz(idx).astype(np.float32)

            # The right hemisphere's own annotation decides which voxels exist there.
            pred = _predict_original_units(wrapper, xyz_m, cfg.batch_size)

            hemi = np.sign(np.round((xyz_m[:, 0] - MIDLINE_X) * 1e6)).astype(np.int8)
            is_midline = hemi == 0

            _append(ds_idx, idx.astype(np.int16))
            _append(ds_xyz, xyz_m)
            _append(ds_rid, region_id)
            _append(ds_hemi, hemi)
            _append(ds_pred, pred)

            n_left += int((hemi == -1).sum())
            n_right += int((hemi == 1).sum())
            n_midline += int(is_midline.sum())

        h5.attrs["n_left_voxels"] = n_left
        h5.attrs["n_right_voxels"] = n_right
        h5.attrs["n_midline_voxels"] = n_midline
        h5.attrs["n_rows"] = int(ds_idx.shape[0])
        h5.attrs["n_features"] = len(FEATURE_LIST)

    print("\nDone.")
    print(f"Rows written: {n_left + n_right + n_midline:,}")
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    main()
