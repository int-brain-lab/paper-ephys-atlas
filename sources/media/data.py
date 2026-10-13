"""Verified, owned CPU arrays shared by the interactive media applications."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

FEATURES = ("rms_lf", "rms_ap", "spike_amplitude")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(root, descriptor):
    root = Path(root).resolve()
    path = (root / descriptor["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("resource escapes its root")
    if "bytes" in descriptor and path.stat().st_size != descriptor["bytes"]:
        raise ValueError(f"resource byte count mismatch: {path}")
    if sha256(path) != descriptor["sha256"]:
        raise ValueError(f"resource SHA256 mismatch: {path}")
    return path


def validate_mesh_pack(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    coordinate = manifest["coordinate_system"]
    if coordinate["units"] != "um" or coordinate["world_axes"] != ["ml", "ap", "dv"]:
        raise ValueError("mesh coordinates do not match the media world")
    if not manifest["lods"]:
        raise ValueError("mesh pack has no geometry")
    for lod in manifest["lods"]:
        checked_path(path, lod["resource"])
    return manifest


@dataclass
class PreparedData:
    positions_um: np.ndarray
    values: dict
    regional_ids: np.ndarray
    regional_values: dict
    annotation: np.ndarray
    annotation_ids: np.ndarray
    anatomy_affine: np.ndarray
    prediction: np.ndarray
    prediction_affine: np.ndarray
    ranges: dict
    palette: np.ndarray
    provenance: dict
    mesh_path: Path
    brain_positions_um: np.ndarray | None = None
    brain_normals: np.ndarray | None = None
    brain_indices: np.ndarray | None = None

    def validate(self):
        n, r = len(self.positions_um), len(self.regional_ids)
        if (
            not n
            or self.positions_um.shape != (n, 3)
            or not np.isfinite(self.positions_um).all()
        ):
            raise ValueError(
                "channel positions must be finite nonempty ML/AP/DV triples"
            )
        if (
            self.annotation.ndim != 3
            or self.prediction.ndim != 3
            or min(*self.annotation.shape, *self.prediction.shape) < 2
        ):
            raise ValueError("anatomy and prediction must be 3D")
        if self.annotation.dtype != np.uint16 or self.annotation_ids.ndim != 1:
            raise ValueError("annotation must contain source indices with a 1D ID LUT")
        if self.annotation.max() >= len(self.annotation_ids):
            raise ValueError("annotation source index absent from ID LUT")
        if (
            not r
            or self.regional_ids.shape != (r,)
            or len(np.unique(self.regional_ids)) != r
            or np.any(self.regional_ids > 0)
        ):
            raise ValueError("regional IDs must be unique folded -abs(Allen ID) values")
        for feature in FEATURES:
            if self.values[feature].shape != (n,) or self.regional_values[
                feature
            ].shape != (r,):
                raise ValueError(f"feature alignment mismatch: {feature}")
            lo, hi = self.ranges[feature]
            if not np.isfinite([lo, hi]).all() or lo >= hi:
                raise ValueError(f"invalid presentation range: {feature}")
        if self.palette.shape != (256, 3) or self.palette.dtype != np.uint8:
            raise ValueError("palette must be exact uint8 256x3 RGB LUT")
        for affine in (self.anatomy_affine, self.prediction_affine):
            if (
                affine.shape != (4, 4)
                or not np.isfinite(affine).all()
                or not np.allclose(affine[3], [0, 0, 0, 1])
            ):
                raise ValueError("invalid index-to-world affine")
        expected_axes = ((1, 0, 2), (0, 1, 2))
        for affine, axes in zip(
            (self.anatomy_affine, self.prediction_affine), expected_axes
        ):
            linear = affine[:3, :3]
            expected = np.zeros((3, 3))
            expected[np.arange(3), axes] = linear[np.arange(3), axes]
            if not np.allclose(linear, expected) or not (
                expected[0, axes[0]] > 0
                and expected[1, axes[1]] < 0
                and expected[2, axes[2]] < 0
            ):
                raise ValueError(
                    "expected axis-aligned right/anterior/dorsal world grid"
                )
        # Equal grids after the explicitly documented AP/ML axis permutation.
        permutation = np.eye(4)[[1, 0, 2, 3]]
        if self.annotation.shape != (
            self.prediction.shape[1],
            self.prediction.shape[0],
            self.prediction.shape[2],
        ) or not np.allclose(self.anatomy_affine @ permutation, self.prediction_affine):
            raise ValueError(
                "anatomy and prediction grids do not match after AP/ML transpose"
            )
        shell = (self.brain_positions_um, self.brain_normals, self.brain_indices)
        if any(a is not None for a in shell):
            if any(a is None for a in shell):
                raise ValueError(
                    "brain shell requires positions, normals and indices together"
                )
            positions, normals, indices = shell
            if (
                positions.ndim != 2
                or positions.shape[1] != 3
                or len(positions) < 4
                or normals.shape != positions.shape
                or not np.isfinite(positions).all()
                or not np.isfinite(normals).all()
            ):
                raise ValueError("invalid brain shell positions or normals")
            if (
                indices.dtype != np.uint32
                or indices.ndim != 1
                or not len(indices)
                or len(indices) % 3
                or indices.max() >= len(positions)
            ):
                raise ValueError("invalid brain shell triangle indices")
            if not np.allclose(np.linalg.norm(normals, axis=1), 1, rtol=1e-4):
                raise ValueError("brain shell normals must be unit vectors")
        return self


def write_bundle(data, directory):
    """Write self-contained scientific arrays; mesh pack remains a checked reference."""
    data.validate()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {
        name: getattr(data, name)
        for name in (
            "positions_um",
            "regional_ids",
            "annotation",
            "annotation_ids",
            "anatomy_affine",
            "prediction",
            "prediction_affine",
            "palette",
        )
    }
    arrays.update({f"values_{f}": data.values[f] for f in FEATURES})
    arrays.update({f"regional_values_{f}": data.regional_values[f] for f in FEATURES})
    arrays.update(
        {
            name: getattr(data, name)
            for name in ("brain_positions_um", "brain_normals", "brain_indices")
            if getattr(data, name) is not None
        }
    )
    resources = {}
    for name, array in arrays.items():
        path = directory / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        resources[name] = {
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
    validate_mesh_pack(data.mesh_path)
    mesh_manifest = data.mesh_path / "manifest.json"
    manifest = {
        "schema_version": "ephys-atlas-media-v1",
        "arrays": resources,
        "ranges": data.ranges,
        "provenance": data.provenance,
        "mesh": {
            "path": str(data.mesh_path.resolve()),
            "manifest_sha256": sha256(mesh_manifest),
        },
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def load_bundle(path):
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != "ephys-atlas-media-v1":
        raise ValueError("unsupported media bundle schema")
    arrays = {}
    for name, descriptor in manifest["arrays"].items():
        array = np.load(checked_path(path.parent, descriptor), allow_pickle=False)
        if (
            list(array.shape) != descriptor["shape"]
            or str(array.dtype) != descriptor["dtype"]
            or array.dtype.kind not in "fiu"
        ):
            raise ValueError(f"array schema mismatch: {name}")
        arrays[name] = np.array(array, copy=True, order="C")
    mesh = Path(manifest["mesh"]["path"])
    if sha256(mesh / "manifest.json") != manifest["mesh"]["manifest_sha256"]:
        raise ValueError("mesh manifest changed since preparation")
    validate_mesh_pack(mesh)
    values = {f: arrays.pop(f"values_{f}") for f in FEATURES}
    regional = {f: arrays.pop(f"regional_values_{f}") for f in FEATURES}
    return PreparedData(
        **arrays,
        values=values,
        regional_values=regional,
        ranges=manifest["ranges"],
        provenance=manifest["provenance"],
        mesh_path=mesh,
    ).validate()
