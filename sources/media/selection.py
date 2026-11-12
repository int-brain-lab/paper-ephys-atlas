"""Display-only channel selection against the original outer brain envelope."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ALGORITHM = "outer-shell-two-axis-ray-parity-v1"
BOUNDARY_TOLERANCE_UM = 1e-7


def array_digest(array):
    array = np.ascontiguousarray(array)
    digest = sha256(f"{array.dtype}:{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _ray_inside(points, triangles, axis):
    """Bin projected triangles, then count distinct intersections per ray.

    Distinct-depth counting handles shared triangle edges and duplicate vertex
    identities without double-counting a surface. Points on the surface belong
    to the envelope; the tolerance is numerical, not an anatomical expansion.
    """
    axes = [i for i in range(3) if i != axis]
    projected = triangles[:, :, axes]
    lower, upper = projected.min(axis=1), projected.max(axis=1)
    origin = lower.min(axis=0) - 1
    cell_size = 200.0
    lo = np.floor((lower - origin) / cell_size).astype(int)
    hi = np.floor((upper - origin) / cell_size).astype(int)
    bins = {}
    for triangle, (a, b) in enumerate(zip(lo, hi)):
        for i in range(a[0], b[0] + 1):
            for j in range(a[1], b[1] + 1):
                bins.setdefault((i, j), []).append(triangle)
    cells = np.floor((points[:, axes] - origin) / cell_size).astype(int)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    order = np.argsort(inverse)
    starts = np.r_[0, np.cumsum(np.bincount(inverse))]
    inside = np.zeros(len(points), bool)
    tolerance = BOUNDARY_TOLERANCE_UM
    for cell, key in enumerate(unique):
        candidates = bins.get(tuple(key), [])
        if not candidates:
            continue
        rows = order[starts[cell] : starts[cell + 1]]
        tri = triangles[candidates]
        start = tri[:, 0, axes]
        e1, e2 = tri[:, 1, axes] - start, tri[:, 2, axes] - start
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        valid = np.abs(det) > 1e-12
        tri, start, e1, e2, det = (value[valid] for value in (tri, start, e1, e2, det))
        if not len(tri):
            continue
        for first in range(0, len(rows), 200):
            batch = rows[first : first + 200]
            q = points[batch][:, None, axes] - start[None, :, :]
            u = (q[:, :, 0] * e2[None, :, 1] - q[:, :, 1] * e2[None, :, 0]) / det
            w = (e1[None, :, 0] * q[:, :, 1] - e1[None, :, 1] * q[:, :, 0]) / det
            hits = (u >= -1e-12) & (w >= -1e-12) & (u + w <= 1 + 1e-12)
            depth = (
                tri[None, :, 0, axis]
                + u * (tri[None, :, 1, axis] - tri[None, :, 0, axis])
                + w * (tri[None, :, 2, axis] - tri[None, :, 0, axis])
            )
            delta = depth - points[batch, axis, None]
            surface = np.any(hits & (np.abs(delta) <= tolerance), axis=1)
            depths = np.sort(
                np.where(hits & (delta > tolerance), depth, np.inf), axis=1
            )
            with np.errstate(invalid="ignore"):
                distinct = np.isfinite(depths[:, 1:]) & (
                    np.diff(depths, axis=1) > tolerance
                )
            count = np.isfinite(depths[:, 0]).astype(int) + distinct.sum(axis=1)
            inside[batch] = surface | (count % 2 == 1)
    return inside


def outer_shell_mask(points, vertices, indices):
    """Require a closed geometric shell and agreement of independent ML/AP rays."""
    points, vertices = np.asarray(points, float), np.asarray(vertices, float)
    faces = np.asarray(indices)
    if faces.size % 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("shell indices must contain integer triangles")
    faces = faces.reshape(-1, 3)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not len(faces)
        or not np.isfinite(points).all()
        or not np.isfinite(vertices).all()
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("invalid channel or shell geometry")
    # Exact equal-position vertices close the original Allen OBJ's indexed seam.
    # This topology check never changes the vertices or faces used for rendering.
    _, remap = np.unique(vertices, axis=0, return_inverse=True)
    geometry_faces = remap[faces]
    edges = np.sort(
        np.concatenate(
            [
                geometry_faces[:, [0, 1]],
                geometry_faces[:, [1, 2]],
                geometry_faces[:, [2, 0]],
            ]
        ),
        axis=1,
    )
    _, incidence = np.unique(edges, axis=0, return_counts=True)
    if np.any(incidence != 2):
        raise ValueError("outer shell must be geometrically closed and manifold")
    triangle_vertices = vertices[faces]
    first = _ray_inside(points, triangle_vertices, 0)
    second = _ray_inside(points, triangle_vertices, 1)
    if not np.array_equal(first, second):
        raise ValueError(
            f"shell ray directions disagree for {np.count_nonzero(first != second)} channels"
        )
    return first


def selection_receipt(data, mask, mode):
    result = {
        "mode": mode,
        "source_count": len(mask),
        "displayed_count": int(mask.sum()),
        "excluded_count": int((~mask).sum()),
        "mask_sha256": array_digest(mask),
        "source_positions_sha256": array_digest(data.positions_um),
        "population_scope": "display only; source values, published ranges and regional means retained",
    }
    if mode == "inside-shell":
        result.update(
            {
                "algorithm": ALGORITHM,
                "ray_axes": ["ML", "AP"],
                "ray_disagreements": 0,
                "boundary_tolerance_um": BOUNDARY_TOLERANCE_UM,
                "shell_positions_sha256": array_digest(data.brain_positions_um),
                "shell_indices_sha256": array_digest(data.brain_indices),
                "internal_unlabelled_spaces": "retained when inside outer shell",
            }
        )
    return result


def write_selection(directory, controller, source_directory):
    """Record excluded source identities after verifying hashes and row alignment."""
    import pandas as pd
    import pyarrow.parquet as pq
    from .data import checked_path, sha256 as file_sha256

    source = Path(source_directory)
    specs = {
        Path(s["path"]).name: s for s in controller.data.provenance["source"]["files"]
    }
    tables = {}
    for name in ("channels.pqt", "raw_ephys_features_denoised.pqt"):
        tables[name] = checked_path(source, dict(specs[name], path=name))
    feature_path = tables["raw_ephys_features_denoised.pqt"]
    names = pq.read_schema(feature_path).names
    label = "channel_labels" if "channel_labels" in names else "labels"
    quality = pd.read_parquet(feature_path, columns=[label])
    channels = pd.read_parquet(tables["channels.pqt"], columns=["x", "y", "z"])
    joined = quality.join(channels, how="inner", validate="one_to_one")
    joined = joined.loc[joined[label] != 3]
    positions = (joined[["x", "y", "z"]].to_numpy() * 1e6).astype(np.float32)
    if not np.array_equal(positions, controller.data.positions_um):
        raise ValueError(
            "channel identity source differs from prepared positions/order"
        )
    directory = Path(directory)
    np.save(directory / "channel-display-mask.npy", controller.channel_mask)
    excluded = joined.iloc[np.flatnonzero(~controller.channel_mask)].copy()
    excluded.insert(0, "bundle_row", np.flatnonzero(~controller.channel_mask))
    excluded.to_csv(directory / "excluded-channels.csv")
    (directory / "channel-selection.json").write_text(
        json.dumps(controller.selection_receipt(), indent=2) + "\n"
    )
    return {
        name: {
            "path": name,
            "sha256": file_sha256(directory / name),
            "bytes": (directory / name).stat().st_size,
        }
        for name in (
            "channel-display-mask.npy",
            "excluded-channels.csv",
            "channel-selection.json",
        )
    }


def copy_selection(directory, controller, record):
    """Verify and copy precomputed identities without a pandas runtime dependency."""
    import shutil
    from .data import checked_path

    record = Path(record).resolve()
    payload = json.loads(record.read_text())
    if payload["selection"] != controller.selection_receipt():
        raise ValueError("prepared identity selection differs from current shell mask")
    expected = {
        "channel-display-mask.npy",
        "excluded-channels.csv",
        "channel-selection.json",
    }
    if set(payload["artifacts"]) != expected or any(
        descriptor["path"] != name for name, descriptor in payload["artifacts"].items()
    ):
        raise ValueError("invalid selection artifact paths")
    sources = {
        name: checked_path(record.parent, descriptor)
        for name, descriptor in payload["artifacts"].items()
    }
    mask = np.load(sources["channel-display-mask.npy"], allow_pickle=False)
    if not np.array_equal(mask, controller.channel_mask):
        raise ValueError("prepared selection mask differs from recomputed containment")
    for name, source in sources.items():
        shutil.copyfile(source, Path(directory) / name)
    return payload["artifacts"]


def main(argv=None):
    import argparse
    from .controller import DemoController
    from .data import load_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--channel-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    controller = DemoController(
        load_bundle(args.bundle), channel_selection="inside-shell"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    artifacts = write_selection(args.output, controller, args.channel_source)
    payload = {"selection": controller.selection_receipt(), "artifacts": artifacts}
    path = args.output / "selection-record.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
