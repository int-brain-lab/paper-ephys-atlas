"""Derive a closed outer brain surface from the verified anatomical mask.

This is a display envelope at the annotation's resolution, not a replacement
for the native regional geometry. No smoothing or decimation is applied.
"""

import numpy as np


def brain_envelope(annotation, index_to_world_um):
    """Return world-space vertices, outward normals and triangle indices."""
    from skimage.measure import marching_cubes

    mask = np.asarray(annotation) != 0
    affine = np.asarray(index_to_world_um, dtype=float)
    if mask.ndim != 3 or not mask.any():
        raise ValueError("brain envelope requires a nonempty 3D anatomical mask")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("brain envelope requires a finite 4x4 affine")
    transform = affine[:3, :3]
    inverse = np.linalg.inv(transform)
    # Padding also closes a mask that touches an edge of the source grid.
    vertices, faces, normals, _ = marching_cubes(
        np.pad(mask.astype(np.uint8), 1),
        level=0.5,
        allow_degenerate=False,
        gradient_direction="ascent",
    )
    vertices = (vertices - 1) @ transform.T + affine[:3, 3]
    normals = normals @ inverse
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    if np.linalg.det(transform) < 0:
        faces = faces[:, [0, 2, 1]]
    return (
        np.array(vertices, dtype=np.float32, order="C", copy=True),
        np.array(normals, dtype=np.float32, order="C", copy=True),
        np.array(faces.ravel(), dtype=np.uint32, order="C", copy=True),
    )
