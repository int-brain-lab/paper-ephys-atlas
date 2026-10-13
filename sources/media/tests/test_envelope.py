"""CPU-only closed-envelope geometry and affine checks."""

import numpy as np
import pytest

from media.envelope import brain_envelope


def test_envelope_closes_at_grid_edge_and_transforms_axes():
    pytest.importorskip("skimage.measure")
    mask = np.ones((2, 3, 4), dtype=np.uint16)
    affine = np.array(
        [[0, 50, 0, -50], [-50, 0, 0, 100], [0, 0, -50, 25], [0, 0, 0, 1]], dtype=float
    )
    positions, normals, indices = brain_envelope(mask, affine)
    np.testing.assert_array_equal(positions.min(axis=0), [-75, 25, -150])
    np.testing.assert_array_equal(positions.max(axis=0), [75, 125, 50])
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, rtol=1e-6)
    faces = indices.reshape(-1, 3)
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    center = (positions.min(axis=0) + positions.max(axis=0)) / 2
    assert np.all(np.sum(normals * (positions - center), axis=1) > 0)
    triangles = positions[faces]
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    assert np.all(np.sum(face_normals * normals[faces].mean(axis=1), axis=1) > 0)
    assert positions.flags.owndata and normals.flags.owndata and indices.flags.owndata


def test_empty_mask_fails():
    pytest.importorskip("skimage.measure")
    with pytest.raises(ValueError, match="nonempty"):
        brain_envelope(np.zeros((2, 2, 2)), np.eye(4))
