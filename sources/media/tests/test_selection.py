"""Outer-shell selection preserves scientific data and interior unlabelled space."""

import numpy as np
import pytest

from media.controller import DemoController, DemoState
from media.recording import make_plan
from media.review_packet import validate_plan
from media.selection import outer_shell_mask
from media.timeline import VideoTimeline


def cube_shell(low=(0, 0, 0), high=(1, 1, 1)):
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )
    vertices = np.array(low) + vertices * (np.array(high) - low)
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    )
    return vertices, faces


def test_shared_triangle_edges_surface_and_real_exterior():
    vertices, faces = cube_shell()
    points = np.array(
        [
            [0.5, 0.5, 0.5],
            [0.2, 0.3, 0.4],
            [0, 0.5, 0.5],
            [1, 1, 1],
            [1.001, 0.5, 0.5],
            [-0.001, 0.5, 0.5],
            [0.5, 1.001, 0.5],
            [0.5, 0.5, -0.001],
        ]
    )
    assert (
        outer_shell_mask(points, vertices, faces).tolist() == [True] * 4 + [False] * 4
    )
    # Per-face vertex identities may differ while the geometric shell is closed.
    split_vertices = vertices[faces].reshape(-1, 3)
    split_faces = np.arange(len(split_vertices)).reshape(-1, 3)
    np.testing.assert_array_equal(
        outer_shell_mask(points, split_vertices, split_faces),
        outer_shell_mask(points, vertices, faces),
    )


def test_geometrically_open_shell_is_rejected():
    vertices, faces = cube_shell()
    with pytest.raises(ValueError, match="closed"):
        outer_shell_mask([[0.5, 0.5, 0.5]], vertices, faces[:-1])


def selected_controller(data, mode="features"):
    # Third channel is outside this box. Annotation voids inside it remain valid.
    data.brain_positions_um, data.brain_indices = cube_shell(
        (-100, 50, -100), (100, 200, 100)
    )
    return DemoController(
        data, DemoState(mode=mode, ap_um=100), channel_selection="inside-shell"
    )


@pytest.mark.parametrize("mode", ["features", "sweep"])
def test_display_selection_does_not_change_values_ranges_slices_or_source(data, mode):
    positions = data.positions_um.copy()
    source_values = {name: value.copy() for name, value in data.values.items()}
    full = DemoController(data, DemoState(mode=mode, ap_um=100)).frame()
    controller = selected_controller(data, mode)
    frame = controller.frame()
    assert controller.channel_mask.tolist() == [True, True, False]
    np.testing.assert_array_equal(controller.display_positions_um, positions[:2])
    np.testing.assert_array_equal(frame.channel_colors, full.channel_colors[:2])
    np.testing.assert_array_equal(frame.slice_rgba, full.slice_rgba)
    np.testing.assert_array_equal(frame.plane_corners_um, full.plane_corners_um)
    assert frame.color_range == full.color_range
    np.testing.assert_array_equal(data.positions_um, positions)
    for name in source_values:
        np.testing.assert_array_equal(data.values[name], source_values[name])
    # Geometric selection never reads the annotation: internal unlabelled space
    # cannot cause an otherwise interior channel to disappear.
    data.annotation[:] = 0
    assert selected_controller(data, mode).channel_mask.tolist() == [True, True, False]
    receipt = controller.selection_receipt()
    assert (
        receipt["source_count"],
        receipt["displayed_count"],
        receipt["excluded_count"],
    ) == (3, 2, 1)


def test_plan_review_recomputes_selection_and_rejects_modified_mask(data, tmp_path):
    data.provenance = {}
    bundle = tmp_path / "manifest.json"
    bundle.write_text("{}")
    controller = selected_controller(data)
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=3)
    plan = make_plan(controller, timeline, bundle, 1280, 720)
    assert len(validate_plan(plan, data, bundle, "features")) == 3
    plan["channel_selection"]["mask_sha256"] = "modified"
    with pytest.raises(ValueError, match="selection"):
        validate_plan(plan, data, bundle, "features")


def test_inside_selection_requires_explicit_outer_shell(data):
    with pytest.raises(ValueError, match="prepared outer shell"):
        DemoController(data, channel_selection="inside-shell")


def test_concave_outer_shell_does_not_reduce_to_a_bounding_box():
    polygon = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])
    vertices = np.vstack([np.c_[polygon, np.zeros(6)], np.c_[polygon, np.ones(6)]])
    triangles = [[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]]
    faces = triangles + [[a + 6, b + 6, c + 6] for a, b, c in triangles]
    for a in range(6):
        b = (a + 1) % 6
        faces += [[a, b, b + 6], [a, b + 6, a + 6]]
    points = [[0.5, 1.5, 0.5], [1.5, 0.5, 0.5], [1.5, 1.5, 0.5], [1, 1, 0.5]]
    assert outer_shell_mask(points, vertices, np.array(faces)).tolist() == [
        True,
        True,
        False,
        True,
    ]


def test_excluded_identities_are_hash_verified_and_source_aligned(data, tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from media.data import sha256
    from media.selection import write_selection

    index = pd.MultiIndex.from_tuples(
        [("pid-a", 0), ("pid-b", 1), ("pid-b", 2)], names=["pid", "channel"]
    )
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        data.positions_um.astype(float) / 1e6, index=index, columns=["x", "y", "z"]
    ).to_parquet(source / "channels.pqt")
    pd.DataFrame({"channel_labels": [0, 0, 0]}, index=index).to_parquet(
        source / "raw_ephys_features_denoised.pqt"
    )
    data.provenance = {
        "source": {
            "files": [
                {"path": p.name, "sha256": sha256(p), "bytes": p.stat().st_size}
                for p in source.iterdir()
            ]
        }
    }
    controller = selected_controller(data)
    output = tmp_path / "selection"
    output.mkdir()
    artifacts = write_selection(output, controller, source)
    excluded = pd.read_csv(output / "excluded-channels.csv")
    assert excluded[["pid", "channel", "bundle_row"]].values.tolist() == [
        ["pid-b", 2, 2]
    ]
    for name, descriptor in artifacts.items():
        assert descriptor["sha256"] == sha256(output / name)
    np.testing.assert_array_equal(
        np.load(output / "channel-display-mask.npy"), [True, True, False]
    )
    import json
    from media.selection import copy_selection

    record = output / "selection-record.json"
    record.write_text(
        json.dumps(
            {"selection": controller.selection_receipt(), "artifacts": artifacts}
        )
    )
    copied = tmp_path / "copied"
    copied.mkdir()
    assert copy_selection(copied, controller, record) == artifacts
    assert (copied / "excluded-channels.csv").read_bytes() == (
        output / "excluded-channels.csv"
    ).read_bytes()
    (output / "excluded-channels.csv").write_text("tampered identity")
    with pytest.raises(ValueError, match="mismatch"):
        copy_selection(copied, controller, record)
    # A source hash or row-order mismatch must never yield plausible identities.
    data.positions_um = data.positions_um[::-1].copy()
    with pytest.raises(ValueError, match="positions/order"):
        write_selection(output, controller, source)
