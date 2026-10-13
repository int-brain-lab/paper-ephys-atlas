"""Scientific reference exports reuse exact app colors without native rendering."""

import json
import sys

import numpy as np
import pytest

from media.controller import DemoController, DemoState
from media.gallery import export_gallery, reference_slices, white_rgb


def test_reference_images_match_app_frames_and_axis_extents(data):
    items = reference_slices(data, [103])
    assert len(items) == 4
    assert {item.ap_um for item in items} == {100}
    for item in items:
        mode = "features" if item.representation == "regional" else "sweep"
        frame = DemoController(
            data, DemoState(mode=mode, feature=item.feature, ap_um=103)
        ).frame()
        np.testing.assert_array_equal(item.rgba, frame.slice_rgba)
        assert item.extent_mm == (-0.075, 0.075, -0.05, 0.05)


def test_white_background_preserves_rgb_and_masks():
    rgba = np.array([[[11, 55, 123, 255], [77, 1, 10, 0]]], dtype=np.uint8)
    np.testing.assert_array_equal(white_rgb(rgba), [[[11, 55, 123], [255, 255, 255]]])


def test_invalid_or_duplicate_ap_fails_before_export(data):
    for positions in ([], [np.nan], [151], [100, 101]):
        with pytest.raises(ValueError):
            reference_slices(data, positions)


def test_duplicate_regional_filenames_are_rejected_before_writing(data):
    # Defensive API check for independently supplied grids; production bundles
    # already require anatomy/prediction affine equivalence on load.
    data.anatomy_affine[1, 0] = -100
    with pytest.raises(ValueError, match="duplicate"):
        reference_slices(data, [100, 50])


def test_export_pixels_and_metadata_match_scientific_frames(data, tmp_path):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("matplotlib")
    data.provenance = {"release": "explicitly-synthetic-test-only"}
    path = export_gallery(data, tmp_path, ap_um=[100], dpi=50)
    report = json.loads(path.read_text())
    assert report["gpu_rendering"] is False
    assert len(report["slices"]) == 4 and len(report["sheets"]) == 2
    for item, record in zip(reference_slices(data, [100]), report["slices"]):
        actual = np.asarray(image.open(tmp_path / record["path"]))
        np.testing.assert_array_equal(actual, white_rgb(item.rgba))
    assert "datoviz" not in sys.modules
