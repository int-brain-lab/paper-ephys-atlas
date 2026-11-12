"""CPU guards for native metrics and independent full-shot review validation."""

import copy
from pathlib import Path

import numpy as np
import pytest

from media.controller import DemoController, DemoState
from media.native_acceptance import pixel_difference
from media.recording import make_plan
from media.review_packet import INDICES, contact_sheet, validate_plan
from media.timeline import VideoTimeline


def test_pixel_comparison_uses_signed_deltas_and_rejects_shape_changes():
    first = np.zeros((2, 2, 4), np.uint8)
    second = first.copy()
    second[0, 0, 0] = 255
    assert pixel_difference(first, second) == {
        "max_channel_delta": 255,
        "changed_pixels": 1,
    }
    assert pixel_difference(first, first)["changed_pixels"] == 0
    with pytest.raises(ValueError, match="shape"):
        pixel_difference(first, second[:1])


def test_full_shot_scientific_state_recomputed_not_trusted(data, tmp_path):
    data.provenance = {}
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    controller = DemoController(data, DemoState(mode="sweep"))
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um)
    plan = make_plan(controller, timeline, bundle, 1280, 720)
    assert len(validate_plan(plan, data, bundle, "sweep")) == 540
    corrupted = copy.deepcopy(plan)
    corrupted["frames"][270]["slice_rgba_sha256"] = "wrong"
    with pytest.raises(ValueError, match="scientific"):
        validate_plan(corrupted, data, bundle, "sweep")
    bundle.write_text("changed")
    with pytest.raises(ValueError, match="bundle"):
        validate_plan(plan, data, bundle, "sweep")


def test_contact_sheet_exact_boundaries_and_partial_last_row(tmp_path):
    from PIL import Image

    assert INDICES["features"] == (0, 179, 180, 359, 360, 539)
    assert INDICES["sweep"] == (0, 1, 269, 270, 271, 538, 539)
    paths = []
    for i in range(7):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (16, 9), (i * 20, 0, 0)).save(path)
        paths.append(path)
    contact_sheet(paths, tuple(range(7)), tmp_path / "sheet.png")
    with Image.open(tmp_path / "sheet.png") as sheet:
        assert sheet.size == (1278, 804)
        assert sheet.getpixel((20, 556)) == (120, 0, 0)
        assert sheet.getpixel((600, 556)) == (255, 255, 255)
    assert Path(tmp_path / "sheet.png").is_file()


@pytest.mark.parametrize(
    "mode,count,size", [("features", 360, (2560, 1440)), ("sweep", 300, (2560, 1440))]
)
def test_short_packet_recomputes_last_frame_and_new_cuts(
    data, tmp_path, mode, count, size
):
    from media.review_packet import boundary_indices

    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    data.provenance = {}
    controller = DemoController(data, DemoState(mode=mode))
    plan = make_plan(
        controller,
        VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=count),
        bundle,
        *size,
    )
    assert len(validate_plan(plan, data, bundle, mode)) == count
    indices = boundary_indices(mode, count)
    assert indices == (
        (0, 119, 120, 239, 240, 359)
        if mode == "features"
        else (0, 1, 149, 150, 151, 298, 299)
    )
    plan["frames"][-1]["channel_rgba_sha256"] = "corrupted endpoint"
    with pytest.raises(ValueError, match="scientific"):
        validate_plan(plan, data, bundle, mode)


def test_review_recomputes_feature_palettes_and_rejects_modified_lut(data, tmp_path):
    data.provenance = {}
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    controller = DemoController(data, palette_mode="feature")
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=6)
    plan = make_plan(controller, timeline, bundle, 1280, 720)
    assert len(validate_plan(plan, data, bundle, "features")) == 6
    plan["palette_sha256"]["rms_ap"] = "changed"
    with pytest.raises(ValueError, match="palettes"):
        validate_plan(plan, data, bundle, "features")
