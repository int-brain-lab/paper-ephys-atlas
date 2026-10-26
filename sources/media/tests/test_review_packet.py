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
