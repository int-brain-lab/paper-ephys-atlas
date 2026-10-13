"""Frame manifests preserve requested and snapped scientific state."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from media.controller import DemoController, DemoState
from media.recording import array_hash, capture_preview, make_plan
from media.timeline import VideoTimeline


def test_plan_retains_state_hashes_and_endpoint_snap(data, tmp_path):
    data.provenance = {"release": "synthetic-test-only"}
    bundle = tmp_path / "manifest.json"
    bundle.write_text("{}")
    controller = DemoController(data, DemoState(mode="sweep"))
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=12)
    plan = make_plan(controller, timeline, bundle, 1280, 720)
    assert plan["frames"][0]["ap_um"] == 150
    assert plan["frames"][-1]["ap_um"] == 0
    assert plan["frames"][1]["requested_ap_um"] != plan["frames"][1]["ap_um"]
    assert plan["status"] == "provisional"
    assert plan["scientific_provenance"] == data.provenance
    assert json.loads(json.dumps(plan)) == plan
    assert array_hash(np.zeros((2, 4), np.uint8)) != array_hash(
        np.zeros((4, 2), np.uint8)
    )


def test_capture_rejects_incomplete_sequence_and_leaves_no_success_receipt(
    data, tmp_path
):
    data.provenance = {}
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    controller = DemoController(data)
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=3)
    plan = make_plan(controller, timeline, bundle, 16, 16)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    renderer = SimpleNamespace(controller=controller, capture_frames=lambda _: iter(()))
    with pytest.raises(RuntimeError, match="frame count"):
        capture_preview(renderer, timeline, plan, tmp_path)
    assert not (tmp_path / "capture.json").exists()


@pytest.mark.parametrize("failure", ["order", "dimensions", "state"])
def test_capture_failure_closes_generator_and_does_not_repair_state(
    data, tmp_path, failure
):
    data.provenance = {}
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    controller = DemoController(data, DemoState(ap_um=100))
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=3)
    plan = make_plan(controller, timeline, bundle, 16, 16)
    events = []

    def frames(_):
        try:
            # The plan left the controller at the last frame. Detect a missing
            # update instead of silently correcting state after pixel capture.
            shape = (16, 16, 3) if failure == "dimensions" else (16, 16, 4)
            yield (1 if failure == "order" else 0), np.zeros(shape, np.uint8)
        finally:
            events.append("closed")

    renderer = SimpleNamespace(controller=controller, capture_frames=frames)
    message = {"order": "indices", "dimensions": "dimensions", "state": "state changed"}
    with pytest.raises(RuntimeError, match=message[failure]):
        capture_preview(renderer, timeline, plan, tmp_path)
    assert events == ["closed"]
    assert controller.state.feature == "spike_amplitude"
    assert not (tmp_path / "capture.json").exists()
