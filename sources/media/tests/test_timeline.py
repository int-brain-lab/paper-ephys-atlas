"""Production timing, random access, absolute cameras and scientific alignment."""

from dataclasses import asdict

import numpy as np
import pytest

from media.controller import DemoController, DemoState
from media.timeline import VideoTimeline


def test_exact_feature_boundaries_and_replay_independence(data):
    timeline = VideoTimeline(DemoState(ap_um=100), (0, 150))
    expected = {
        0: "rms_lf",
        179: "rms_lf",
        180: "rms_ap",
        359: "rms_ap",
        360: "spike_amplitude",
        539: "spike_amplitude",
    }
    controller = DemoController(data)
    for index in [539, 0, 360, 179, 180, 359, 0]:
        state = timeline.state_at_frame(index)
        controller.set_state(**asdict(state))
        assert controller.frame().feature == expected[index]
        assert controller.frame().ap_um == 100
        assert not state.playing
    assert timeline.duration_s == 18
    assert timeline.state_at_frame(0) == timeline.state_at_frame(0)


def test_absolute_orbit_closes_without_duplicate_frame():
    initial = DemoState(camera_eye=(2, 0, 1), camera_up=(0, 0, 1))
    timeline = VideoTimeline(initial, (0, 150))
    np.testing.assert_allclose(
        timeline.state_at_frame(135).camera_eye, (0, 2, 1), atol=1e-12
    )
    np.testing.assert_allclose(
        timeline.state_at_frame(270).camera_eye, (-2, 0, 1), atol=1e-12
    )
    assert (
        timeline.state_at_frame(539).camera_eye != timeline.state_at_frame(0).camera_eye
    )
    assert timeline.state_at_frame(270).orbit_degrees == 0


def test_sweep_includes_endpoints_and_snaps_both_panels(data):
    controller = DemoController(data, DemoState(mode="sweep"))
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um)
    positions = []
    for index in range(timeline.frame_count):
        state = timeline.state_at_frame(index)
        controller.set_state(**asdict(state))
        frame = controller.frame()
        positions.append(frame.ap_um)
        np.testing.assert_array_equal(frame.plane_corners_um[:, 1], [frame.ap_um] * 4)
        assert state.camera_eye == timeline.state_at_frame(0).camera_eye
    assert positions[0] == 150 and positions[-1] == 0
    assert np.all(np.diff(positions) <= 0)
    controller.set_state(**asdict(timeline.state_at_frame(100)))
    original = controller.frame().channel_colors.copy()
    controller.set_state(**asdict(timeline.state_at_frame(400)))
    controller.set_state(**asdict(timeline.state_at_frame(100)))
    np.testing.assert_array_equal(controller.frame().channel_colors, original)


@pytest.mark.parametrize(
    "changes",
    [
        {"fps": 0},
        {"fps": True},
        {"fps": 29.97},
        {"frame_count": 539},
        {"ap_bounds_um": (150, 0)},
        {"ap_bounds_um": (0, np.nan)},
    ],
)
def test_invalid_timeline_configuration(changes):
    with pytest.raises(ValueError):
        VideoTimeline(DemoState(), **({"ap_bounds_um": (0, 150)} | changes))


@pytest.mark.parametrize("index", [-1, 540, True, 1.5])
def test_invalid_frame_requests(index):
    with pytest.raises(ValueError):
        VideoTimeline(DemoState(), (0, 150)).state_at_frame(index)


def test_short_orbit_cut_boundaries_and_sweep_endpoints(data):
    from media.controller import DemoController, DemoState

    controller = DemoController(data, DemoState(mode="features", ap_um=100))
    orbit = VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=360)
    assert orbit.duration_s == 12
    assert [orbit.state_at_frame(i).feature for i in (0, 119, 120, 239, 240, 359)] == [
        "rms_lf",
        "rms_lf",
        "rms_ap",
        "rms_ap",
        "spike_amplitude",
        "spike_amplitude",
    ]
    # Every degree occurs once, with one final one-degree step back to the start.
    eyes = np.array([orbit.state_at_frame(i).camera_eye for i in range(360)])
    angles = np.unwrap(np.arctan2(eyes[:, 1], eyes[:, 0]))
    np.testing.assert_allclose(np.diff(angles), np.pi / 180, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(eyes, axis=1), np.linalg.norm(eyes[0]))
    controller = DemoController(data, DemoState(mode="sweep"))
    sweep = VideoTimeline(controller.state, controller.ap_bounds_um, frame_count=300)
    assert sweep.duration_s == 10
    actual = []
    for i in range(300):
        from dataclasses import asdict

        controller.set_state(**asdict(sweep.state_at_frame(i)))
        actual.append(controller.frame().ap_um)
        assert controller.state.camera_eye == sweep.initial.camera_eye
    assert actual[0] == controller.ap_bounds_um[1]
    assert actual[-1] == controller.ap_bounds_um[0]
    assert np.all(np.diff(actual) <= 0)
